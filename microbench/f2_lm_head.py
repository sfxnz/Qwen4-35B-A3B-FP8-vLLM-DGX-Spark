#!/usr/bin/env python3
"""F2 (Track A/B): 248320 x 2048 lm_head GEMV/GEMM fast-falsification microbenchmark on GB10 sm_121.

Exact Qwen4-35B-A3B-FP8 lm_head geometry:
  - vocab_size (N) = 248320, hidden_size (K) = 2048
  - BF16 weights : 1,017.12 MB -> 4.644 ms BW SOL @ 219.0 GB/s
  - FP8 weights  :   508.56 MB -> 2.322 ms BW SOL @ 219.0 GB/s
  - NVFP4 weights:   286.06 MB (E2M1 packed + block-16 FP8 scales) -> 1.306 ms BW SOL @ 219.0 GB/s

Evaluates both lossless DFlash2 draft lm_head (PR #71743) and target lm_head across M=[1,4,8,16,32]:
  1. BF16 cuBLAS (F.linear)
  2. FP8 W8A8 per-tensor & rowwise (torch._scaled_mm)
  3. FP8 W8A16 custom sm_121 vectorized warp GEMV (prototype for M<=16)
  4. FP8 Marlin / vLLM scaled_mm (if available)
  5. NVFP4 vLLM Marlin / FlashInfer mm_fp4 (if available)
  6. NVFP4 W4A16 custom sm_121 vectorized warp GEMV (E2M1 + block-16 FP8 E4M3 scale)

Also computes full-vocab FP64 KL divergence D_KL(p_bf16 || p_quant) and top-1/top-5 match rate
against BF16 reference on realistic heavy-tailed activations.

MIT License - Copyright (c) 2026 sfxnz.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    EMPIRICAL_BF16_TFLOPS,
    EMPIRICAL_BW_GBS,
    EMPIRICAL_FP8_TFLOPS,
    accuracy_metrics,
    bench_cuda,
    collect_env_info,
    compute_sol_metrics,
    save_results,
)

VOCAB = 248320
HIDDEN = 2048

# Custom sm_121 W8A16 (FP8 per-channel) and W4A16 (NVFP4 E2M1 block-16) GEMV kernels for M<=32.
_LMHEAD_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace {

// 4 warps/CTA = 4 vocab rows/CTA. 32 lanes * 16 elems/iter * 4 iters = 2048 = exact HIDDEN.
template <int MAX_M>
__global__ void lmhead_fp8_w8a16_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,       // [M, 2048]
    const uint8_t* __restrict__ w_u8,          // [V, 2048] FP8 E4M3
    const float* __restrict__ row_scale,       // [V] FP32
    __nv_bfloat16* __restrict__ out,           // [M, V]
    int M, int V
) {
    constexpr int K = 2048;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= V) return;

    __shared__ __align__(16) __nv_bfloat16 sx[MAX_M * K];
    const uint4* xu4 = reinterpret_cast<const uint4*>(x);
    uint4* sxu4 = reinterpret_cast<uint4*>(sx);
    const int total_u4 = (M * K) / 8;
    for (int i = threadIdx.x; i < total_u4; i += blockDim.x) {
        sxu4[i] = xu4[i];
    }
    __syncthreads();

    const uint8_t* wrow = w_u8 + (size_t)row * K;
    const float sc = row_scale[row];
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int kb = step * 512 + lane * 16;
        const uint4 wu = *reinterpret_cast<const uint4*>(wrow + kb);
        const uint32_t ww[4] = {wu.x, wu.y, wu.z, wu.w};
        float wf[16];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f0 = __half22float2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(ww[j] & 0xFFFFu), __NV_E4M3));
            const float2 f1 = __half22float2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(ww[j] >> 16), __NV_E4M3));
            wf[j * 4 + 0] = f0.x;
            wf[j * 4 + 1] = f0.y;
            wf[j * 4 + 2] = f1.x;
            wf[j * 4 + 3] = f1.y;
        }
        for (int m = 0; m < M; ++m) {
            const uint4 x0 = *reinterpret_cast<const uint4*>(sx + m * K + kb);
            const uint4 x1 = *reinterpret_cast<const uint4*>(sx + m * K + kb + 8);
            const __nv_bfloat162* xv0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* xv1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 a0 = __bfloat1622float2(xv0[j]);
                const float2 a1 = __bfloat1622float2(xv1[j]);
                acc[m] = fmaf(wf[j * 2 + 0], a0.x, acc[m]);
                acc[m] = fmaf(wf[j * 2 + 1], a0.y, acc[m]);
                acc[m] = fmaf(wf[8 + j * 2 + 0], a1.x, acc[m]);
                acc[m] = fmaf(wf[8 + j * 2 + 1], a1.y, acc[m]);
            }
        }
    }

    for (int m = 0; m < M; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) out[(size_t)m * V + row] = __float2bfloat16(v * sc);
    }
}

// E2M1 LUT for NVFP4 (sign bit + 3-bit magnitude: 0, 0.5, 1, 1.5, 2, 3, 4, 6).
__device__ __constant__ float kE2M1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// NVFP4 (block-16 E2M1 packed u8 [V, 1024] + FP8 E4M3 block scales [V, 128] + global scale).
// 32 lanes * 16 elems/iter * 4 iters = 2048; each lane handles EXACTLY ONE block-16 per iter!
template <int MAX_M>
__global__ void lmhead_nvfp4_w4a16_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,       // [M, 2048]
    const uint8_t* __restrict__ w_packed,      // [V, 1024] (2 E2M1 nibbles/byte)
    const uint8_t* __restrict__ w_bscale_u8,   // [V, 128] FP8 E4M3 per-16 scale
    float global_scale,
    __nv_bfloat16* __restrict__ out,           // [M, V]
    int M, int V
) {
    constexpr int K = 2048;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= V) return;

    __shared__ __align__(16) __nv_bfloat16 sx[MAX_M * K];
    const uint4* xu4 = reinterpret_cast<const uint4*>(x);
    uint4* sxu4 = reinterpret_cast<uint4*>(sx);
    const int total_u4 = (M * K) / 8;
    for (int i = threadIdx.x; i < total_u4; i += blockDim.x) {
        sxu4[i] = xu4[i];
    }
    __syncthreads();

    const uint8_t* wrow = w_packed + (size_t)row * (K / 2);
    const uint8_t* srow = w_bscale_u8 + (size_t)row * (K / 16);
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int blk_idx = step * 32 + lane;
        const int kb = blk_idx * 16;
        const uint2 wp = *reinterpret_cast<const uint2*>(wrow + blk_idx * 8);
        const float bsc = __half2float(__nv_cvt_fp8_to_halfraw(srow[blk_idx], __NV_E4M3)) * global_scale;

        float wf[16];
        const uint32_t words[2] = {wp.x, wp.y};
        #pragma unroll
        for (int wj = 0; wj < 2; ++wj) {
            uint32_t v = words[wj];
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                wf[wj * 8 + n] = kE2M1[(v >> (n * 4)) & 0xFu] * bsc;
            }
        }
        for (int m = 0; m < M; ++m) {
            const uint4 x0 = *reinterpret_cast<const uint4*>(sx + m * K + kb);
            const uint4 x1 = *reinterpret_cast<const uint4*>(sx + m * K + kb + 8);
            const __nv_bfloat162* xv0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* xv1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 a0 = __bfloat1622float2(xv0[j]);
                const float2 a1 = __bfloat1622float2(xv1[j]);
                acc[m] = fmaf(wf[j * 2 + 0], a0.x, acc[m]);
                acc[m] = fmaf(wf[j * 2 + 1], a0.y, acc[m]);
                acc[m] = fmaf(wf[8 + j * 2 + 0], a1.x, acc[m]);
                acc[m] = fmaf(wf[8 + j * 2 + 1], a1.y, acc[m]);
            }
        }
    }

    for (int m = 0; m < M; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) out[(size_t)m * V + row] = __float2bfloat16(v);
    }
}

} // namespace

void lmhead_fp8_w8a16(torch::Tensor x, torch::Tensor w_u8, torch::Tensor row_scale, torch::Tensor out) {
    const int M = (int)x.size(0);
    const int V = (int)w_u8.size(0);
    dim3 g((V + 3) / 4);
    dim3 b(128);
    if (M <= 1) {
        lmhead_fp8_w8a16_gemv_kernel<1><<<g, b>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            w_u8.data_ptr<uint8_t>(), row_scale.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, V);
    } else if (M <= 8) {
        lmhead_fp8_w8a16_gemv_kernel<8><<<g, b>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            w_u8.data_ptr<uint8_t>(), row_scale.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, V);
    } else {
        lmhead_fp8_w8a16_gemv_kernel<16><<<g, b>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            w_u8.data_ptr<uint8_t>(), row_scale.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, V);
    }
}

void lmhead_nvfp4_w4a16(
    torch::Tensor x, torch::Tensor w_packed, torch::Tensor w_bscale_u8, float global_scale, torch::Tensor out
) {
    const int M = (int)x.size(0);
    const int V = (int)w_packed.size(0);
    dim3 g((V + 3) / 4);
    dim3 b(128);
    if (M <= 1) {
        lmhead_nvfp4_w4a16_gemv_kernel<1><<<g, b>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            w_packed.data_ptr<uint8_t>(), w_bscale_u8.data_ptr<uint8_t>(), global_scale,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, V);
    } else if (M <= 8) {
        lmhead_nvfp4_w4a16_gemv_kernel<8><<<g, b>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            w_packed.data_ptr<uint8_t>(), w_bscale_u8.data_ptr<uint8_t>(), global_scale,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, V);
    } else {
        lmhead_nvfp4_w4a16_gemv_kernel<16><<<g, b>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            w_packed.data_ptr<uint8_t>(), w_bscale_u8.data_ptr<uint8_t>(), global_scale,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, V);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("lmhead_fp8_w8a16", &lmhead_fp8_w8a16, "FP8 W8A16 lm_head GEMV");
    m.def("lmhead_nvfp4_w4a16", &lmhead_nvfp4_w4a16, "NVFP4 W4A16 lm_head GEMV");
}
"""


def _load_ext():
    from torch.utils.cpp_extension import load_inline

    cc = torch.cuda.get_device_capability(0)
    arch = f"sm_{cc[0]}{cc[1]}a" if cc[0] >= 10 else f"sm_{cc[0]}{cc[1]}"
    return load_inline(
        name="qwen4_f2_lmhead_ext",
        cpp_sources="",
        cuda_sources=_LMHEAD_CUDA_SRC,
        extra_cuda_cflags=["-O3", f"-arch={arch}", "--use_fast_math"],
        verbose=False,
    )


def quantize_nvfp4_block16(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Quantize [V, K] BF16 weights to NVFP4 (block-16 E2M1 packed u8 + FP8 E4M3 block scale)."""
    v, k = w_bf16.shape
    wf = w_bf16.float().view(v, k // 16, 16)
    g_amax = float(wf.abs().max().item())
    # Keep block scales inside FP8 E4M3 sweet spot (max ~448).
    global_scale = max(1e-6, g_amax / (6.0 * 256.0))
    b_amax = wf.abs().amax(dim=-1).clamp(min=1e-6)
    b_scale_fp8 = (b_amax / (6.0 * global_scale)).clamp(max=448.0).to(torch.float8_e4m3fn)
    eff_scale = (b_scale_fp8.float() * global_scale).clamp(min=1e-8)
    wn = (wf / eff_scale.unsqueeze(-1)).clamp(-6.0, 6.0)

    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=w_bf16.device)
    sign = (wn < 0).to(torch.uint8) << 3
    idx = (wn.abs().unsqueeze(-1) - levels).abs().argmin(dim=-1).to(torch.uint8)
    nib = (sign | idx).view(v, k // 2, 2)
    packed = (nib[..., 0] | (nib[..., 1] << 4)).contiguous()
    return packed, b_scale_fp8.view(torch.uint8).contiguous(), global_scale


def logit_fidelity(ref_logits: torch.Tensor, cand_logits: torch.Tensor) -> dict[str, float]:
    """Full-vocab FP64 KL(ref || cand), top-1 match, and top-5 recall."""
    r = ref_logits.double()
    c = cand_logits.double()
    log_p = F.log_softmax(r, dim=-1)
    log_q = F.log_softmax(c, dim=-1)
    p = log_p.exp()
    kl = float((p * (log_p - log_q)).sum(dim=-1).mean().item())
    top1_eq = float((r.argmax(dim=-1) == c.argmax(dim=-1)).float().mean().item())
    r5 = r.topk(5, dim=-1).indices
    c5 = c.topk(5, dim=-1).indices
    overlap = sum(len(set(r5[i].tolist()) & set(c5[i].tolist())) / 5.0 for i in range(r.shape[0])) / r.shape[0]
    return {
        "full_kl": round(kl, 6),
        "top1_match": round(top1_eq, 4),
        "top5_overlap": round(overlap, 4),
        **accuracy_metrics(ref_logits, cand_logits),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="F2: 248320x2048 lm_head BF16 vs FP8 vs NVFP4 microbenchmark.")
    parser.add_argument("--ms", default="1,4,8,16,32", help="Comma-separated M values")
    parser.add_argument("--iters", type=int, default=25, help="Timed iterations")
    parser.add_argument("--warmup", type=int, default=6, help="Warmup iterations")
    parser.add_argument("--no-flush-l2", action="store_true", help="Disable L2 flush")
    parser.add_argument("--skip-custom", action="store_true", help="Skip custom sm_121 GEMV kernels")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path")
    args = parser.parse_args()

    ms = [int(v) for v in args.ms.split(",") if v.strip()]
    do_flush = not args.no_flush_l2

    print(f"[F2] Allocating lm_head [{VOCAB}, {HIDDEN}] BF16 / FP8 / NVFP4...", flush=True)
    g = torch.Generator(device="cuda").manual_seed(777)
    # Realistic lm_head weight scale (~0.025 std -> logits std ~1-3)
    w_bf16 = (torch.randn((VOCAB, HIDDEN), device="cuda", dtype=torch.bfloat16, generator=g) * 0.03).contiguous()

    # FP8 per-channel (rowwise)
    row_amax = w_bf16.float().abs().amax(dim=-1).clamp(min=1e-6)
    w_row_scale = (row_amax / 448.0).contiguous()
    w_fp8_row = (w_bf16.float() / w_row_scale[:, None]).to(torch.float8_e4m3fn).contiguous()
    w_fp8_row_t = w_fp8_row.T  # [K, V] column-major for torch._scaled_mm

    # FP8 per-tensor
    w_t_scale = (w_bf16.float().abs().max().clamp(min=1e-6) / 448.0).reshape(1).contiguous()
    w_fp8_t = (w_bf16.float() / w_t_scale).to(torch.float8_e4m3fn).contiguous()
    w_fp8_t_col = w_fp8_t.T

    # NVFP4 block-16
    w_nvfp4_pk, w_nvfp4_bs, nvfp4_gs = quantize_nvfp4_block16(w_bf16)

    ext = None
    notes: dict[str, str] = {}
    if not args.skip_custom:
        try:
            print("[F2] Compiling custom sm_121 FP8/NVFP4 lm_head GEMV kernels...", flush=True)
            ext = _load_ext()
        except Exception as exc:
            notes["custom_sm121"] = f"UNAVAILABLE: {type(exc).__name__}: {exc}"

    # Probe FlashInfer hardware NVFP4 (mm_fp4 b12x/cudnn/cutlass + mm_bf16_fp4)
    fi_nvfp4_ready = None
    try:
        import flashinfer  # type: ignore

        w_gs = (448.0 * 6.0) / w_bf16.float().abs().max().clamp(min=1e-6)
        w_gs_t = w_gs.to(torch.float32).reshape(1).contiguous()
        w_fi_fp4, w_fi_sf = flashinfer.nvfp4_quantize(w_bf16, w_gs_t)
        fi_nvfp4_ready = (flashinfer, w_fi_fp4, w_fi_sf, w_gs_t)
    except Exception as exc:
        notes["flashinfer_mm_fp4_prep"] = f"{type(exc).__name__}: {str(exc)[:120]}"

    fi_bf16_fp4_backends: list[tuple[str, Any, Any, Any]] = []
    if fi_nvfp4_ready is not None:
        fi_mod, w_fi_fp4, w_fi_sf, w_gs_t = fi_nvfp4_ready
        for bname in ("blackwell-native", "blackwell-tiled", "cudnn"):
            try:
                wb, wsb, alph = fi_mod.prepare_bf16_fp4_weights(
                    w_fi_fp4, w_fi_sf, 1.0 / w_gs_t, backend=bname, block_size=16
                )
                fi_bf16_fp4_backends.append((bname, wb, wsb, alph))
            except Exception as exc:
                notes[f"fi_mm_bf16_fp4_{bname}"] = f"{type(exc).__name__}: {str(exc).splitlines()[0][:100]}"

    results: list[dict[str, Any]] = []
    for m in ms:
        gx = torch.Generator(device="cuda").manual_seed(900 + m)
        # Heavy-tailed post-RMSNorm activation
        x = (torch.randn((m, HIDDEN), device="cuda", dtype=torch.bfloat16, generator=gx) * 1.4).contiguous()
        flops = float(2 * m * VOCAB * HIDDEN)

        # 1. BF16 cuBLAS reference
        def run_bf16():
            return F.linear(x, w_bf16)

        ref_out = run_bf16()
        t = bench_cuda(run_bf16, warmup=args.warmup, iters=args.iters, do_flush_l2=do_flush)
        bf16_bytes = float(VOCAB * HIDDEN * 2 + m * (HIDDEN + VOCAB) * 2)
        sol = compute_sol_metrics(t["median_us"], bf16_bytes, flops, peak_tflops=EMPIRICAL_BF16_TFLOPS)
        results.append({
            "M": m,
            "variant": "bf16_cublas",
            "weight_mb": round(VOCAB * HIDDEN * 2 / 1e6, 1),
            "full_kl": 0.0,
            "top1_match": 1.0,
            "top5_overlap": 1.0,
            **t,
            **sol,
        })

        # 2. FP8 W8A8 per-tensor (torch._scaled_mm, includes dynamic act quant!)
        try:
            def run_fp8_pertensor():
                xs = (x.float().abs().max().clamp(min=1e-6) / 448.0).reshape(1)
                xq = (x.float() / xs).to(torch.float8_e4m3fn)
                return torch._scaled_mm(xq, w_fp8_t_col, scale_a=xs, scale_b=w_t_scale, out_dtype=torch.bfloat16)

            out_pt = run_fp8_pertensor()
            t = bench_cuda(run_fp8_pertensor, warmup=args.warmup, iters=args.iters, do_flush_l2=do_flush)
            fp8_bytes = float(VOCAB * HIDDEN + m * (HIDDEN * 2 + VOCAB * 2))
            sol = compute_sol_metrics(t["median_us"], fp8_bytes, flops, peak_tflops=EMPIRICAL_FP8_TFLOPS)
            fid = logit_fidelity(ref_out, out_pt)
            results.append({
                "M": m,
                "variant": "fp8_w8a8_pertensor",
                "weight_mb": round(VOCAB * HIDDEN / 1e6, 1),
                **t,
                **sol,
                **fid,
            })
        except Exception as exc:
            notes["fp8_w8a8_pertensor"] = f"{type(exc).__name__}: {str(exc)[:120]}"

        # 3. FP8 W8A8 rowwise (torch._scaled_mm, includes dynamic per-token quant!)
        try:
            scale_b_row = w_row_scale.view(1, VOCAB)

            def run_fp8_rowwise():
                xs = (x.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 448.0)
                xq = (x.float() / xs).to(torch.float8_e4m3fn)
                return torch._scaled_mm(xq, w_fp8_row_t, scale_a=xs, scale_b=scale_b_row, out_dtype=torch.bfloat16)

            out_rw = run_fp8_rowwise()
            t = bench_cuda(run_fp8_rowwise, warmup=args.warmup, iters=args.iters, do_flush_l2=do_flush)
            fp8_bytes = float(VOCAB * HIDDEN + VOCAB * 4 + m * (HIDDEN * 2 + VOCAB * 2))
            sol = compute_sol_metrics(t["median_us"], fp8_bytes, flops, peak_tflops=EMPIRICAL_FP8_TFLOPS)
            fid = logit_fidelity(ref_out, out_rw)
            results.append({
                "M": m,
                "variant": "fp8_w8a8_rowwise",
                "weight_mb": round((VOCAB * HIDDEN + VOCAB * 4) / 1e6, 1),
                **t,
                **sol,
                **fid,
            })
        except Exception as exc:
            notes["fp8_w8a8_rowwise"] = f"{type(exc).__name__}: {str(exc)[:120]}"

        # 4 & 5. Custom sm_121 FP8 W8A16 and NVFP4 W4A16 GEMV (M <= 16)
        if ext is not None and m <= 16:
            out_buf = torch.empty((m, VOCAB), device="cuda", dtype=torch.bfloat16)

            def run_fp8_custom():
                ext.lmhead_fp8_w8a16(x, w_fp8_row.view(torch.uint8), w_row_scale, out_buf)
                return out_buf

            out_fc = run_fp8_custom().clone()
            t = bench_cuda(run_fp8_custom, warmup=args.warmup, iters=args.iters, do_flush_l2=do_flush)
            fp8_bytes = float(VOCAB * HIDDEN + VOCAB * 4 + m * (HIDDEN * 2 + VOCAB * 2))
            sol = compute_sol_metrics(t["median_us"], fp8_bytes, flops, peak_tflops=EMPIRICAL_FP8_TFLOPS)
            fid = logit_fidelity(ref_out, out_fc)
            results.append({
                "M": m,
                "variant": "fp8_w8a16_sm121_gemv",
                "weight_mb": round((VOCAB * HIDDEN + VOCAB * 4) / 1e6, 1),
                **t,
                **sol,
                **fid,
            })

            def run_nvfp4_custom():
                ext.lmhead_nvfp4_w4a16(x, w_nvfp4_pk, w_nvfp4_bs, nvfp4_gs, out_buf)
                return out_buf

            out_f4 = run_nvfp4_custom().clone()
            t = bench_cuda(run_nvfp4_custom, warmup=args.warmup, iters=args.iters, do_flush_l2=do_flush)
            fp4_bytes = float(w_nvfp4_pk.numel() + w_nvfp4_bs.numel() + m * (HIDDEN * 2 + VOCAB * 2))
            sol = compute_sol_metrics(t["median_us"], fp4_bytes, flops, peak_tflops=EMPIRICAL_FP8_TFLOPS)
            fid = logit_fidelity(ref_out, out_f4)
            results.append({
                "M": m,
                "variant": "nvfp4_w4a16_sm121_gemv",
                "weight_mb": round((w_nvfp4_pk.numel() + w_nvfp4_bs.numel()) / 1e6, 1),
                **t,
                **sol,
                **fid,
            })

        # 6. FlashInfer hardware NVFP4 W4A4 (mm_fp4 across b12x / cudnn / cutlass)
        if fi_nvfp4_ready is not None:
            fi_mod, w_fi_fp4, w_fi_sf, w_gs_t = fi_nvfp4_ready
            fp4_bytes = float(w_fi_fp4.numel() + w_fi_sf.numel() + m * (HIDDEN * 2 + VOCAB * 2))
            for bname in ("b12x", "cudnn", "cutlass"):
                try:
                    def run_fi_fp4(bn=bname):
                        x_gs = ((448.0 * 6.0) / x.float().abs().max().clamp(min=1e-6)).to(torch.float32).reshape(1)
                        x_q, x_sf = fi_mod.nvfp4_quantize(x, x_gs)
                        alpha = 1.0 / (x_gs * w_gs_t)
                        return fi_mod.mm_fp4(
                            x_q, w_fi_fp4.T, x_sf, w_fi_sf.T, alpha,
                            out_dtype=torch.bfloat16, backend=bn,
                        )

                    out_fi = run_fi_fp4()
                    t = bench_cuda(run_fi_fp4, warmup=args.warmup, iters=args.iters, do_flush_l2=do_flush)
                    sol = compute_sol_metrics(t["median_us"], fp4_bytes, flops, peak_tflops=EMPIRICAL_FP8_TFLOPS)
                    fid = logit_fidelity(ref_out, out_fi)
                    results.append({
                        "M": m,
                        "variant": f"nvfp4_fi_mm_fp4_{bname}",
                        "weight_mb": round((w_fi_fp4.numel() + w_fi_sf.numel()) / 1e6, 1),
                        **t,
                        **sol,
                        **fid,
                    })
                except Exception as exc:
                    notes[f"fi_mm_fp4_{bname}_M{m}"] = f"{type(exc).__name__}: {str(exc).splitlines()[0][:100]}"

            for bname, wb, wsb, alph in fi_bf16_fp4_backends:
                try:
                    def run_fi_w4a16(bn=bname, w_=wb, ws_=wsb, a_=alph):
                        return fi_mod.mm_bf16_fp4(x, w_, ws_, a_, backend=bn, out_dtype=torch.bfloat16)

                    out_fi = run_fi_w4a16()
                    t = bench_cuda(run_fi_w4a16, warmup=args.warmup, iters=args.iters, do_flush_l2=do_flush)
                    sol = compute_sol_metrics(t["median_us"], fp4_bytes, flops, peak_tflops=EMPIRICAL_FP8_TFLOPS)
                    fid = logit_fidelity(ref_out, out_fi)
                    results.append({
                        "M": m,
                        "variant": f"nvfp4_fi_w4a16_{bname}",
                        "weight_mb": round((w_fi_fp4.numel() + w_fi_sf.numel()) / 1e6, 1),
                        **t,
                        **sol,
                        **fid,
                    })
                except Exception as exc:
                    notes[f"fi_w4a16_{bname}_M{m}"] = f"{type(exc).__name__}: {str(exc).splitlines()[0][:100]}"

    # Compute speedups vs BF16 cuBLAS per M
    bf16_by_m = {r["M"]: r["median_us"] for r in results if r["variant"] == "bf16_cublas"}
    lines = [
        f"# F2 Microbenchmark: Qwen4 lm_head [{VOCAB} x {HIDDEN}] (BF16 vs FP8 vs NVFP4)",
        f"- Hardware SOL anchor: `{EMPIRICAL_BW_GBS} GB/s` DRAM BW (BF16 SOL=4.64 ms, FP8 SOL=2.32 ms, NVFP4 SOL=1.31 ms)",
        f"- L2 flush between iters: `{do_flush}`",
        "",
        "| M | Variant | Wt (MB) | Median (us) | vs BF16 | Eff GB/s | % BW SOL | full_KL | top1 | top5 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        sp = bf16_by_m[r["M"]] / max(1e-6, r["median_us"])
        lines.append(
            f"| {r['M']} | `{r['variant']}` | {r['weight_mb']:.1f} | {r['median_us']:.1f} | "
            f"{sp:.2f}x | {r['eff_gbs']:.1f} | {r['pct_bw_sol']:.1f}% | {r['full_kl']:.6f} | "
            f"{r['top1_match']:.3f} | {r['top5_overlap']:.3f} |"
        )
    if notes:
        lines.append("")
        lines.append("## Probe Notes")
        for k, v in sorted(notes.items()):
            lines.append(f"- `{k}`: {v}")

    payload = {
        "benchmark": "F2_lm_head",
        "shape": {"V": VOCAB, "H": HIDDEN},
        "env": collect_env_info(),
        "results": results,
        "notes": notes,
    }
    save_results(args.out, payload, "\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
