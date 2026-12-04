#!/usr/bin/env python3
"""F3 (Track B2): Online FP8 quantization (W8A16 / W8A8 block-128 vs per-channel vs MXFP8 cuDNN)
microbenchmark for Qwen4-35B-A3B-FP8 BF16 dense shapes on GB10 sm_121.

Qwen4 BF16 dense projections audited from config.json (total ~3.50 GB/step in BF16):
  - GDN linear_attn (30 layers, ~2.023 GB BF16):
      * gdn_in_qkv   : K=2048 -> N=8192 (Q=2048, K=2048, V=4096)
      * gdn_in_qkv6k : K=2048 -> N=6144 (alternate fused qkv shape check)
      * gdn_in_z     : K=2048 -> N=4096
      * gdn_out      : K=4096 -> N=2048
  - Full Attention QSA (10 layers, ~0.545 GB BF16):
      * qsa_q_gated  : K=2048 -> N=8192 (16*256 Q + 16*256 sigmoid gate)
      * qsa_q_4k     : K=2048 -> N=4096
      * qsa_kv       : K=2048 -> N=1024 (2*256 K + 2*256 V)
      * qsa_o        : K=4096 -> N=2048
      * qsa_idx_qk   : K=2048 -> N=640  (indexer 4Q+1K x 128)
  - Shared Expert (40 layers, ~0.252 GB BF16):
      * shared_gu    : K=2048 -> N=1024
      * shared_dn    : K=512  -> N=2048
  - Hyper-Connection (80 sublayers, ~0.686 GB BF16):
      * hc_down_inj  : K=8192 -> N=260  (256 lowrank + 4 inject; padded 384/256 for TC check)
      * hc_down_256  : K=8192 -> N=256
      * hc_up        : K=256  -> N=8192

Sweeps M in [1, 4, 8, 16, 32, 512, 4096] so both decode bandwidth wins AND prefill compute
crossovers (guarding against Marlin small/large-M prefill traps!) are quantified.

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

# (name, K, N, layer_count_in_model)
QWEN4_DENSE_SHAPES: list[tuple[str, int, int, int]] = [
    ("gdn_in_qkv", 2048, 8192, 30),
    ("gdn_in_qkv6k", 2048, 6144, 0),  # reference check (0 in sum to avoid double count with 8192)
    ("gdn_in_z", 2048, 4096, 30),
    ("gdn_out", 4096, 2048, 30),
    ("qsa_q_gated", 2048, 8192, 10),
    ("qsa_q_4k", 2048, 4096, 0),
    ("qsa_kv", 2048, 1024, 10),
    ("qsa_o", 4096, 2048, 10),
    ("qsa_idx_qk", 2048, 640, 10),
    ("shared_gu", 2048, 1024, 40),
    ("shared_dn", 512, 2048, 40),
    ("hc_down_256", 8192, 256, 80),
    ("hc_up", 256, 8192, 80),
]

# Custom sm_121 W8A16 per-channel FP8 GEMV for arbitrary K (multiple of 128) and M <= 16.
_DENSE_FP8_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace {

template <int MAX_M>
__global__ void dense_fp8_w8a16_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,       // [M, K]
    const uint8_t* __restrict__ w_u8,          // [N, K] FP8 E4M3
    const float* __restrict__ row_scale,       // [N] FP32
    __nv_bfloat16* __restrict__ out,           // [M, N]
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const uint8_t* wrow = w_u8 + (size_t)row * K;
    const float sc = row_scale[row];

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    // 32 lanes * 16 elems = 512 elems/step (handles K >= 512; for K=256 only lanes 0..15 work)
    for (int kbase = 0; kbase < K; kbase += 512) {
        const int kb = kbase + lane * 16;
        if (kb < K) {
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
                const uint4 x0 = *reinterpret_cast<const uint4*>(x + (size_t)m * K + kb);
                const uint4 x1 = *reinterpret_cast<const uint4*>(x + (size_t)m * K + kb + 8);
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
    }

    for (int m = 0; m < M; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) out[(size_t)m * N + row] = __float2bfloat16(v * sc);
    }
}

} // namespace

void dense_fp8_w8a16(torch::Tensor x, torch::Tensor w_u8, torch::Tensor row_scale, torch::Tensor out) {
    const int M = (int)x.size(0);
    const int K = (int)x.size(1);
    const int N = (int)w_u8.size(0);
    dim3 g((N + 3) / 4);
    dim3 b(128);
    if (M <= 1) {
        dense_fp8_w8a16_gemv_kernel<1><<<g, b>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            w_u8.data_ptr<uint8_t>(), row_scale.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, N, K);
    } else if (M <= 8) {
        dense_fp8_w8a16_gemv_kernel<8><<<g, b>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            w_u8.data_ptr<uint8_t>(), row_scale.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, N, K);
    } else {
        dense_fp8_w8a16_gemv_kernel<16><<<g, b>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            w_u8.data_ptr<uint8_t>(), row_scale.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, N, K);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("dense_fp8_w8a16", &dense_fp8_w8a16, "Dense FP8 W8A16 sm_121 GEMV");
}
"""


def _load_ext():
    from torch.utils.cpp_extension import load_inline

    cc = torch.cuda.get_device_capability(0)
    arch = f"sm_{cc[0]}{cc[1]}a" if cc[0] >= 10 else f"sm_{cc[0]}{cc[1]}"
    return load_inline(
        name="qwen4_f3_dense_fp8_ext",
        cpp_sources="",
        cuda_sources=_DENSE_FP8_CUDA_SRC,
        extra_cuda_cflags=["-O3", f"-arch={arch}", "--use_fast_math"],
        verbose=False,
    )


def quantize_fp8_block128(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n, k = w_bf16.shape
    wf = w_bf16.float().view(n // 128, 128, k // 128, 128)
    scale = (wf.abs().amax(dim=(1, 3)).clamp(min=1e-6) / 448.0).contiguous()
    wq = (wf / scale[:, None, :, None]).reshape(n, k).to(torch.float8_e4m3fn).contiguous()
    return wq, scale


def main() -> int:
    parser = argparse.ArgumentParser(description="F3: Qwen4 BF16 dense shapes online FP8 microbenchmark.")
    parser.add_argument("--ms", default="1,4,8,16,32,512,4096", help="Comma-separated M values")
    parser.add_argument("--iters", type=int, default=25, help="Timed iterations")
    parser.add_argument("--warmup", type=int, default=6, help="Warmup iterations")
    parser.add_argument("--no-flush-l2", action="store_true", help="Disable L2 flush")
    parser.add_argument("--skip-custom", action="store_true", help="Skip custom sm_121 W8A16 GEMV")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path")
    args = parser.parse_args()

    ms = [int(v) for v in args.ms.split(",") if v.strip()]
    do_flush = not args.no_flush_l2

    ext = None
    notes: dict[str, str] = {}
    if not args.skip_custom:
        try:
            print("[F3] Compiling custom sm_121 dense W8A16 FP8 GEMV...", flush=True)
            ext = _load_ext()
        except Exception as exc:
            notes["custom_w8a16"] = f"UNAVAILABLE: {type(exc).__name__}: {exc}"

    # Probe FlashInfer mm_mxfp8(cudnn) and vLLM w8a8 block-128 scaled_mm
    has_fi_mxfp8 = False
    fi_mod = None
    try:
        import flashinfer  # type: ignore

        if hasattr(flashinfer, "mm_mxfp8") and hasattr(flashinfer, "mxfp8_quantize"):
            has_fi_mxfp8 = True
            fi_mod = flashinfer
    except Exception as exc:
        notes["flashinfer_mxfp8"] = f"UNAVAILABLE: {type(exc).__name__}: {exc}"

    w8a8_block_fn = None
    try:
        from vllm.model_executor.layers.quantization.utils.fp8_utils import (
            per_token_group_quant_fp8,
            w8a8_triton_block_scaled_mm,
        )

        w8a8_block_fn = (w8a8_triton_block_scaled_mm, per_token_group_quant_fp8)
    except Exception as exc:
        notes["vllm_w8a8_block128"] = f"UNAVAILABLE: {type(exc).__name__}: {exc}"

    results: list[dict[str, Any]] = []

    for sname, k_dim, n_dim, n_layers in QWEN4_DENSE_SHAPES:
        g = torch.Generator(device="cuda").manual_seed(1000 + k_dim + n_dim)
        w_bf16 = (torch.randn((n_dim, k_dim), device="cuda", dtype=torch.bfloat16, generator=g) * 0.04).contiguous()

        # Per-channel FP8
        row_s = (w_bf16.float().abs().amax(dim=-1).clamp(min=1e-6) / 448.0).contiguous()
        w_fp8_row = (w_bf16.float() / row_s[:, None]).to(torch.float8_e4m3fn).contiguous()
        w_fp8_row_t = w_fp8_row.T
        scale_b_row = row_s.view(1, n_dim)

        # Block-128x128 FP8 (for shapes divisible by 128)
        w_fp8_b128, s_b128 = (
            quantize_fp8_block128(w_bf16) if (n_dim % 128 == 0 and k_dim % 128 == 0) else (None, None)
        )

        # MXFP8 weights (for FlashInfer cuDNN at large M)
        w_mx, w_mx_sf = (None, None)
        if has_fi_mxfp8 and (n_dim % 128 == 0 and k_dim % 128 == 0):
            try:
                w_mx, w_mx_sf = fi_mod.mxfp8_quantize(w_bf16, is_sf_swizzled_layout=True)
            except Exception as exc:
                notes[f"mxfp8_quant_{sname}"] = f"{type(exc).__name__}: {str(exc)[:100]}"

        for m in ms:
            gx = torch.Generator(device="cuda").manual_seed(2000 + m)
            x = (torch.randn((m, k_dim), device="cuda", dtype=torch.bfloat16, generator=gx) * 0.8).contiguous()
            flops = float(2 * m * n_dim * k_dim)
            bf16_bytes = float(n_dim * k_dim * 2 + m * (k_dim + n_dim) * 2)
            fp8_bytes = float(n_dim * k_dim + m * (k_dim + n_dim) * 2)
            iters = args.iters if m <= 512 else 15

            # 1. BF16 cuBLAS
            def run_bf16():
                return F.linear(x, w_bf16)

            ref = run_bf16()
            t = bench_cuda(run_bf16, warmup=args.warmup, iters=iters, do_flush_l2=do_flush)
            sol = compute_sol_metrics(t["median_us"], bf16_bytes, flops, peak_tflops=EMPIRICAL_BF16_TFLOPS)
            results.append({
                "shape": sname, "K": k_dim, "N": n_dim, "layers": n_layers, "M": m,
                "variant": "bf16_cublas", "rel_rms": 0.0, **t, **sol,
            })

            # 2. FP8 W8A8 per-channel (torch._scaled_mm, includes dynamic per-token quant)
            try:
                def run_fp8_row():
                    xs = x.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 448.0
                    xq = (x.float() / xs).to(torch.float8_e4m3fn)
                    return torch._scaled_mm(xq, w_fp8_row_t, scale_a=xs, scale_b=scale_b_row, out_dtype=torch.bfloat16)

                out_r = run_fp8_row()
                t = bench_cuda(run_fp8_row, warmup=args.warmup, iters=iters, do_flush_l2=do_flush)
                sol = compute_sol_metrics(t["median_us"], fp8_bytes, flops, peak_tflops=EMPIRICAL_FP8_TFLOPS)
                acc = accuracy_metrics(ref, out_r)
                results.append({
                    "shape": sname, "K": k_dim, "N": n_dim, "layers": n_layers, "M": m,
                    "variant": "fp8_w8a8_perchannel", **t, **sol, **acc,
                })
            except Exception as exc:
                notes["fp8_w8a8_perchannel"] = f"{type(exc).__name__}: {str(exc)[:100]}"

            # 3. FP8 W8A8 block-128x128 (vLLM Triton kernel, includes dynamic group-128 quant)
            if w8a8_block_fn is not None and w_fp8_b128 is not None:
                try:
                    mm_fn, q_fn = w8a8_block_fn

                    def run_b128():
                        xq, xs = q_fn(x, group_size=128)
                        return mm_fn(xq, w_fp8_b128, xs, s_b128, [128, 128], output_dtype=torch.bfloat16)

                    out_b = run_b128()
                    t = bench_cuda(run_b128, warmup=args.warmup, iters=iters, do_flush_l2=do_flush)
                    sol = compute_sol_metrics(t["median_us"], fp8_bytes, flops, peak_tflops=EMPIRICAL_FP8_TFLOPS)
                    acc = accuracy_metrics(ref, out_b)
                    results.append({
                        "shape": sname, "K": k_dim, "N": n_dim, "layers": n_layers, "M": m,
                        "variant": "fp8_w8a8_block128", **t, **sol, **acc,
                    })
                except Exception as exc:
                    notes["vllm_w8a8_block128_run"] = f"{type(exc).__name__}: {str(exc)[:120]}"

            # 4. FlashInfer MXFP8 cuDNN (M >= 512, 128-aligned)
            if w_mx is not None and m >= 512 and m % 128 == 0:
                try:
                    def run_mxfp8():
                        x_mx, x_sf = fi_mod.mxfp8_quantize(x, is_sf_swizzled_layout=True)
                        return fi_mod.mm_mxfp8(x_mx, w_mx.T, x_sf, w_mx_sf, out_dtype=torch.bfloat16, backend="cudnn")

                    out_mx = run_mxfp8()
                    t = bench_cuda(run_mxfp8, warmup=args.warmup, iters=iters, do_flush_l2=do_flush)
                    sol = compute_sol_metrics(t["median_us"], fp8_bytes, flops, peak_tflops=EMPIRICAL_FP8_TFLOPS)
                    acc = accuracy_metrics(ref, out_mx)
                    results.append({
                        "shape": sname, "K": k_dim, "N": n_dim, "layers": n_layers, "M": m,
                        "variant": "mxfp8_cudnn", **t, **sol, **acc,
                    })
                except Exception as exc:
                    notes["mxfp8_cudnn_run"] = f"{type(exc).__name__}: {str(exc)[:120]}"

            # 5. Custom sm_121 W8A16 FP8 GEMV (M <= 16)
            if ext is not None and m <= 16:
                out_c = torch.empty((m, n_dim), device="cuda", dtype=torch.bfloat16)

                def run_w8a16():
                    ext.dense_fp8_w8a16(x, w_fp8_row.view(torch.uint8), row_s, out_c)
                    return out_c

                out_snap = run_w8a16().clone()
                t = bench_cuda(run_w8a16, warmup=args.warmup, iters=iters, do_flush_l2=do_flush)
                sol = compute_sol_metrics(t["median_us"], fp8_bytes, flops, peak_tflops=EMPIRICAL_FP8_TFLOPS)
                acc = accuracy_metrics(ref, out_snap)
                results.append({
                    "shape": sname, "K": k_dim, "N": n_dim, "layers": n_layers, "M": m,
                    "variant": "fp8_w8a16_sm121_gemv", **t, **sol, **acc,
                })

    # Aggregate full-model dense step projection across weighted shapes (layers > 0)
    proj_ms: dict[tuple[int, str], float] = {}
    for r in results:
        if r["layers"] > 0:
            key = (r["M"], r["variant"])
            proj_ms[key] = proj_ms.get(key, 0.0) + (r["median_us"] * r["layers"] / 1000.0)

    lines = [
        "# F3 Microbenchmark: Qwen4 BF16 Dense Projections Online FP8 Quantization",
        f"- Hardware SOL anchor: `{EMPIRICAL_BW_GBS} GB/s` DRAM BW, `{EMPIRICAL_BF16_TFLOPS} TFLOPS` BF16, `{EMPIRICAL_FP8_TFLOPS} TFLOPS` FP8",
        f"- L2 flush between iters: `{do_flush}`",
        "",
        "## Full-Model Dense Projection Total (40L GDN + QSA + Shared + 80x HC)",
        "| M | Variant | Projected Total (ms/step) | vs BF16 |",
        "|---:|---|---:|---:|",
    ]
    for m in ms:
        bf16_tot = proj_ms.get((m, "bf16_cublas"), 0.0)
        for v in sorted({k[1] for k in proj_ms if k[0] == m}):
            tot = proj_ms[(m, v)]
            sp = bf16_tot / max(1e-6, tot) if bf16_tot > 0 else 0.0
            lines.append(f"| {m} | `{v}` | {tot:.2f} | {sp:.2f}x |")

    lines.extend([
        "",
        "## Per-Shape Breakdown (Key M = 1, 8, 32, 4096)",
        "| Shape (K->N, L) | M | Variant | Median (us) | Eff GB/s | % BW SOL | TFLOPS | rel_rms |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ])
    for r in results:
        if r["M"] not in (1, 8, 32, 4096):
            continue
        lines.append(
            f"| `{r['shape']}` ({r['K']}->{r['N']}, {r['layers']}L) | {r['M']} | `{r['variant']}` | "
            f"{r['median_us']:.1f} | {r['eff_gbs']:.1f} | {r['pct_bw_sol']:.1f}% | "
            f"{r['eff_tflops']:.2f} | {r['rel_rms']:.5f} |"
        )
    if notes:
        lines.append("")
        lines.append("## Probe Notes")
        for k, v in sorted(notes.items()):
            lines.append(f"- `{k}`: {v}")

    payload = {
        "benchmark": "F3_dense_fp8",
        "env": collect_env_info(),
        "projected_total_ms": {f"M{m}_{v}": round(val, 3) for (m, v), val in sorted(proj_ms.items())},
        "results": results,
        "notes": notes,
    }
    save_results(args.out, payload, "\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
