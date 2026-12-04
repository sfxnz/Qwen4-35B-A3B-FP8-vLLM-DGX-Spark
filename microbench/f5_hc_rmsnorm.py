#!/usr/bin/env python3
"""F5 (Track C2): Fused Qwen4 Hyper-Connection (hc=4, lowrank=256, hidden=2048) + GroupedGemmaRMSNorm
microbenchmark on GB10 sm_121 vs PyTorch eager ops and vLLM stock sm_121 Triton ops.

Exact Qwen4 GatedResidual math verified directly from vLLM PR #71659
(`vllm/models/qwen4_exp/nvidia/ops/hc.py`):
  Given residual x [M, 4, 2048] (BF16), norm weight nw [4, 2048] (BF16),
  w_down_inj [260, 8192] (BF16: 256 lowrank + 4 inject), w_up [8192, 256] (BF16):
    1. Combine previous sublayer:
         res_out = x + block_out[:, None, :] * (2.0 * sigmoid(prev_inj / 4.0))[:, :, None]
    2. GroupedGemmaRMSNorm (per stream h in 0..3):
         xn[m, h, :] = (res_out[m, h, :] / rms(res_out[m, h, :])) * (1.0 + nw[h, :])
    3. Down + SiLU + Inject:
         tmp = xn.view(M, 8192) @ w_down_inj.T  # [M, 260]
         lowrank = silu(tmp[:, :256])           # [M, 256]
         inj_next = tmp[:, 256:]                # [M, 4]
    4. Up + Gate Mix:
         gate = (lowrank @ w_up.T).view(M, 4, 2048)
         layer_in = 0.25 * sum_h(sigmoid(gate[:, h, :]) * xn[:, h, :])

Upstream vLLM's fused `qwen4_exp_hc_down_silu` and `qwen4_exp_hc_up_gate_mix` are SM100 tcgen05-only
(`is_device_capability_family(100)` -> False on GB10 sm_121).

This benchmark compares across M in [1, 4, 8, 16, 24, 32, 64, 4096]:
  1. PyTorch eager unfused BF16 ops
  2. vLLM stock sm_121 ops (`hc_combine_norm` + `F.linear` + `silu` + `hc_up_gate_mix_triton`)
  3. Custom sm_121 fused BF16 (1-CTA/stream combine_norm + split-K=4 down_silu + fused up_gate_mix)
  4. Custom sm_121 fused FP8 W8A16 HC (halves 686 MB -> 343 MB across 80 sublayers!)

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
    accuracy_metrics,
    bench_cuda,
    collect_env_info,
    compute_sol_metrics,
    save_results,
)

HC = 4
HIDDEN = 2048
HD = HC * HIDDEN  # 8192
RANK = 256
DN = RANK + HC    # 260
NUM_SUBLAYERS = 80
EPS = 1e-6

_HC_SM121_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace {

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float silu_f(float x) {
    return x * sigmoid_f(x);
}

// Fused hc_combine + GroupedGemmaRMSNorm (exact vLLM Qwen4 math):
//   inj_scale = 2.0f * sigmoid(inj / 4.0f)
//   res_out[m, h, d] = x[m, h, d] + inj_scale * block_out[m, d]
//   xn[m, h, d]      = res_out * rsqrt(mean(res_out^2) + eps) * (1 + nw[h, d])
// Grid: (M, 4), Block: 256 (each thread holds 8 elems in regs -> full H=2048 stays in regs!).
__global__ void hc_combine_gemma_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ block_out,
    const __nv_bfloat16* __restrict__ inj,
    const __nv_bfloat16* __restrict__ nw,
    __nv_bfloat16* __restrict__ res_out,
    __nv_bfloat16* __restrict__ xn_out,
    float eps
) {
    constexpr int H = 2048;
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int base = tid * 8;

    const float inj_scale = 2.0f * sigmoid_f(__bfloat162float(inj[m * 4 + h]) * 0.25f);
    const size_t x_off = ((size_t)m * 4 + h) * H + base;
    const size_t b_off = (size_t)m * H + base;
    const size_t w_off = (size_t)h * H + base;

    const uint4 xv = *reinterpret_cast<const uint4*>(x + x_off);
    const uint4 bv = *reinterpret_cast<const uint4*>(block_out + b_off);
    const uint4 wv = *reinterpret_cast<const uint4*>(nw + w_off);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);

    float r[8];
    float sq = 0.0f;
    uint4 rv_u4;
    __nv_bfloat162* rp = reinterpret_cast<__nv_bfloat162*>(&rv_u4);

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 xf = __bfloat1622float2(xp[j]);
        const float2 bf = __bfloat1622float2(bp[j]);
        const __nv_bfloat162 rb = __floats2bfloat162_rn(
            fmaf(inj_scale, bf.x, xf.x), fmaf(inj_scale, bf.y, xf.y)
        );
        rp[j] = rb;
        const float2 rf = __bfloat1622float2(rb);
        r[j * 2 + 0] = rf.x;
        r[j * 2 + 1] = rf.y;
        sq = fmaf(rf.x, rf.x, sq);
        sq = fmaf(rf.y, rf.y, sq);
    }
    *reinterpret_cast<uint4*>(res_out + x_off) = rv_u4;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    __shared__ float smem[8];
    if ((tid & 31) == 0) smem[tid >> 5] = sq;
    __syncthreads();
    float tot = (tid < 8) ? smem[tid] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
    if (tid == 0) smem[0] = rsqrtf(tot / (float)H + eps);
    __syncthreads();
    const float inv_rms = smem[0];

    uint4 xn_u4;
    __nv_bfloat162* xnp = reinterpret_cast<__nv_bfloat162*>(&xn_u4);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 wf = __bfloat1622float2(wp[j]);
        xnp[j] = __floats2bfloat162_rn(
            r[j * 2 + 0] * inv_rms * (1.0f + wf.x),
            r[j * 2 + 1] * inv_rms * (1.0f + wf.y)
        );
    }
    *reinterpret_cast<uint4*>(xn_out + x_off) = xn_u4;
}

// Split-K=4 BF16 down_proj partial (65 * 4 = 260 CTAs -> 5.4 full waves across 48 GB10 SMs!).
template <int MAX_M>
__global__ void hc_down_bf16_splitk_kernel(
    const __nv_bfloat16* __restrict__ xn,
    const __nv_bfloat16* __restrict__ w_down,
    float* __restrict__ partial,                  // [4, M, 260]
    int M
) {
    constexpr int K = 8192;
    constexpr int K_SPLIT = K / 4; // 2048
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int sp = blockIdx.y;
    if (row >= 260) return;

    const int k0 = sp * K_SPLIT;
    const __nv_bfloat16* wrow = w_down + (size_t)row * K + k0;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    // 32 lanes * 8 BF16 = 256 elems/step -> 8 steps cover 2048.
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int kb = step * 256 + lane * 8;
        const uint4 wu = *reinterpret_cast<const uint4*>(wrow + kb);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wu);
        float2 wf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wp[j]);
        for (int m = 0; m < M; ++m) {
            const uint4 xu = *reinterpret_cast<const uint4*>(xn + (size_t)m * K + k0 + kb);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xu);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 xf = __bfloat1622float2(xp[j]);
                acc[m] = fmaf(wf[j].x, xf.x, acc[m]);
                acc[m] = fmaf(wf[j].y, xf.y, acc[m]);
            }
        }
    }
    for (int m = 0; m < M; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) partial[((size_t)sp * M + m) * 260 + row] = v;
    }
}

// Split-K=4 FP8 W8A16 down_proj partial.
template <int MAX_M>
__global__ void hc_down_fp8_splitk_kernel(
    const __nv_bfloat16* __restrict__ xn,
    const uint8_t* __restrict__ w_down_u8,
    const float* __restrict__ w_down_s,
    float* __restrict__ partial,
    int M
) {
    constexpr int K = 8192;
    constexpr int K_SPLIT = K / 4; // 2048
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int sp = blockIdx.y;
    if (row >= 260) return;

    const int k0 = sp * K_SPLIT;
    const uint8_t* wrow = w_down_u8 + (size_t)row * K + k0;
    const float sc = w_down_s[row];
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    // 32 lanes * 16 FP8 = 512 elems/step -> 4 steps cover 2048.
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
            wf[j*4+0] = f0.x * sc; wf[j*4+1] = f0.y * sc; wf[j*4+2] = f1.x * sc; wf[j*4+3] = f1.y * sc;
        }
        for (int m = 0; m < M; ++m) {
            const uint4 x0 = *reinterpret_cast<const uint4*>(xn + (size_t)m * K + k0 + kb);
            const uint4 x1 = *reinterpret_cast<const uint4*>(xn + (size_t)m * K + k0 + kb + 8);
            const __nv_bfloat162* xv0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* xv1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 a0 = __bfloat1622float2(xv0[j]);
                const float2 a1 = __bfloat1622float2(xv1[j]);
                acc[m] = fmaf(wf[j*2+0], a0.x, acc[m]); acc[m] = fmaf(wf[j*2+1], a0.y, acc[m]);
                acc[m] = fmaf(wf[8+j*2+0], a1.x, acc[m]); acc[m] = fmaf(wf[8+j*2+1], a1.y, acc[m]);
            }
        }
    }
    for (int m = 0; m < M; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) partial[((size_t)sp * M + m) * 260 + row] = v;
    }
}

__global__ void hc_down_reduce_silu_kernel(
    const float* __restrict__ partial,
    __nv_bfloat16* __restrict__ lowrank,
    __nv_bfloat16* __restrict__ inj_out,
    int M
) {
    const int m = blockIdx.x;
    const int c = threadIdx.x;
    if (c >= 260) return;
    float s = partial[((size_t)0 * M + m) * 260 + c]
            + partial[((size_t)1 * M + m) * 260 + c]
            + partial[((size_t)2 * M + m) * 260 + c]
            + partial[((size_t)3 * M + m) * 260 + c];
    if (c < 256) lowrank[(size_t)m * 256 + c] = __float2bfloat16(silu_f(s));
    else inj_out[(size_t)m * 4 + (c - 256)] = __float2bfloat16(s);
}

// Exact vLLM up_gate_mix (BF16): 0.25 * sum_{h=0..3} sigmoid(gate_h) * xn_h.
template <int MAX_M>
__global__ void hc_up_gate_mix_bf16_smallm_kernel(
    const __nv_bfloat16* __restrict__ lowrank,
    const __nv_bfloat16* __restrict__ xn,
    const __nv_bfloat16* __restrict__ w_up,
    __nv_bfloat16* __restrict__ out,
    int M
) {
    constexpr int H = 2048;
    constexpr int R = 256;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d = blockIdx.x * 4 + warp;
    if (d >= H) return;

    __shared__ __align__(16) __nv_bfloat16 slr[MAX_M * R];
    const uint4* lru4 = reinterpret_cast<const uint4*>(lowrank);
    uint4* slru4 = reinterpret_cast<uint4*>(slr);
    for (int i = threadIdx.x; i < (M * R) / 8; i += blockDim.x) slru4[i] = lru4[i];
    __syncthreads();

    float out_acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) out_acc[m] = 0.0f;

    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const uint4 wu = *reinterpret_cast<const uint4*>(w_up + ((size_t)h * H + d) * R + lane * 8);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wu);
        float2 wf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wp[j]);
        for (int m = 0; m < M; ++m) {
            const uint4 lu = *reinterpret_cast<const uint4*>(slr + m * R + lane * 8);
            const __nv_bfloat162* lp = reinterpret_cast<const __nv_bfloat162*>(&lu);
            float g = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 lf = __bfloat1622float2(lp[j]);
                g = fmaf(wf[j].x, lf.x, g);
                g = fmaf(wf[j].y, lf.y, g);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) g += __shfl_xor_sync(0xffffffffu, g, off);
            if (lane == 0) {
                const float xv = __bfloat162float(xn[((size_t)m * 4 + h) * H + d]);
                out_acc[m] = fmaf(sigmoid_f(g), xv, out_acc[m]);
            }
        }
    }
    if (lane == 0) {
        for (int m = 0; m < M; ++m) out[(size_t)m * H + d] = __float2bfloat16(out_acc[m] * 0.25f);
    }
}

// Exact vLLM up_gate_mix (FP8 W8A16): 0.25 * sum_{h=0..3} sigmoid(gate_h) * xn_h.
template <int MAX_M>
__global__ void hc_up_gate_mix_fp8_smallm_kernel(
    const __nv_bfloat16* __restrict__ lowrank,
    const __nv_bfloat16* __restrict__ xn,
    const uint8_t* __restrict__ w_up_u8,
    const float* __restrict__ w_up_s,
    __nv_bfloat16* __restrict__ out,
    int M
) {
    constexpr int H = 2048;
    constexpr int R = 256;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d = blockIdx.x * 4 + warp;
    if (d >= H) return;

    __shared__ __align__(16) __nv_bfloat16 slr[MAX_M * R];
    const uint4* lru4 = reinterpret_cast<const uint4*>(lowrank);
    uint4* slru4 = reinterpret_cast<uint4*>(slr);
    for (int i = threadIdx.x; i < (M * R) / 8; i += blockDim.x) slru4[i] = lru4[i];
    __syncthreads();

    float out_acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) out_acc[m] = 0.0f;

    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const size_t row_idx = (size_t)h * H + d;
        const float sc = w_up_s[row_idx];
        const uint2 wu = *reinterpret_cast<const uint2*>(w_up_u8 + row_idx * R + lane * 8);
        const uint32_t ww[2] = {wu.x, wu.y};
        float wf[8];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float2 f0 = __half22float2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(ww[j] & 0xFFFFu), __NV_E4M3));
            const float2 f1 = __half22float2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(ww[j] >> 16), __NV_E4M3));
            wf[j*4+0] = f0.x * sc; wf[j*4+1] = f0.y * sc; wf[j*4+2] = f1.x * sc; wf[j*4+3] = f1.y * sc;
        }
        for (int m = 0; m < M; ++m) {
            const uint4 lu = *reinterpret_cast<const uint4*>(slr + m * R + lane * 8);
            const __nv_bfloat162* lp = reinterpret_cast<const __nv_bfloat162*>(&lu);
            float g = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 lf = __bfloat1622float2(lp[j]);
                g = fmaf(wf[j*2+0], lf.x, g);
                g = fmaf(wf[j*2+1], lf.y, g);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) g += __shfl_xor_sync(0xffffffffu, g, off);
            if (lane == 0) {
                const float xv = __bfloat162float(xn[((size_t)m * 4 + h) * H + d]);
                out_acc[m] = fmaf(sigmoid_f(g), xv, out_acc[m]);
            }
        }
    }
    if (lane == 0) {
        for (int m = 0; m < M; ++m) out[(size_t)m * H + d] = __float2bfloat16(out_acc[m] * 0.25f);
    }
}

} // namespace

void hc_combine_norm(
    torch::Tensor x, torch::Tensor block_out, torch::Tensor inj, torch::Tensor nw,
    torch::Tensor res_out, torch::Tensor xn_out, float eps
) {
    const int M = (int)x.size(0);
    hc_combine_gemma_rmsnorm_kernel<<<dim3(M, 4), dim3(256)>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(block_out.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(inj.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(res_out.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(xn_out.data_ptr()),
        eps
    );
}

void hc_mix_bf16_smallm(
    torch::Tensor xn, torch::Tensor w_down, torch::Tensor w_up,
    torch::Tensor partial, torch::Tensor lowrank, torch::Tensor inj_out, torch::Tensor out
) {
    const int M = (int)xn.size(0);
    dim3 gd((260 + 3) / 4, 4), gu(2048 / 4), b(128);
    if (M <= 1) {
        hc_down_bf16_splitk_kernel<1><<<gd, b>>>(
            reinterpret_cast<const __nv_bfloat16*>(xn.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w_down.data_ptr()),
            partial.data_ptr<float>(), M);
        hc_down_reduce_silu_kernel<<<dim3(M), dim3(288)>>>(
            partial.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(lowrank.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(inj_out.data_ptr()), M);
        hc_up_gate_mix_bf16_smallm_kernel<1><<<gu, b>>>(
            reinterpret_cast<const __nv_bfloat16*>(lowrank.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(xn.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M);
    } else if (M <= 8) {
        hc_down_bf16_splitk_kernel<8><<<gd, b>>>(
            reinterpret_cast<const __nv_bfloat16*>(xn.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w_down.data_ptr()),
            partial.data_ptr<float>(), M);
        hc_down_reduce_silu_kernel<<<dim3(M), dim3(288)>>>(
            partial.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(lowrank.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(inj_out.data_ptr()), M);
        hc_up_gate_mix_bf16_smallm_kernel<8><<<gu, b>>>(
            reinterpret_cast<const __nv_bfloat16*>(lowrank.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(xn.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M);
    } else {
        hc_down_bf16_splitk_kernel<16><<<gd, b>>>(
            reinterpret_cast<const __nv_bfloat16*>(xn.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w_down.data_ptr()),
            partial.data_ptr<float>(), M);
        hc_down_reduce_silu_kernel<<<dim3(M), dim3(288)>>>(
            partial.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(lowrank.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(inj_out.data_ptr()), M);
        hc_up_gate_mix_bf16_smallm_kernel<16><<<gu, b>>>(
            reinterpret_cast<const __nv_bfloat16*>(lowrank.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(xn.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M);
    }
}

void hc_mix_fp8_smallm(
    torch::Tensor xn, torch::Tensor w_down_u8, torch::Tensor w_down_s,
    torch::Tensor w_up_u8, torch::Tensor w_up_s,
    torch::Tensor partial, torch::Tensor lowrank, torch::Tensor inj_out, torch::Tensor out
) {
    const int M = (int)xn.size(0);
    dim3 gd((260 + 3) / 4, 4), gu(2048 / 4), b(128);
    if (M <= 1) {
        hc_down_fp8_splitk_kernel<1><<<gd, b>>>(
            reinterpret_cast<const __nv_bfloat16*>(xn.data_ptr()),
            w_down_u8.data_ptr<uint8_t>(), w_down_s.data_ptr<float>(),
            partial.data_ptr<float>(), M);
        hc_down_reduce_silu_kernel<<<dim3(M), dim3(288)>>>(
            partial.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(lowrank.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(inj_out.data_ptr()), M);
        hc_up_gate_mix_fp8_smallm_kernel<1><<<gu, b>>>(
            reinterpret_cast<const __nv_bfloat16*>(lowrank.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(xn.data_ptr()),
            w_up_u8.data_ptr<uint8_t>(), w_up_s.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M);
    } else if (M <= 8) {
        hc_down_fp8_splitk_kernel<8><<<gd, b>>>(
            reinterpret_cast<const __nv_bfloat16*>(xn.data_ptr()),
            w_down_u8.data_ptr<uint8_t>(), w_down_s.data_ptr<float>(),
            partial.data_ptr<float>(), M);
        hc_down_reduce_silu_kernel<<<dim3(M), dim3(288)>>>(
            partial.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(lowrank.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(inj_out.data_ptr()), M);
        hc_up_gate_mix_fp8_smallm_kernel<8><<<gu, b>>>(
            reinterpret_cast<const __nv_bfloat16*>(lowrank.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(xn.data_ptr()),
            w_up_u8.data_ptr<uint8_t>(), w_up_s.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M);
    } else {
        hc_down_fp8_splitk_kernel<16><<<gd, b>>>(
            reinterpret_cast<const __nv_bfloat16*>(xn.data_ptr()),
            w_down_u8.data_ptr<uint8_t>(), w_down_s.data_ptr<float>(),
            partial.data_ptr<float>(), M);
        hc_down_reduce_silu_kernel<<<dim3(M), dim3(288)>>>(
            partial.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(lowrank.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(inj_out.data_ptr()), M);
        hc_up_gate_mix_fp8_smallm_kernel<16><<<gu, b>>>(
            reinterpret_cast<const __nv_bfloat16*>(lowrank.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(xn.data_ptr()),
            w_up_u8.data_ptr<uint8_t>(), w_up_s.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("hc_combine_norm", &hc_combine_norm, "Fused HC combine + GroupedGemmaRMSNorm");
    m.def("hc_mix_bf16_smallm", &hc_mix_bf16_smallm, "Fused sm_121 BF16 split-K HC down_silu + up_gate_mix");
    m.def("hc_mix_fp8_smallm", &hc_mix_fp8_smallm, "Fused sm_121 FP8 W8A16 split-K HC down_silu + up_gate_mix");
}
"""


def _load_ext():
    from torch.utils.cpp_extension import load_inline

    cc = torch.cuda.get_device_capability(0)
    arch = f"sm_{cc[0]}{cc[1]}a" if cc[0] >= 10 else f"sm_{cc[0]}{cc[1]}"
    return load_inline(
        name="qwen4_f5_hc_sm121_v2_ext",
        cpp_sources="",
        cuda_sources=_HC_SM121_CUDA_SRC,
        extra_cuda_cflags=["-O3", f"-arch={arch}", "--use_fast_math"],
        verbose=False,
    )


def eager_hc_sublayer(
    x: torch.Tensor,
    block_out: torch.Tensor,
    prev_inj: torch.Tensor,
    nw: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Exact Qwen4 GatedResidual math matching vLLM PR #71659
    inj_scale = 2.0 * torch.sigmoid(prev_inj.float() / float(HC))
    res = (x.float() + inj_scale.unsqueeze(-1) * block_out.float().unsqueeze(1)).to(torch.bfloat16)
    rf = res.float()
    inv_rms = torch.rsqrt(rf.pow(2).mean(dim=-1, keepdim=True) + EPS)
    xn = (rf * inv_rms * (1.0 + nw.float().unsqueeze(0))).to(torch.bfloat16)
    xn_flat = xn.view(x.shape[0], HD)
    tmp = F.linear(xn_flat, w_down)
    lowrank = F.silu(tmp[:, :RANK])
    inj_next = tmp[:, RANK:]
    gate = F.linear(lowrank, w_up).view(x.shape[0], HC, HIDDEN)
    layer_in = (torch.sigmoid(gate.float()) * xn.float()).sum(dim=1).div(float(HC)).to(torch.bfloat16)
    return res, layer_in, inj_next


def main() -> int:
    parser = argparse.ArgumentParser(description="F5: Qwen4 Hyper-Connection + RMSNorm microbenchmark.")
    parser.add_argument("--ms", default="1,4,8,16,24,32,64,4096", help="Comma-separated M values")
    parser.add_argument("--iters", type=int, default=30, help="Timed iterations")
    parser.add_argument("--warmup", type=int, default=8, help="Warmup iterations")
    parser.add_argument("--no-flush-l2", action="store_true", help="Disable L2 flush")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path")
    args = parser.parse_args()

    ms = [int(v) for v in args.ms.split(",") if v.strip()]
    do_flush = not args.no_flush_l2

    print("[F5] Compiling custom sm_121 split-K fused Hyper-Connection + GroupedGemmaRMSNorm kernels...", flush=True)
    ext = _load_ext()

    vllm_hc = None
    notes: dict[str, str] = {}
    try:
        from vllm.models.qwen4_exp.nvidia.ops import hc as hc_ops  # type: ignore

        vllm_hc = hc_ops
        notes["vllm_hc_sm100_down"] = str(hc_ops.hc_down_silu_sm100_supported(
            torch.empty((DN, HD), dtype=torch.bfloat16, device="cuda"), HC, RANK
        ))
        notes["vllm_hc_tcgen05_up"] = str(hc_ops.hc_up_gate_mix_tcgen05_supported(
            torch.empty((HD, RANK), dtype=torch.bfloat16, device="cuda"), HC
        ))
    except Exception as exc:
        notes["vllm_hc_probe"] = f"{type(exc).__name__}: {str(exc)[:120]}"

    g = torch.Generator(device="cuda").manual_seed(555)
    nw = (torch.randn((HC, HIDDEN), device="cuda", dtype=torch.bfloat16, generator=g) * 0.1).contiguous()
    w_down = (torch.randn((DN, HD), device="cuda", dtype=torch.bfloat16, generator=g) * 0.03).contiguous()
    w_up = (torch.randn((HD, RANK), device="cuda", dtype=torch.bfloat16, generator=g) * 0.03).contiguous()

    wd_s = (w_down.float().abs().amax(dim=-1).clamp(min=1e-6) / 448.0).contiguous()
    wd_fp8 = (w_down.float() / wd_s[:, None]).to(torch.float8_e4m3fn).contiguous()
    wu_s = (w_up.float().abs().amax(dim=-1).clamp(min=1e-6) / 448.0).contiguous()
    wu_fp8 = (w_up.float() / wu_s[:, None]).to(torch.float8_e4m3fn).contiguous()

    bf16_wt_bytes = (DN * HD + HD * RANK + HC * HIDDEN) * 2
    fp8_wt_bytes = (DN * HD + HD * RANK) + (DN + HD) * 4 + HC * HIDDEN * 2

    results: list[dict[str, Any]] = []
    for m in ms:
        gx = torch.Generator(device="cuda").manual_seed(600 + m)
        x = (torch.randn((m, HC, HIDDEN), device="cuda", dtype=torch.bfloat16, generator=gx) * 0.8).contiguous()
        block_out = (torch.randn((m, HIDDEN), device="cuda", dtype=torch.bfloat16, generator=gx) * 0.4).contiguous()
        prev_inj = (torch.randn((m, HC), device="cuda", dtype=torch.bfloat16, generator=gx) * 0.5).contiguous()

        act_bytes = m * (HC * HIDDEN * 4 + HIDDEN * 4 + HC * 4)
        bf16_bytes = float(bf16_wt_bytes + act_bytes)
        fp8_bytes = float(fp8_wt_bytes + act_bytes)
        flops = float(2 * m * (DN * HD + HD * RANK))
        iters = args.iters if m <= 64 else 15

        # 1. PyTorch eager unfused baseline
        def run_eager():
            return eager_hc_sublayer(x, block_out, prev_inj, nw, w_down, w_up)

        ref_res, ref_lin, ref_inj = run_eager()
        t = bench_cuda(run_eager, warmup=args.warmup, iters=iters, do_flush_l2=do_flush)
        sol = compute_sol_metrics(t["median_us"], bf16_bytes, flops, peak_tflops=EMPIRICAL_BF16_TFLOPS)
        results.append({
            "M": m, "variant": "pytorch_eager_bf16",
            "80sub_ms": round(t["median_us"] * NUM_SUBLAYERS / 1000.0, 2),
            "rel_rms": 0.0, **t, **sol,
        })

        # 2. vLLM stock sm_121 Triton ops (hc_combine_norm + F.linear + hc_up_gate_mix_triton)
        if vllm_hc is not None:
            try:
                x_flat = x.view(m, HD)
                nw_flat = nw.view(HD)

                def run_vllm_stock():
                    res, xn = vllm_hc.hc_combine_norm(x_flat, block_out, prev_inj, nw_flat, EPS, HC)
                    tmp = F.linear(xn, w_down)
                    lr = F.silu(tmp[:, :RANK])
                    inj_n = tmp[:, RANK:]
                    lin = vllm_hc.hc_up_gate_mix_triton(lr, xn, w_up)
                    return res, lin, inj_n

                _, v_lin, _ = run_vllm_stock()
                t = bench_cuda(run_vllm_stock, warmup=args.warmup, iters=iters, do_flush_l2=do_flush)
                sol = compute_sol_metrics(t["median_us"], bf16_bytes, flops, peak_tflops=EMPIRICAL_BF16_TFLOPS)
                acc = accuracy_metrics(ref_lin, v_lin)
                results.append({
                    "M": m, "variant": "vllm_stock_triton_bf16",
                    "80sub_ms": round(t["median_us"] * NUM_SUBLAYERS / 1000.0, 2),
                    **t, **sol, **acc,
                })
            except Exception as exc:
                notes[f"vllm_stock_M{m}"] = f"{type(exc).__name__}: {str(exc)[:120]}"

        # 3. Custom sm_121 fused BF16 + FP8 W8A16
        res_buf = torch.empty_like(x)
        xn_buf = torch.empty_like(x)
        part_buf = torch.empty((4, m, DN), device="cuda", dtype=torch.float32)
        lr_buf = torch.empty((m, RANK), device="cuda", dtype=torch.bfloat16)
        inj_buf = torch.empty((m, HC), device="cuda", dtype=torch.bfloat16)
        lin_buf = torch.empty((m, HIDDEN), device="cuda", dtype=torch.bfloat16)

        if m <= 16:
            def run_fused_bf16():
                ext.hc_combine_norm(x, block_out, prev_inj, nw, res_buf, xn_buf, EPS)
                ext.hc_mix_bf16_smallm(xn_buf, w_down, w_up, part_buf, lr_buf, inj_buf, lin_buf)
                return res_buf, lin_buf, inj_buf

            _, c_lin, _ = run_fused_bf16()
            t = bench_cuda(run_fused_bf16, warmup=args.warmup, iters=iters, do_flush_l2=do_flush)
            sol = compute_sol_metrics(t["median_us"], bf16_bytes, flops, peak_tflops=EMPIRICAL_BF16_TFLOPS)
            acc = accuracy_metrics(ref_lin, c_lin)
            results.append({
                "M": m, "variant": "fused_sm121_bf16_splitk",
                "80sub_ms": round(t["median_us"] * NUM_SUBLAYERS / 1000.0, 2),
                **t, **sol, **acc,
            })

            def run_fused_fp8():
                ext.hc_combine_norm(x, block_out, prev_inj, nw, res_buf, xn_buf, EPS)
                ext.hc_mix_fp8_smallm(
                    xn_buf, wd_fp8.view(torch.uint8), wd_s, wu_fp8.view(torch.uint8), wu_s,
                    part_buf, lr_buf, inj_buf, lin_buf
                )
                return res_buf, lin_buf, inj_buf

            _, f8_lin, _ = run_fused_fp8()
            t = bench_cuda(run_fused_fp8, warmup=args.warmup, iters=iters, do_flush_l2=do_flush)
            sol = compute_sol_metrics(t["median_us"], fp8_bytes, flops, peak_tflops=EMPIRICAL_BF16_TFLOPS)
            acc = accuracy_metrics(ref_lin, f8_lin)
            results.append({
                "M": m, "variant": "fused_sm121_fp8_splitk",
                "80sub_ms": round(t["median_us"] * NUM_SUBLAYERS / 1000.0, 2),
                **t, **sol, **acc,
            })
        else:
            def run_fused_large_m():
                ext.hc_combine_norm(x, block_out, prev_inj, nw, res_buf, xn_buf, EPS)
                tmp = F.linear(xn_buf.view(m, HD), w_down)
                lr = F.silu(tmp[:, :RANK])
                inj_n = tmp[:, RANK:]
                if vllm_hc is not None:
                    lin = vllm_hc.hc_up_gate_mix_triton(lr, xn_buf.view(m, HD), w_up)
                else:
                    gate = F.linear(lr, w_up).view(m, HC, HIDDEN)
                    lin = (torch.sigmoid(gate.float()) * xn_buf.float()).sum(dim=1).div(float(HC)).to(torch.bfloat16)
                return res_buf, lin, inj_n

            _, lm_lin, _ = run_fused_large_m()
            t = bench_cuda(run_fused_large_m, warmup=args.warmup, iters=iters, do_flush_l2=do_flush)
            sol = compute_sol_metrics(t["median_us"], bf16_bytes, flops, peak_tflops=EMPIRICAL_BF16_TFLOPS)
            acc = accuracy_metrics(ref_lin, lm_lin)
            results.append({
                "M": m, "variant": "fused_comb_norm_plus_triton",
                "80sub_ms": round(t["median_us"] * NUM_SUBLAYERS / 1000.0, 2),
                **t, **sol, **acc,
            })

    eager_by_m = {r["M"]: r["median_us"] for r in results if r["variant"] == "pytorch_eager_bf16"}
    lines = [
        f"# F5 Microbenchmark: Qwen4 Hyper-Connection (hc={HC}, lowrank={RANK}, H={HIDDEN}) + GroupedGemmaRMSNorm",
        f"- 80 sublayers BF16 weight volume: `{bf16_wt_bytes * NUM_SUBLAYERS / 1e6:.1f} MB` (SOL = `{bf16_wt_bytes * NUM_SUBLAYERS / 1e9 / EMPIRICAL_BW_GBS * 1e3:.2f} ms`), FP8 = `{fp8_wt_bytes * NUM_SUBLAYERS / 1e6:.1f} MB` (SOL = `{fp8_wt_bytes * NUM_SUBLAYERS / 1e9 / EMPIRICAL_BW_GBS * 1e3:.2f} ms`)",
        f"- L2 flush between iters: `{do_flush}`",
        "",
        "| M | Variant | Median (us) | 80 sublayers (ms) | vs Eager | Eff GB/s | % BW SOL | rel_rms |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        sp = eager_by_m[r["M"]] / max(1e-6, r["median_us"])
        lines.append(
            f"| {r['M']} | `{r['variant']}` | {r['median_us']:.1f} | {r['80sub_ms']:.2f} | "
            f"{sp:.2f}x | {r['eff_gbs']:.1f} | {r['pct_bw_sol']:.1f}% | {r['rel_rms']:.5f} |"
        )
    if notes:
        lines.append("")
        lines.append("## Probe Notes")
        for k, v in sorted(notes.items()):
            lines.append(f"- `{k}`: {v}")

    payload = {
        "benchmark": "F5_hc_rmsnorm",
        "shape": {"HC": HC, "HIDDEN": HIDDEN, "RANK": RANK, "NUM_SUBLAYERS": NUM_SUBLAYERS},
        "env": collect_env_info(),
        "results": results,
        "notes": notes,
    }
    save_results(args.out, payload, "\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
