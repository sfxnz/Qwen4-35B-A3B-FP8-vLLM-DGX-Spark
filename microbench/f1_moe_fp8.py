#!/usr/bin/env python3
"""F1 (Track C1): Block-128x128 FP8 MoE fast-falsification microbenchmark on GB10 sm_121.

Exact Qwen4-35B-A3B-FP8 routed MoE geometry:
  - num_experts = 256, top_k = 8, hidden_size = 2048, moe_intermediate_size = 512
  - w13: [256, 1024, 2048] float8_e4m3fn + [256, 8, 16] float32 (block 128x128)
  - w2 : [256, 2048, 512]  float8_e4m3fn + [256, 16, 4] float32 (block 128x128)
  - Active bytes per active unique expert: (1024*2048 + 2048*512) B = 3.146 MB (+ 768 B scales)
  - At M=1 (8 experts): 25.17 MB/layer -> 1.007 GB / 40 layers -> 4.60 ms BW SOL @ 219.0 GB/s.

Sweeps M in [1, 4, 5, 8, 16, 24, 32, 64, 4096] comparing:
  1. vLLM Triton block-128x128 FP8 MoE (PR #71367 SM120 default, via oracle/fp8 & fused_experts)
  2. vLLM DeepGEMM grouped FP8 MoE (stock auto default on SM121, with UE8M0 scale conversion)
  3. vLLM Marlin / Humming / CUTLASS FP8 MoE (via vLLM oracle/fp8)
  4. Custom Blackwell sm_121 zero-padding vectorized FP8 block-128x128 prototypes:
       - custom_sm121_smallm  (per-(tok,slot) zero-padding fused w13+SwiGLU + w2 reduce)
       - custom_sm121_grouped (expert-grouped weight reuse for M=4..32 so shared experts load ONCE!)

MIT License - Copyright (c) 2026 sfxnz.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    EMPIRICAL_BW_GBS,
    EMPIRICAL_FP8_TFLOPS,
    accuracy_metrics,
    bench_cuda,
    collect_env_info,
    compute_sol_metrics,
    save_results,
)

NUM_EXPERTS = 256
TOP_K = 8
HIDDEN = 2048
INTER = 512
BLOCK_N = 128
BLOCK_K = 128
NUM_LAYERS = 40

_CUSTOM_MOE_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace {

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

// Per-(tok, slot) zero-padding w13 + SwiGLU (optimal when expert reuse is ~1.0, e.g. M=1..5).
__global__ void fp8_b128_w13_swiglu_smallm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w13,
    const float* __restrict__ w13_scale,
    const int32_t* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ act_out,
    int M, int top_k
) {
    constexpr int H = 2048;
    constexpr int I = 512;
    constexpr int K_BLOCKS = H / 128;

    const int pair_id = blockIdx.y;
    const int tok = pair_id / top_k;
    const int eid = topk_ids[pair_id];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int out_n = blockIdx.x * 4 + warp;
    if (out_n >= I) return;

    __shared__ __align__(16) __nv_bfloat16 sx[H];
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x + (size_t)tok * H);
    uint4* sx_u4 = reinterpret_cast<uint4*>(sx);
    for (int i = threadIdx.x; i < H / 8; i += blockDim.x) sx_u4[i] = x_u4[i];
    __syncthreads();

    const int gate_row = out_n;
    const int up_row = out_n + I;
    const uint8_t* w_gate_row = w13 + ((size_t)eid * (2 * I) + gate_row) * H;
    const uint8_t* w_up_row = w13 + ((size_t)eid * (2 * I) + up_row) * H;
    const float* s_gate = w13_scale + ((size_t)eid * 8 + (gate_row >> 7)) * K_BLOCKS;
    const float* s_up = w13_scale + ((size_t)eid * 8 + (up_row >> 7)) * K_BLOCKS;

    float g_acc = 0.0f, u_acc = 0.0f;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int k_base = step * 512 + lane * 16;
        const int kb = k_base >> 7;
        const float sg = s_gate[kb];
        const float su = s_up[kb];

        const uint4 wg_u4 = *reinterpret_cast<const uint4*>(w_gate_row + k_base);
        const uint4 wu_u4 = *reinterpret_cast<const uint4*>(w_up_row + k_base);
        const uint4 x0 = *reinterpret_cast<const uint4*>(sx + k_base);
        const uint4 x1 = *reinterpret_cast<const uint4*>(sx + k_base + 8);
        const uint32_t wg_w[4] = {wg_u4.x, wg_u4.y, wg_u4.z, wg_u4.w};
        const uint32_t wu_w[4] = {wu_u4.x, wu_u4.y, wu_u4.z, wu_u4.w};
        const __nv_bfloat162* xv = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* xv2 = reinterpret_cast<const __nv_bfloat162*>(&x1);

        float g_blk = 0.0f, u_blk = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf0 = __bfloat1622float2((j < 2) ? xv[j * 2] : xv2[(j - 2) * 2]);
            const float2 xf1 = __bfloat1622float2((j < 2) ? xv[j * 2 + 1] : xv2[(j - 2) * 2 + 1]);
            const float2 gf0 = __half22float2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(wg_w[j] & 0xFFFFu), __NV_E4M3));
            const float2 gf1 = __half22float2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(wg_w[j] >> 16), __NV_E4M3));
            const float2 uf0 = __half22float2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(wu_w[j] & 0xFFFFu), __NV_E4M3));
            const float2 uf1 = __half22float2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(wu_w[j] >> 16), __NV_E4M3));
            g_blk = fmaf(gf0.x, xf0.x, g_blk); g_blk = fmaf(gf0.y, xf0.y, g_blk);
            g_blk = fmaf(gf1.x, xf1.x, g_blk); g_blk = fmaf(gf1.y, xf1.y, g_blk);
            u_blk = fmaf(uf0.x, xf0.x, u_blk); u_blk = fmaf(uf0.y, xf0.y, u_blk);
            u_blk = fmaf(uf1.x, xf1.x, u_blk); u_blk = fmaf(uf1.y, xf1.y, u_blk);
        }
        g_acc = fmaf(g_blk, sg, g_acc);
        u_acc = fmaf(u_blk, su, u_acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        g_acc += __shfl_xor_sync(0xffffffffu, g_acc, off);
        u_acc += __shfl_xor_sync(0xffffffffu, u_acc, off);
    }
    if (lane == 0) act_out[(size_t)pair_id * I + out_n] = __float2bfloat16(silu_f(g_acc) * u_acc);
}

__global__ void fp8_b128_w2_reduce_smallm_kernel(
    const __nv_bfloat16* __restrict__ act,
    const uint8_t* __restrict__ w2,
    const float* __restrict__ w2_scale,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ out,
    int M, int top_k
) {
    constexpr int H = 2048;
    constexpr int I = 512;
    constexpr int K_BLOCKS = I / 128;

    const int tok = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int out_n = blockIdx.x * 8 + warp;
    if (out_n >= H) return;
    const int nb = out_n >> 7;
    const int kb = (lane * 16) >> 7;

    __shared__ __align__(16) __nv_bfloat16 sact[8 * I];
    const uint4* act_u4 = reinterpret_cast<const uint4*>(act + (size_t)tok * top_k * I);
    uint4* sact_u4 = reinterpret_cast<uint4*>(sact);
    const int total_u4 = (top_k * I) / 8;
    for (int i = threadIdx.x; i < total_u4; i += blockDim.x) sact_u4[i] = act_u4[i];
    __syncthreads();

    float total = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        const int eid = topk_ids[(size_t)tok * top_k + slot];
        const float rw = topk_weights[(size_t)tok * top_k + slot];
        const float sc = w2_scale[((size_t)eid * 16 + nb) * K_BLOCKS + kb];
        const uint4 w_u4 = *reinterpret_cast<const uint4*>(w2 + ((size_t)eid * H + out_n) * I + lane * 16);
        const uint4 a0 = *reinterpret_cast<const uint4*>(sact + slot * I + lane * 16);
        const uint4 a1 = *reinterpret_cast<const uint4*>(sact + slot * I + lane * 16 + 8);
        const uint32_t ww[4] = {w_u4.x, w_u4.y, w_u4.z, w_u4.w};
        const __nv_bfloat162* av = reinterpret_cast<const __nv_bfloat162*>(&a0);
        const __nv_bfloat162* av2 = reinterpret_cast<const __nv_bfloat162*>(&a1);

        float blk = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 af0 = __bfloat1622float2((j < 2) ? av[j * 2] : av2[(j - 2) * 2]);
            const float2 af1 = __bfloat1622float2((j < 2) ? av[j * 2 + 1] : av2[(j - 2) * 2 + 1]);
            const float2 wf0 = __half22float2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(ww[j] & 0xFFFFu), __NV_E4M3));
            const float2 wf1 = __half22float2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(ww[j] >> 16), __NV_E4M3));
            blk = fmaf(wf0.x, af0.x, blk); blk = fmaf(wf0.y, af0.y, blk);
            blk = fmaf(wf1.x, af1.x, blk); blk = fmaf(wf1.y, af1.y, blk);
        }
        total = fmaf(blk * sc, rw, total);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) total += __shfl_xor_sync(0xffffffffu, total, off);
    if (lane == 0) out[(size_t)tok * H + out_n] = __float2bfloat16(total);
}

// Expert-grouped w13 + SwiGLU: each active unique expert's weight row is read ONCE from DRAM
// and multiplied against all pairs routed to it (chunks of up to 8 pairs/pass).
// Grid: (INTER / 4 = 128, num_active_experts), Block: 128.
__global__ void fp8_b128_w13_swiglu_grouped_kernel(
    const __nv_bfloat16* __restrict__ x,          // [M, 2048]
    const uint8_t* __restrict__ w13,              // [E, 1024, 2048]
    const float* __restrict__ w13_scale,          // [E, 8, 16]
    const int32_t* __restrict__ active_experts,   // [num_active]
    const int32_t* __restrict__ exp_offsets,      // [num_active + 1]
    const int32_t* __restrict__ sorted_pairs,     // [M * top_k]
    __nv_bfloat16* __restrict__ act_out,          // [M * top_k, 512]
    int top_k
) {
    constexpr int H = 2048;
    constexpr int I = 512;
    constexpr int K_BLOCKS = H / 128;
    constexpr int CHUNK = 8;

    const int e_slot = blockIdx.y;
    const int eid = active_experts[e_slot];
    const int p_start = exp_offsets[e_slot];
    const int p_end = exp_offsets[e_slot + 1];
    const int count = p_end - p_start;
    if (count <= 0) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int out_n = blockIdx.x * 4 + warp;
    if (out_n >= I) return;

    const int gate_row = out_n;
    const int up_row = out_n + I;
    const uint8_t* w_gate_row = w13 + ((size_t)eid * (2 * I) + gate_row) * H;
    const uint8_t* w_up_row = w13 + ((size_t)eid * (2 * I) + up_row) * H;
    const float* s_gate = w13_scale + ((size_t)eid * 8 + (gate_row >> 7)) * K_BLOCKS;
    const float* s_up = w13_scale + ((size_t)eid * 8 + (up_row >> 7)) * K_BLOCKS;

    for (int base = p_start; base < p_end; base += CHUNK) {
        const int n_cur = (base + CHUNK <= p_end) ? CHUNK : (p_end - base);
        int pids[CHUNK];
        int toks[CHUNK];
        float g_acc[CHUNK];
        float u_acc[CHUNK];
        #pragma unroll
        for (int c = 0; c < CHUNK; ++c) {
            g_acc[c] = 0.0f;
            u_acc[c] = 0.0f;
            if (c < n_cur) {
                pids[c] = sorted_pairs[base + c];
                toks[c] = pids[c] / top_k;
            }
        }

        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int k_base = step * 512 + lane * 16;
            const int kb = k_base >> 7;
            const float sg = s_gate[kb];
            const float su = s_up[kb];

            const uint4 wg_u4 = *reinterpret_cast<const uint4*>(w_gate_row + k_base);
            const uint4 wu_u4 = *reinterpret_cast<const uint4*>(w_up_row + k_base);
            const uint32_t wg_w[4] = {wg_u4.x, wg_u4.y, wg_u4.z, wg_u4.w};
            const uint32_t wu_w[4] = {wu_u4.x, wu_u4.y, wu_u4.z, wu_u4.w};
            float gf[16], uf[16];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 g0 = __half22float2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(wg_w[j] & 0xFFFFu), __NV_E4M3));
                const float2 g1 = __half22float2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(wg_w[j] >> 16), __NV_E4M3));
                const float2 u0 = __half22float2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(wu_w[j] & 0xFFFFu), __NV_E4M3));
                const float2 u1 = __half22float2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(wu_w[j] >> 16), __NV_E4M3));
                gf[j*4+0] = g0.x * sg; gf[j*4+1] = g0.y * sg; gf[j*4+2] = g1.x * sg; gf[j*4+3] = g1.y * sg;
                uf[j*4+0] = u0.x * su; uf[j*4+1] = u0.y * su; uf[j*4+2] = u1.x * su; uf[j*4+3] = u1.y * su;
            }
            for (int c = 0; c < n_cur; ++c) {
                const uint4 x0 = *reinterpret_cast<const uint4*>(x + (size_t)toks[c] * H + k_base);
                const uint4 x1 = *reinterpret_cast<const uint4*>(x + (size_t)toks[c] * H + k_base + 8);
                const __nv_bfloat162* xv0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* xv1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 a0 = __bfloat1622float2(xv0[j]);
                    const float2 a1 = __bfloat1622float2(xv1[j]);
                    g_acc[c] = fmaf(gf[j*2+0], a0.x, g_acc[c]); g_acc[c] = fmaf(gf[j*2+1], a0.y, g_acc[c]);
                    g_acc[c] = fmaf(gf[8+j*2+0], a1.x, g_acc[c]); g_acc[c] = fmaf(gf[8+j*2+1], a1.y, g_acc[c]);
                    u_acc[c] = fmaf(uf[j*2+0], a0.x, u_acc[c]); u_acc[c] = fmaf(uf[j*2+1], a0.y, u_acc[c]);
                    u_acc[c] = fmaf(uf[8+j*2+0], a1.x, u_acc[c]); u_acc[c] = fmaf(uf[8+j*2+1], a1.y, u_acc[c]);
                }
            }
        }
        for (int c = 0; c < n_cur; ++c) {
            float gv = g_acc[c], uv = u_acc[c];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                gv += __shfl_xor_sync(0xffffffffu, gv, off);
                uv += __shfl_xor_sync(0xffffffffu, uv, off);
            }
            if (lane == 0) act_out[(size_t)pids[c] * I + out_n] = __float2bfloat16(silu_f(gv) * uv);
        }
    }
}

// Expert-grouped w2 + weighted FP32 atomicAdd into output buffer (each active expert w2 read ONCE!).
// Grid: (H / 8 = 256, num_active_experts), Block: 256.
__global__ void fp8_b128_w2_grouped_kernel(
    const __nv_bfloat16* __restrict__ act,        // [M * top_k, 512]
    const uint8_t* __restrict__ w2,               // [E, 2048, 512]
    const float* __restrict__ w2_scale,           // [E, 16, 4]
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const float* __restrict__ topk_weights,       // [M * top_k]
    float* __restrict__ out_f32,                  // [M, 2048]
    int top_k
) {
    constexpr int H = 2048;
    constexpr int I = 512;
    constexpr int K_BLOCKS = I / 128;
    constexpr int CHUNK = 8;

    const int e_slot = blockIdx.y;
    const int eid = active_experts[e_slot];
    const int p_start = exp_offsets[e_slot];
    const int p_end = exp_offsets[e_slot + 1];
    if (p_end <= p_start) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int out_n = blockIdx.x * 8 + warp;
    if (out_n >= H) return;
    const int nb = out_n >> 7;
    const int kb = (lane * 16) >> 7;
    const float sc = w2_scale[((size_t)eid * 16 + nb) * K_BLOCKS + kb];

    const uint4 w_u4 = *reinterpret_cast<const uint4*>(w2 + ((size_t)eid * H + out_n) * I + lane * 16);
    const uint32_t ww[4] = {w_u4.x, w_u4.y, w_u4.z, w_u4.w};
    float wf[16];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f0 = __half22float2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(ww[j] & 0xFFFFu), __NV_E4M3));
        const float2 f1 = __half22float2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(ww[j] >> 16), __NV_E4M3));
        wf[j*4+0] = f0.x * sc; wf[j*4+1] = f0.y * sc; wf[j*4+2] = f1.x * sc; wf[j*4+3] = f1.y * sc;
    }

    for (int base = p_start; base < p_end; base += CHUNK) {
        const int n_cur = (base + CHUNK <= p_end) ? CHUNK : (p_end - base);
        for (int c = 0; c < n_cur; ++c) {
            const int pid = sorted_pairs[base + c];
            const int tok = pid / top_k;
            const float rw = topk_weights[pid];
            const uint4 a0 = *reinterpret_cast<const uint4*>(act + (size_t)pid * I + lane * 16);
            const uint4 a1 = *reinterpret_cast<const uint4*>(act + (size_t)pid * I + lane * 16 + 8);
            const __nv_bfloat162* av0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
            const __nv_bfloat162* av1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
            float acc = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 p0 = __bfloat1622float2(av0[j]);
                const float2 p1 = __bfloat1622float2(av1[j]);
                acc = fmaf(wf[j*2+0], p0.x, acc); acc = fmaf(wf[j*2+1], p0.y, acc);
                acc = fmaf(wf[8+j*2+0], p1.x, acc); acc = fmaf(wf[8+j*2+1], p1.y, acc);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
            if (lane == 0) atomicAdd(&out_f32[(size_t)tok * H + out_n], acc * rw);
        }
    }
}

} // namespace

void qwen4_fp8_moe_smallm(
    torch::Tensor x, torch::Tensor w13_u8, torch::Tensor w13_scale,
    torch::Tensor w2_u8, torch::Tensor w2_scale,
    torch::Tensor topk_ids, torch::Tensor topk_weights,
    torch::Tensor act_buf, torch::Tensor out
) {
    const int M = (int)x.size(0);
    const int top_k = (int)topk_ids.size(1);
    auto stream = c10::cuda::getCurrentCUDAStream();
    fp8_b128_w13_swiglu_smallm_kernel<<<dim3(512 / 4, M * top_k), dim3(128), 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        w13_u8.data_ptr<uint8_t>(), w13_scale.data_ptr<float>(),
        topk_ids.data_ptr<int32_t>(), reinterpret_cast<__nv_bfloat16*>(act_buf.data_ptr()),
        M, top_k
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    fp8_b128_w2_reduce_smallm_kernel<<<dim3(2048 / 8, M), dim3(256), 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(act_buf.data_ptr()),
        w2_u8.data_ptr<uint8_t>(), w2_scale.data_ptr<float>(),
        topk_ids.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, top_k
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void qwen4_fp8_moe_grouped(
    torch::Tensor x, torch::Tensor w13_u8, torch::Tensor w13_scale,
    torch::Tensor w2_u8, torch::Tensor w2_scale,
    torch::Tensor active_experts, torch::Tensor exp_offsets, torch::Tensor sorted_pairs,
    torch::Tensor topk_weights_flat,
    torch::Tensor act_buf, torch::Tensor out_f32, torch::Tensor out_bf16, int top_k
) {
    const int num_active = (int)active_experts.size(0);
    auto stream = c10::cuda::getCurrentCUDAStream();
    out_f32.zero_();
    fp8_b128_w13_swiglu_grouped_kernel<<<dim3(512 / 4, num_active), dim3(128), 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        w13_u8.data_ptr<uint8_t>(), w13_scale.data_ptr<float>(),
        active_experts.data_ptr<int32_t>(), exp_offsets.data_ptr<int32_t>(),
        sorted_pairs.data_ptr<int32_t>(), reinterpret_cast<__nv_bfloat16*>(act_buf.data_ptr()),
        top_k
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    fp8_b128_w2_grouped_kernel<<<dim3(2048 / 8, num_active), dim3(256), 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(act_buf.data_ptr()),
        w2_u8.data_ptr<uint8_t>(), w2_scale.data_ptr<float>(),
        active_experts.data_ptr<int32_t>(), exp_offsets.data_ptr<int32_t>(),
        sorted_pairs.data_ptr<int32_t>(), topk_weights_flat.data_ptr<float>(),
        out_f32.data_ptr<float>(), top_k
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    out_bf16.copy_(out_f32);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("qwen4_fp8_moe_smallm", &qwen4_fp8_moe_smallm, "Qwen4 sm_121 block-128 FP8 small-M MoE");
    m.def("qwen4_fp8_moe_grouped", &qwen4_fp8_moe_grouped, "Qwen4 sm_121 expert-grouped block-128 FP8 MoE");
}
"""


def _load_custom_moe_ext():
    from torch.utils.cpp_extension import load_inline

    cc = torch.cuda.get_device_capability(0)
    arch = f"sm_{cc[0]}{cc[1]}a" if cc[0] >= 10 else f"sm_{cc[0]}{cc[1]}"
    return load_inline(
        name="qwen4_f1_moe_proto_v3_ext",
        cpp_sources="",
        cuda_sources=_CUSTOM_MOE_CUDA_SRC,
        extra_cuda_cflags=["-O3", f"-arch={arch}", "--use_fast_math"],
        verbose=False,
    )


def make_block_fp8_weights(
    num_experts: int, out_dim: int, in_dim: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cuda").manual_seed(seed)
    w_fp32 = torch.randn((num_experts, out_dim, in_dim), device="cuda", dtype=torch.float32, generator=g) * 0.04
    nb, kb = out_dim // BLOCK_N, in_dim // BLOCK_K
    blocks = w_fp32.view(num_experts, nb, BLOCK_N, kb, BLOCK_K)
    amax = blocks.abs().amax(dim=(2, 4)).clamp(min=1e-6)
    scale = amax / 448.0
    w_scaled = (blocks / scale[:, :, None, :, None]).reshape(num_experts, out_dim, in_dim)
    w_fp8 = w_scaled.to(torch.float8_e4m3fn).contiguous()
    return w_fp8, scale.contiguous()


def dequant_block_fp8(w_fp8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    e, out_dim, in_dim = w_fp8.shape
    nb, kb = out_dim // BLOCK_N, in_dim // BLOCK_K
    w_f = w_fp8.float().view(e, nb, BLOCK_N, kb, BLOCK_K)
    return (w_f * scale[:, :, None, :, None]).reshape(e, out_dim, in_dim)


def reference_moe(
    x: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_s: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_s: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    m = x.shape[0]
    out = torch.zeros((m, HIDDEN), device=x.device, dtype=torch.float32)
    uniq = torch.unique(topk_ids).tolist()
    w13_cache = {e: dequant_block_fp8(w13_fp8[e : e + 1], w13_s[e : e + 1])[0] for e in uniq}
    w2_cache = {e: dequant_block_fp8(w2_fp8[e : e + 1], w2_s[e : e + 1])[0] for e in uniq}
    xf = x.float()
    for t in range(m):
        for k in range(TOP_K):
            e = int(topk_ids[t, k].item())
            rw = float(topk_weights[t, k].item())
            gu = xf[t] @ w13_cache[e].T
            g, u = gu[:INTER], gu[INTER:]
            out[t] += rw * ((F.silu(g) * u) @ w2_cache[e].T)
    return out.to(torch.bfloat16)


def make_routing(m: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cuda").manual_seed(seed + m)
    logits = torch.randn((m, NUM_EXPERTS), device="cuda", dtype=torch.float32, generator=g)
    topk_w, topk_ids = torch.topk(F.softmax(logits, dim=-1), k=TOP_K, dim=-1)
    topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)).contiguous()
    return topk_ids.to(torch.int32).contiguous(), topk_w.to(torch.float32).contiguous()


def build_expert_groups(topk_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group flat pair indices (0..M*TOP_K-1) by expert ID on GPU."""
    flat = topk_ids.reshape(-1)
    sorted_e, sorted_pairs = torch.sort(flat)
    active_experts, counts = torch.unique_consecutive(sorted_e, return_counts=True)
    offsets = torch.zeros(active_experts.numel() + 1, device=flat.device, dtype=torch.int32)
    offsets[1:] = torch.cumsum(counts, dim=0, dtype=torch.int32)
    return active_experts.to(torch.int32).contiguous(), offsets, sorted_pairs.to(torch.int32).contiguous()


def build_vllm_oracle_backend(
    backend_str: str,
    w13_src: torch.Tensor,
    w13_s_src: torch.Tensor,
    w2_src: torch.Tensor,
    w2_s_src: torch.Tensor,
):
    """Instantiate a real vLLM oracle/fp8 backend (triton, deep_gemm, marlin, humming, cutlass)."""
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
        convert_to_fp8_moe_kernel_format,
        make_fp8_moe_kernel,
        make_fp8_moe_quant_config,
        select_fp8_moe_backend,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8Dynamic128Sym,
        kFp8Static128BlockSym,
    )

    p_cfg = FusedMoEParallelConfig.make_no_parallel()
    moe_cfg = FusedMoEConfig(
        num_experts=NUM_EXPERTS,
        experts_per_token=TOP_K,
        hidden_dim=HIDDEN,
        intermediate_size=INTER,
        num_local_experts=NUM_EXPERTS,
        num_logical_experts=NUM_EXPERTS,
        activation=MoEActivation.SILU,
        device=torch.device("cuda"),
        routing_method=RoutingMethodType.Renormalize,
        moe_parallel_config=p_cfg,
        in_dtype=torch.bfloat16,
        moe_backend=backend_str,
        max_num_tokens=4096,
    )

    backend_enum, experts_cls = select_fp8_moe_backend(
        moe_cfg,
        weight_key=kFp8Static128BlockSym,
        activation_key=kFp8Dynamic128Sym,
        allow_vllm_cutlass=(backend_str == "cutlass"),
    )
    if experts_cls is None:
        raise RuntimeError(f"oracle returned experts_cls=None for backend={backend_str} (resolved={backend_enum})")

    class _DummyLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight_block_size = [BLOCK_N, BLOCK_K]
            self.moe_config = moe_cfg
            self.num_experts = NUM_EXPERTS
            self.local_num_experts = NUM_EXPERTS
            self.hidden_size = HIDDEN
            self.intermediate_size_per_partition = INTER
            self.params_dtype = torch.bfloat16
            self.orig_dtype = torch.bfloat16
            self.layer_name = "f1_moe_layer"
            self.w13_weight = nn.Parameter(w13_src.clone(), requires_grad=False)
            self.w2_weight = nn.Parameter(w2_src.clone(), requires_grad=False)
            self.w13_weight_scale_inv = nn.Parameter(w13_s_src.clone(), requires_grad=False)
            self.w2_weight_scale_inv = nn.Parameter(w2_s_src.clone(), requires_grad=False)

    layer = _DummyLayer()
    w13_k, w2_k, w13_sk, w2_sk = convert_to_fp8_moe_kernel_format(
        backend_enum,
        layer,
        layer.w13_weight.data,
        layer.w2_weight.data,
        layer.w13_weight_scale_inv.data,
        layer.w2_weight_scale_inv.data,
        None,
        None,
    )
    qcfg = make_fp8_moe_quant_config(
        backend_enum,
        w1_scale=w13_sk,
        w2_scale=w2_sk,
        a1_scale=None,
        a2_scale=None,
        block_shape=[BLOCK_N, BLOCK_K],
        layer=layer,
    )
    kernel = make_fp8_moe_kernel(qcfg, moe_cfg, experts_cls, backend_enum)

    def invoke(x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
        out = kernel.apply(
            hidden_states=x,
            w1=w13_k,
            w2=w2_k,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=NUM_EXPERTS,
            expert_map=None,
            apply_router_weight_on_input=False,
        )
        return out.output if hasattr(out, "output") else out

    return backend_enum.value, invoke


def main() -> int:
    parser = argparse.ArgumentParser(description="F1: Qwen4-35B-A3B-FP8 block-128x128 MoE microbenchmark.")
    parser.add_argument("--ms", default="1,4,5,8,16,24,32,64,4096", help="Comma-separated M token counts")
    parser.add_argument("--iters", type=int, default=30, help="Timed iterations per cell")
    parser.add_argument("--warmup", type=int, default=8, help="Warmup iterations")
    parser.add_argument("--no-flush-l2", action="store_true", help="Disable 48 MiB L2 flush")
    parser.add_argument("--skip-custom", action="store_true", help="Skip custom sm_121 CUDA prototypes")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path (also writes .md)")
    args = parser.parse_args()

    ms = [int(v) for v in args.ms.split(",") if v.strip()]
    do_flush = not args.no_flush_l2

    print("[F1] Allocating Qwen4 exact FP8 MoE weights (256E x 2048 x 512)...", flush=True)
    w13_fp8, w13_s = make_block_fp8_weights(NUM_EXPERTS, 2 * INTER, HIDDEN, seed=101)
    w2_fp8, w2_s = make_block_fp8_weights(NUM_EXPERTS, HIDDEN, INTER, seed=202)
    w13_u8 = w13_fp8.view(torch.uint8)
    w2_u8 = w2_fp8.view(torch.uint8)

    backend_notes: dict[str, str] = {}
    vllm_runners: list[tuple[str, Any]] = []

    try:
        from vllm.v1.worker.workspace import init_workspace_manager

        init_workspace_manager(torch.device("cuda"))
    except Exception as exc:
        backend_notes["workspace_mgr"] = f"note: {type(exc).__name__}: {str(exc)[:100]}"

    # Direct vLLM fused_experts (Triton PR #71367 path)
    try:
        from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts

        triton_qcfg = FusedMoEQuantConfig.make(
            quant_dtype=torch.float8_e4m3fn,
            block_shape=[BLOCK_N, BLOCK_K],
            w1_scale=w13_s,
            w2_scale=w2_s,
        )

        def run_triton_direct(x, tw, ti):
            return fused_experts(x, w13_fp8, w2_fp8, tw, ti, quant_config=triton_qcfg)

        vllm_runners.append(("vllm_triton_fp8", run_triton_direct))
    except Exception as exc:
        backend_notes["vllm_triton_fp8"] = f"UNAVAILABLE: {type(exc).__name__}: {str(exc)[:140]}"

    # Probe oracle backends: auto (shows what stock vLLM picks!), deep_gemm, marlin, humming, cutlass
    for b_req in ("auto", "deep_gemm", "marlin", "humming", "cutlass"):
        try:
            resolved_name, fn = build_vllm_oracle_backend(b_req, w13_fp8, w13_s, w2_fp8, w2_s)
            label = f"oracle_{b_req}({resolved_name})" if b_req == "auto" else f"vllm_{b_req}_fp8"
            backend_notes[f"oracle_{b_req}_resolved"] = resolved_name
            if b_req != "auto":
                vllm_runners.append((label, fn))
        except Exception as exc:
            first_line = (str(exc).splitlines() or [""])[0][:140]
            backend_notes[f"vllm_{b_req}_fp8"] = f"UNAVAILABLE: {type(exc).__name__}: {first_line}"

    custom_ext = None
    if not args.skip_custom:
        try:
            print("[F1] Compiling custom sm_121 zero-padding + expert-grouped FP8 MoE prototypes...", flush=True)
            custom_ext = _load_custom_moe_ext()
        except Exception as exc:
            backend_notes["custom_sm121"] = f"UNAVAILABLE: {type(exc).__name__}: {exc}"

    results: list[dict[str, Any]] = []
    for m in ms:
        g = torch.Generator(device="cuda").manual_seed(303 + m)
        x = torch.randn((m, HIDDEN), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5
        topk_ids, topk_weights = make_routing(m, seed=404)
        uniq_e = int(torch.unique(topk_ids).numel())

        w_bytes = uniq_e * (2 * INTER * HIDDEN + HIDDEN * INTER)
        s_bytes = uniq_e * (w13_s[0].numel() + w2_s[0].numel()) * 4
        act_bytes = m * HIDDEN * 4 + m * TOP_K * INTER * 4
        total_bytes = float(w_bytes + s_bytes + act_bytes)
        flops = float(6 * m * TOP_K * HIDDEN * INTER)
        iters = args.iters if m <= 64 else 12

        ref = reference_moe(x, w13_fp8, w13_s, w2_fp8, w2_s, topk_ids, topk_weights) if m <= 64 else None

        for bname, fn in vllm_runners:
            if backend_notes.get(bname, "").startswith("FAILED"):
                continue
            try:
                x_b = x.clone()
                tw_b = topk_weights.clone()
                ti_b = topk_ids.clone()
                out = fn(x_b, tw_b, ti_b)
                t = bench_cuda(
                    lambda xb=x_b, twb=tw_b, tib=ti_b, f=fn: f(xb, twb, tib),
                    warmup=args.warmup, iters=iters, do_flush_l2=do_flush,
                )
                sol = compute_sol_metrics(t["median_us"], total_bytes, flops, peak_tflops=EMPIRICAL_FP8_TFLOPS)
                acc = accuracy_metrics(ref, out) if ref is not None else {}
                results.append({
                    "M": m, "uniq_experts": uniq_e, "backend": bname,
                    "bytes_mb": round(total_bytes / 1e6, 2),
                    "40L_ms": round(t["median_us"] * NUM_LAYERS / 1000.0, 2),
                    **t, **sol, **acc,
                })
            except Exception as exc:
                first_line = (str(exc).splitlines() or [""])[0][:140]
                backend_notes[bname] = f"FAILED at M={m}: {type(exc).__name__}: {first_line}"

        if custom_ext is not None and m <= 64:
            act_buf = torch.empty((m, TOP_K, INTER), device="cuda", dtype=torch.bfloat16)
            out_buf = torch.empty((m, HIDDEN), device="cuda", dtype=torch.bfloat16)

            if m <= 16:
                def run_sm():
                    custom_ext.qwen4_fp8_moe_smallm(
                        x, w13_u8, w13_s, w2_u8, w2_s, topk_ids, topk_weights, act_buf, out_buf
                    )
                    return out_buf

                out_c = run_sm().clone()
                t = bench_cuda(run_sm, warmup=args.warmup, iters=iters, do_flush_l2=do_flush)
                sol = compute_sol_metrics(t["median_us"], total_bytes, flops, peak_tflops=EMPIRICAL_FP8_TFLOPS)
                acc = accuracy_metrics(ref, out_c) if ref is not None else {}
                results.append({
                    "M": m, "uniq_experts": uniq_e, "backend": "custom_sm121_smallm",
                    "bytes_mb": round(total_bytes / 1e6, 2),
                    "40L_ms": round(t["median_us"] * NUM_LAYERS / 1000.0, 2),
                    **t, **sol, **acc,
                })

            out_f32 = torch.empty((m, HIDDEN), device="cuda", dtype=torch.float32)
            tw_flat = topk_weights.reshape(-1).contiguous()

            def run_grp():
                ae, offs, sp = build_expert_groups(topk_ids)
                custom_ext.qwen4_fp8_moe_grouped(
                    x, w13_u8, w13_s, w2_u8, w2_s, ae, offs, sp, tw_flat, act_buf, out_f32, out_buf, TOP_K
                )
                return out_buf

            out_g = run_grp().clone()
            t = bench_cuda(run_grp, warmup=args.warmup, iters=iters, do_flush_l2=do_flush)
            sol = compute_sol_metrics(t["median_us"], total_bytes, flops, peak_tflops=EMPIRICAL_FP8_TFLOPS)
            acc = accuracy_metrics(ref, out_g) if ref is not None else {}
            results.append({
                "M": m, "uniq_experts": uniq_e, "backend": "custom_sm121_grouped",
                "bytes_mb": round(total_bytes / 1e6, 2),
                "40L_ms": round(t["median_us"] * NUM_LAYERS / 1000.0, 2),
                **t, **sol, **acc,
            })

    lines = [
        "# F1 Microbenchmark: Qwen4-35B-A3B-FP8 Block-128x128 MoE (256E, top-8, H=2048, I=512)",
        f"- Hardware SOL anchor: `{EMPIRICAL_BW_GBS} GB/s` DRAM BW, `{EMPIRICAL_FP8_TFLOPS} TFLOPS` FP8 TC",
        f"- Stock vLLM oracle `auto` resolved backend on sm_121: `{backend_notes.get('oracle_auto_resolved', 'unknown')}`",
        f"- L2 flush between iters: `{do_flush}`",
        "",
        "| M | Uniq E | Bytes (MB) | Backend | Median (us) | 40L (ms) | Eff GB/s | % BW SOL | TFLOPS | % FP8 SOL | rel_rms |",
        "|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        rr = f"{r['rel_rms']:.5f}" if "rel_rms" in r else "-"
        lines.append(
            f"| {r['M']} | {r['uniq_experts']} | {r['bytes_mb']:.2f} | `{r['backend']}` | "
            f"{r['median_us']:.1f} | {r['40L_ms']:.2f} | {r['eff_gbs']:.1f} | {r['pct_bw_sol']:.1f}% | "
            f"{r['eff_tflops']:.2f} | {r['pct_gemm_sol']:.1f}% | {rr} |"
        )
    if backend_notes:
        lines.append("")
        lines.append("## Backend Probe Notes")
        for k, v in sorted(backend_notes.items()):
            lines.append(f"- `{k}`: {v}")

    payload = {
        "benchmark": "F1_moe_fp8",
        "shape": {"E": NUM_EXPERTS, "top_k": TOP_K, "H": HIDDEN, "I": INTER, "block": [BLOCK_N, BLOCK_K]},
        "env": collect_env_info(),
        "results": results,
        "backend_notes": backend_notes,
    }
    save_results(args.out, payload, "\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
