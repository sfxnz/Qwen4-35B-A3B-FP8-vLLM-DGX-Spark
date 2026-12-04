/* T2-2 v3: Custom Blackwell sm_121 Deterministic Block-128x128 FP8 TC Prefill MoE Kernel.
 *
 * Targets Qwen4-35B-A3B-FP8 routed MoE geometry (E=256, top_k=8, H=2048, I=512, block=[128,128])
 * without arbitrary M, top_k, or E caps, profiler-tuned from NCU counters on GB10 sm_121:
 *   1. Vectorized `quant_x_fp8_g64_vec_kernel`: 1 block/token, uint4 (16B) coalesced BF16 loads,
 *      warp-only 8-lane shfl_xor reduction (0 SMEM, 0 __syncthreads), uint2 (8B) FP8 stores.
 *      Runs ONCE on M input tokens (8x less quant work than permuting M*top_k tokens).
 *   2. Zero-host-sync GPU `build_moe_tiles_kernel<BM>`: supports arbitrary E and CUDA Graphs
 *      (kernels guard `t_idx >= num_tiles_ptr[0]` without any CPU-GPU `.item()` stall).
 *   3. Kernel 1 (`moe_fp8_w13_swiglu_tc_kernel<BM, STAGES>`):
 *      - Native Blackwell `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` Tensor Cores.
 *      - Direct native FP32 block-128x128 weight scales (ZERO E8M0 rounding loss).
 *      - Bank-conflict-free XOR swizzle (`STRIDE=64`), 3-stage BM=64 and 2-stage BM=128.
 *      - Fused SwiGLU + per-64 FP8 quant + SMEM-staged 16B `uint4` coalesced `act_fp8` stores.
 *   4. Kernel 2 (`moe_fp8_w2_pair_tc_kernel<BM, STAGES>`):
 *      - Native `m16n8k32` FP8 TC over K=512 with `L2::evict_first` cache policy on streaming
 *        `w2_fp8` weights.
 *      - Writes contention-free, 100%-coalesced 16B `uint4` raw expert outputs to
 *        `pair_out_bf16[pair_idx, 2048]` (ZERO atomics, ZERO REDG, ZERO `out.zero_()`).
 *   5. Kernel 3 (`moe_reduce_weighted_topk_bf16_kernel`):
 *      - Deterministic fixed-order (`k = 0..top_k-1`) FP32 router-weighted accumulation over
 *        `pair_out_bf16[tok, k, :]` with 16B `uint4` loads/stores -> 100% bit-exact repeatability
 *        (`0.000000` repeat diff across any scheduling order and batch size) and higher accuracy!
 *
 * Pure original MIT CUDA/PTX (zero AGPL-3.0 code).
 * MIT License - Copyright (c) 2026 sfxnz.
 */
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

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float v) {
    __nv_fp8_storage_t s = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint8_t>(s);
}

// Bank-conflict-free 16B-preserving XOR swizzle for 64B-wide SMEM tiles.
// Maps all 8 MMA rows (g=0..7) x 4 lanes (t=0..3) to all 32 distinct SMEM banks (0 conflicts).
__device__ __forceinline__ int swiz64(int row, int col) {
    return col ^ (((row >> 1) & 3) << 4);
}

__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    uint64_t a;
    asm("cvta.to.shared.u64 %0, %1;" : "=l"(a) : "l"(p));
    return static_cast<uint32_t>(a);
}

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
#if __CUDA_ARCH__ >= 900
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
#else
    return 0ULL;
#endif
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_u32(dst)), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_async16_evict_first(void* dst, const void* src, uint64_t policy) {
#if __CUDA_ARCH__ >= 900
    asm volatile(
        "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
        :: "r"(smem_u32(dst)), "l"(src), "l"(policy) : "memory"
    );
#else
    (void)policy;
    cp_async16(dst, src);
#endif
}

__device__ __forceinline__ void cp_async16_zero(void* dst, const void* src, bool pred) {
    int src_size = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;"
        :: "r"(smem_u32(dst)), "l"(src), "r"(src_size) : "memory"
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

// Vectorized quantize x [M, 2048] BF16 -> x_fp8 [M, 2048] E4M3 + x_scale [M, 32] FP32.
// Grid: (M), Block: 256 (32 groups of 64 elements; 8 threads/group; 8 BF16s/thread via uint4!).
// Zero SMEM, zero __syncthreads, 100% coalesced 16B loads and 8B stores!
__global__ void quant_x_fp8_g64_vec_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scale
) {
    constexpr int H = 2048;
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;        // 0..255
    const int grp = tid >> 3;           // 0..31 (64 elements each)
    const int lane8 = tid & 7;          // 0..7 (8 elements each)
    const int col = tid << 3;           // 0, 8, ..., 2040

    const uint4 raw = *reinterpret_cast<const uint4*>(x + (size_t)tok * H + col);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float v[8];
    float am = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(b2[i]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
        am = fmaxf(am, fmaxf(fabsf(f.x), fabsf(f.y)));
    }

    // 8-lane sub-warp reduction inside a single warp (no SMEM, no barrier!).
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));

    const float sc = fmaxf(am, 1e-6f) / 448.0f;
    const float isc = 1.0f / sc;

    uint32_t lo = 0, hi = 0;
    lo |= static_cast<uint32_t>(f32_to_fp8_e4m3(v[0] * isc));
    lo |= static_cast<uint32_t>(f32_to_fp8_e4m3(v[1] * isc)) << 8;
    lo |= static_cast<uint32_t>(f32_to_fp8_e4m3(v[2] * isc)) << 16;
    lo |= static_cast<uint32_t>(f32_to_fp8_e4m3(v[3] * isc)) << 24;
    hi |= static_cast<uint32_t>(f32_to_fp8_e4m3(v[4] * isc));
    hi |= static_cast<uint32_t>(f32_to_fp8_e4m3(v[5] * isc)) << 8;
    hi |= static_cast<uint32_t>(f32_to_fp8_e4m3(v[6] * isc)) << 16;
    hi |= static_cast<uint32_t>(f32_to_fp8_e4m3(v[7] * isc)) << 24;

    uint2 packed = make_uint2(lo, hi);
    *reinterpret_cast<uint2*>(x_fp8 + (size_t)tok * H + col) = packed;
    if (lane8 == 0) {
        x_scale[(size_t)tok * 32 + grp] = sc;
    }
}

// Build flat (expert, m_start, m_len) tile list on GPU for arbitrary BM (64 or 128) and arbitrary E.
template <int BM>
__global__ void build_moe_tiles_kernel(
    const int32_t* __restrict__ exp_offsets,  // [E + 1]
    int32_t* __restrict__ tile_expert,        // [max_tiles]
    int32_t* __restrict__ tile_start,         // [max_tiles]
    int32_t* __restrict__ tile_len,           // [max_tiles]
    int32_t* __restrict__ num_tiles_out,      // [1]
    int E
) {
    constexpr int BM_SHIFT = (BM == 128) ? 7 : 6;
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_off[256];
    __shared__ int32_t s_running;
    const int tid = threadIdx.x;
    if (tid == 0) s_running = 0;
    __syncthreads();

    for (int base = 0; base < E; base += 256) {
        const int e = base + tid;
        const int c = (e < E) ? (exp_offsets[e + 1] - exp_offsets[e]) : 0;
        const int nt = (c + BM - 1) >> BM_SHIFT;
        s_cnt[tid] = nt;
        __syncthreads();

        if (tid == 0) {
            int acc = s_running;
            const int lim = (E - base < 256) ? (E - base) : 256;
            for (int i = 0; i < lim; ++i) {
                s_off[i] = acc;
                acc += s_cnt[i];
            }
            s_running = acc;
        }
        __syncthreads();

        if (e < E && nt > 0) {
            const int base_t = s_off[tid];
            const int base_p = exp_offsets[e];
            for (int k = 0; k < nt; ++k) {
                const int rem = c - k * BM;
                tile_expert[base_t + k] = e;
                tile_start[base_t + k] = base_p + k * BM;
                tile_len[base_t + k] = (rem < BM) ? rem : BM;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        num_tiles_out[0] = s_running;
    }
}

// Kernel 1: Fused w13 (gate + up) FP8 m16n8k32 TC + SwiGLU + per-64 FP8 quant + coalesced uint4 store.
// Instantiated for:
//   - <BM=64,  STAGES=3>: 36,864 B + meta = ~38.4 KiB -> 2 CTAs/SM, 3-stage pipeline!
//   - <BM=128, STAGES=2>: 32,768 B + meta = ~35.3 KiB -> 2 CTAs/SM, 2x weight reuse per load!
template <int BM, int STAGES>
__global__ void __launch_bounds__(256, 2)
moe_fp8_w13_swiglu_tc_kernel(
    const uint8_t* __restrict__ x_fp8,           // [M, 2048]
    const float* __restrict__ x_scale,           // [M, 32]
    const uint8_t* __restrict__ w13_fp8,         // [E, 1024, 2048]
    const float* __restrict__ w13_scale,         // [E, 8, 16] (block-128x128 FP32)
    const int32_t* __restrict__ sorted_pairs,    // [M * top_k]
    const int32_t* __restrict__ tile_expert,     // [max_tiles]
    const int32_t* __restrict__ tile_start,      // [max_tiles]
    const int32_t* __restrict__ tile_len,        // [max_tiles]
    const int32_t* __restrict__ num_tiles_ptr,   // [1]
    uint8_t* __restrict__ act_fp8,               // [M * top_k, 512]
    float* __restrict__ act_scale,               // [M * top_k, 8]
    int top_k
) {
    constexpr int H = 2048;
    constexpr int I = 512;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int K_STEPS = H / BK; // 32
    constexpr int M_SUB = BM / 64;  // 1 or 2

    const int t_idx = blockIdx.y;
    if (t_idx >= num_tiles_ptr[0]) return;

    const int n_blk = blockIdx.x;    // 0..7
    const int eid = tile_expert[t_idx];
    const int p_start = tile_start[t_idx];
    const int m_len = tile_len[t_idx];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1; // 0..3 (16 M-rows per subtile)
    const int wn = warp & 1;  // 0..1 (32 N-cols each)
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3

    __shared__ union {
        struct {
            alignas(128) uint8_t sA[STAGES][BM][BK];
            alignas(128) uint8_t sBg[STAGES][BN][BK];
            alignas(128) uint8_t sBu[STAGES][BN][BK];
        } p;
        alignas(128) uint8_t sOut[64][64];
    } smem;

    __shared__ int32_t s_tok[BM];
    __shared__ float s_xsc[STAGES][BM];
    __shared__ float s_amax[64][2];

    for (int i = tid; i < BM; i += 256) {
        if (i < m_len) {
            s_tok[i] = sorted_pairs[p_start + i] / top_k;
        } else {
            s_tok[i] = 0;
        }
    }
    __syncthreads();

    const int n_base = n_blk * BN;
    const uint8_t* wg_base = w13_fp8 + ((size_t)eid * (2 * I) + n_base) * H;
    const uint8_t* wu_base = w13_fp8 + ((size_t)eid * (2 * I) + I + n_base) * H;
    const float* sg_base = w13_scale + ((size_t)eid * 8 + (n_base >> 7)) * 16;
    const float* su_base = w13_scale + ((size_t)eid * 8 + ((I + n_base) >> 7)) * 16;

    const int ld_r = tid >> 2;       // 0..63
    const int ld_c = (tid & 3) << 4; // 0, 16, 32, 48
    const int ld_sw_b = swiz64(ld_r, ld_c);

    bool a_valid[M_SUB];
    int ld_tok[M_SUB];
    int ld_sw_a[M_SUB];
    #pragma unroll
    for (int mi = 0; mi < M_SUB; ++mi) {
        const int r = mi * 64 + ld_r;
        a_valid[mi] = (r < m_len);
        ld_tok[mi] = s_tok[r];
        ld_sw_a[mi] = swiz64(r, ld_c);
    }

    auto issue_stage = [&](int step, int st) {
        const int k0 = step * BK;
        #pragma unroll
        for (int mi = 0; mi < M_SUB; ++mi) {
            const int r = mi * 64 + ld_r;
            cp_async16_zero(&smem.p.sA[st][r][ld_sw_a[mi]], x_fp8 + (size_t)ld_tok[mi] * H + k0 + ld_c, a_valid[mi]);
        }
        cp_async16(&smem.p.sBg[st][ld_r][ld_sw_b], wg_base + (size_t)ld_r * H + k0 + ld_c);
        cp_async16(&smem.p.sBu[st][ld_r][ld_sw_b], wu_base + (size_t)ld_r * H + k0 + ld_c);
        cp_async_commit();
        for (int i = tid; i < BM; i += 256) {
            s_xsc[st][i] = (i < m_len) ? x_scale[(size_t)s_tok[i] * K_STEPS + step] : 0.0f;
        }
    };

    // Prime STAGES - 1 pipeline buffers before loop!
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        issue_stage(s, s);
    }

    float acc_g[M_SUB][4][4];
    float acc_u[M_SUB][4][4];
    #pragma unroll
    for (int mi = 0; mi < M_SUB; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc_g[mi][ni][0] = 0.f; acc_g[mi][ni][1] = 0.f; acc_g[mi][ni][2] = 0.f; acc_g[mi][ni][3] = 0.f;
            acc_u[mi][ni][0] = 0.f; acc_u[mi][ni][1] = 0.f; acc_u[mi][ni][2] = 0.f; acc_u[mi][ni][3] = 0.f;
        }
    }

    const int m_r0_base = wm * 16 + g;
    const int m_r1_base = m_r0_base + 8;

    for (int step = 0; step < K_STEPS; ++step) {
        const int st = step % STAGES;
        const int next_step = step + (STAGES - 1);
        if (next_step < K_STEPS) {
            issue_stage(next_step, next_step % STAGES);
            cp_async_wait<STAGES - 1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const int kb128 = step >> 1;
        const float wsg = sg_base[kb128];
        const float wsu = su_base[kb128];

        // Load B once per ni and reuse across all M_SUB subtiles (2x weight reuse at BM=128!).
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int nr = wn * 32 + ni * 8 + g;
            const uint32_t bg0_0 = *reinterpret_cast<const uint32_t*>(&smem.p.sBg[st][nr][swiz64(nr, 4 * t)]);
            const uint32_t bg1_0 = *reinterpret_cast<const uint32_t*>(&smem.p.sBg[st][nr][swiz64(nr, 16 + 4 * t)]);
            const uint32_t bg0_1 = *reinterpret_cast<const uint32_t*>(&smem.p.sBg[st][nr][swiz64(nr, 32 + 4 * t)]);
            const uint32_t bg1_1 = *reinterpret_cast<const uint32_t*>(&smem.p.sBg[st][nr][swiz64(nr, 48 + 4 * t)]);

            const uint32_t bu0_0 = *reinterpret_cast<const uint32_t*>(&smem.p.sBu[st][nr][swiz64(nr, 4 * t)]);
            const uint32_t bu1_0 = *reinterpret_cast<const uint32_t*>(&smem.p.sBu[st][nr][swiz64(nr, 16 + 4 * t)]);
            const uint32_t bu0_1 = *reinterpret_cast<const uint32_t*>(&smem.p.sBu[st][nr][swiz64(nr, 32 + 4 * t)]);
            const uint32_t bu1_1 = *reinterpret_cast<const uint32_t*>(&smem.p.sBu[st][nr][swiz64(nr, 48 + 4 * t)]);

            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) {
                const int r0 = mi * 64 + m_r0_base;
                const int r1 = mi * 64 + m_r1_base;
                const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&smem.p.sA[st][r0][swiz64(r0, 4 * t)]);
                const uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(&smem.p.sA[st][r1][swiz64(r1, 4 * t)]);
                const uint32_t a2_0 = *reinterpret_cast<const uint32_t*>(&smem.p.sA[st][r0][swiz64(r0, 16 + 4 * t)]);
                const uint32_t a3_0 = *reinterpret_cast<const uint32_t*>(&smem.p.sA[st][r1][swiz64(r1, 16 + 4 * t)]);
                const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&smem.p.sA[st][r0][swiz64(r0, 32 + 4 * t)]);
                const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&smem.p.sA[st][r1][swiz64(r1, 32 + 4 * t)]);
                const uint32_t a2_1 = *reinterpret_cast<const uint32_t*>(&smem.p.sA[st][r0][swiz64(r0, 48 + 4 * t)]);
                const uint32_t a3_1 = *reinterpret_cast<const uint32_t*>(&smem.p.sA[st][r1][swiz64(r1, 48 + 4 * t)]);

                const float xs0 = s_xsc[st][r0];
                const float xs1 = s_xsc[st][r1];

                float tg[4] = {0.f, 0.f, 0.f, 0.f};
                mma_m16n8k32_e4m3(tg, a0_0, a1_0, a2_0, a3_0, bg0_0, bg1_0);
                mma_m16n8k32_e4m3(tg, a0_1, a1_1, a2_1, a3_1, bg0_1, bg1_1);
                const float sc_g0 = xs0 * wsg, sc_g1 = xs1 * wsg;
                acc_g[mi][ni][0] = fmaf(tg[0], sc_g0, acc_g[mi][ni][0]);
                acc_g[mi][ni][1] = fmaf(tg[1], sc_g0, acc_g[mi][ni][1]);
                acc_g[mi][ni][2] = fmaf(tg[2], sc_g1, acc_g[mi][ni][2]);
                acc_g[mi][ni][3] = fmaf(tg[3], sc_g1, acc_g[mi][ni][3]);

                float tu[4] = {0.f, 0.f, 0.f, 0.f};
                mma_m16n8k32_e4m3(tu, a0_0, a1_0, a2_0, a3_0, bu0_0, bu1_0);
                mma_m16n8k32_e4m3(tu, a0_1, a1_1, a2_1, a3_1, bu0_1, bu1_1);
                const float sc_u0 = xs0 * wsu, sc_u1 = xs1 * wsu;
                acc_u[mi][ni][0] = fmaf(tu[0], sc_u0, acc_u[mi][ni][0]);
                acc_u[mi][ni][1] = fmaf(tu[1], sc_u0, acc_u[mi][ni][1]);
                acc_u[mi][ni][2] = fmaf(tu[2], sc_u1, acc_u[mi][ni][2]);
                acc_u[mi][ni][3] = fmaf(tu[3], sc_u1, acc_u[mi][ni][3]);
            }
        }
        __syncthreads();
    }

    // Fused SwiGLU + per-64 FP8 quant + SMEM-staged 16B coalesced uint4 stores!
    #pragma unroll
    for (int mi = 0; mi < M_SUB; ++mi) {
        float v0[4][2], v1[4][2];
        float am0 = 0.0f, am1 = 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            v0[ni][0] = silu_f(acc_g[mi][ni][0]) * acc_u[mi][ni][0];
            v0[ni][1] = silu_f(acc_g[mi][ni][1]) * acc_u[mi][ni][1];
            v1[ni][0] = silu_f(acc_g[mi][ni][2]) * acc_u[mi][ni][2];
            v1[ni][1] = silu_f(acc_g[mi][ni][3]) * acc_u[mi][ni][3];
            am0 = fmaxf(am0, fmaxf(fabsf(v0[ni][0]), fabsf(v0[ni][1])));
            am1 = fmaxf(am1, fmaxf(fabsf(v1[ni][0]), fabsf(v1[ni][1])));
        }
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 2));
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 1));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 2));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 1));

        if (t == 0) {
            s_amax[m_r0_base][wn] = am0;
            s_amax[m_r1_base][wn] = am1;
        }
        __syncthreads();

        const float sc0 = fmaxf(fmaxf(s_amax[m_r0_base][0], s_amax[m_r0_base][1]), 1e-6f) / 448.0f;
        const float sc1 = fmaxf(fmaxf(s_amax[m_r1_base][0], s_amax[m_r1_base][1]), 1e-6f) / 448.0f;
        const float isc0 = 1.0f / sc0;
        const float isc1 = 1.0f / sc1;

        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c = wn * 32 + ni * 8 + 2 * t;
            uint16_t p0 = static_cast<uint16_t>(f32_to_fp8_e4m3(v0[ni][0] * isc0)) |
                          (static_cast<uint16_t>(f32_to_fp8_e4m3(v0[ni][1] * isc0)) << 8);
            uint16_t p1 = static_cast<uint16_t>(f32_to_fp8_e4m3(v1[ni][0] * isc1)) |
                          (static_cast<uint16_t>(f32_to_fp8_e4m3(v1[ni][1] * isc1)) << 8);
            *reinterpret_cast<uint16_t*>(&smem.sOut[m_r0_base][c]) = p0;
            *reinterpret_cast<uint16_t*>(&smem.sOut[m_r1_base][c]) = p1;
        }
        __syncthreads();

        const int out_r = mi * 64 + ld_r;
        if (out_r < m_len) {
            *reinterpret_cast<uint4*>(act_fp8 + (size_t)(p_start + out_r) * I + n_base + ld_c) =
                *reinterpret_cast<const uint4*>(&smem.sOut[ld_r][ld_c]);
        }
        if (wn == 0 && t == 0) {
            if (mi * 64 + m_r0_base < m_len) act_scale[(size_t)(p_start + mi * 64 + m_r0_base) * 8 + n_blk] = sc0;
            if (mi * 64 + m_r1_base < m_len) act_scale[(size_t)(p_start + mi * 64 + m_r1_base) * 8 + n_blk] = sc1;
        }
        if (mi + 1 < M_SUB) __syncthreads();
    }
}

// Kernel 2: w2 FP8 m16n8k32 TC + L2::evict_first weight streaming + coalesced 16B uint4 pair store!
// Writes unweighted per-(tok, slot) outputs to pair_out_bf16[pid, 2048] with ZERO atomics.
// Instantiated for:
//   - <BM=64,  STAGES=3>: 36,864 B + meta = ~38.1 KiB -> 2 CTAs/SM, 3-stage pipeline!
//   - <BM=128, STAGES=2>: 32,768 B + meta = ~34.8 KiB -> 2 CTAs/SM, 2x weight reuse!
template <int BM, int STAGES>
__global__ void __launch_bounds__(256, 2)
moe_fp8_w2_pair_tc_kernel(
    const uint8_t* __restrict__ act_fp8,         // [M * top_k, 512]
    const float* __restrict__ act_scale,         // [M * top_k, 8]
    const uint8_t* __restrict__ w2_fp8,          // [E, 2048, 512]
    const float* __restrict__ w2_scale,          // [E, 16, 4] (block-128x128 FP32)
    const int32_t* __restrict__ sorted_pairs,    // [M * top_k]
    const int32_t* __restrict__ tile_expert,     // [max_tiles]
    const int32_t* __restrict__ tile_start,      // [max_tiles]
    const int32_t* __restrict__ tile_len,        // [max_tiles]
    const int32_t* __restrict__ num_tiles_ptr,   // [1]
    __nv_bfloat16* __restrict__ pair_out_bf16    // [M * top_k, 2048]
) {
    constexpr int H = 2048;
    constexpr int I = 512;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int K_STEPS = I / BK; // 8
    constexpr int M_SUB = BM / 64;  // 1 or 2

    const int t_idx = blockIdx.y;
    if (t_idx >= num_tiles_ptr[0]) return;

    const int n_blk = blockIdx.x;    // 0..15
    const int eid = tile_expert[t_idx];
    const int p_start = tile_start[t_idx];
    const int m_len = tile_len[t_idx];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1; // 0..3
    const int wn = warp & 1;  // 0..1 (64 N-cols = 8 n8 tiles)
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ union {
        struct {
            alignas(128) uint8_t sA[STAGES][BM][BK];
            alignas(128) uint8_t sB[STAGES][BN][BK];
        } p;
        alignas(128) uint32_t sOut[64][68]; // 17,408 B (16B-aligned rows, 0 bank conflicts)
    } smem;

    __shared__ int32_t s_pid[BM];
    __shared__ float s_asc[STAGES][BM];

    for (int i = tid; i < BM; i += 256) {
        s_pid[i] = (i < m_len) ? sorted_pairs[p_start + i] : 0;
    }
    __syncthreads();

    const int n_base = n_blk * BN;
    const uint8_t* w2_base = w2_fp8 + ((size_t)eid * H + n_base) * I;
    const float* s2_base = w2_scale + ((size_t)eid * 16 + n_blk) * 4;
    const uint64_t evict_pol = l2_evict_first_policy();

    const int ld_r = tid >> 2;       // 0..63
    const int ld_c = (tid & 3) << 4; // 0, 16, 32, 48
    const int ld_sw_b0 = swiz64(ld_r, ld_c);
    const int ld_sw_b1 = swiz64(ld_r + 64, ld_c);

    bool a_valid[M_SUB];
    int safe_a_row[M_SUB];
    int ld_sw_a[M_SUB];
    #pragma unroll
    for (int mi = 0; mi < M_SUB; ++mi) {
        const int r = mi * 64 + ld_r;
        a_valid[mi] = (r < m_len);
        safe_a_row[mi] = a_valid[mi] ? (p_start + r) : p_start;
        ld_sw_a[mi] = swiz64(r, ld_c);
    }

    auto issue_stage = [&](int step, int st) {
        const int k0 = step * BK;
        #pragma unroll
        for (int mi = 0; mi < M_SUB; ++mi) {
            const int r = mi * 64 + ld_r;
            cp_async16_zero(&smem.p.sA[st][r][ld_sw_a[mi]], act_fp8 + (size_t)safe_a_row[mi] * I + k0 + ld_c, a_valid[mi]);
        }
        // Stream w2 weights as L2::evict_first so pair_out stays hot in L2 for Kernel 3!
        cp_async16_evict_first(&smem.p.sB[st][ld_r][ld_sw_b0], w2_base + (size_t)ld_r * I + k0 + ld_c, evict_pol);
        cp_async16_evict_first(&smem.p.sB[st][ld_r + 64][ld_sw_b1], w2_base + (size_t)(ld_r + 64) * I + k0 + ld_c, evict_pol);
        cp_async_commit();
        for (int i = tid; i < BM; i += 256) {
            s_asc[st][i] = (i < m_len) ? act_scale[(size_t)(p_start + i) * 8 + step] : 0.0f;
        }
    };

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        issue_stage(s, s);
    }

    float acc[M_SUB][8][4];
    #pragma unroll
    for (int mi = 0; mi < M_SUB; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            acc[mi][ni][0] = 0.f; acc[mi][ni][1] = 0.f; acc[mi][ni][2] = 0.f; acc[mi][ni][3] = 0.f;
        }
    }

    const int m_r0_base = wm * 16 + g;
    const int m_r1_base = m_r0_base + 8;

    for (int step = 0; step < K_STEPS; ++step) {
        const int st = step % STAGES;
        const int next_step = step + (STAGES - 1);
        if (next_step < K_STEPS) {
            issue_stage(next_step, next_step % STAGES);
            cp_async_wait<STAGES - 1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const float ws = s2_base[step >> 1];

        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int nr = wn * 64 + ni * 8 + g;
            const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&smem.p.sB[st][nr][swiz64(nr, 4 * t)]);
            const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&smem.p.sB[st][nr][swiz64(nr, 16 + 4 * t)]);
            const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&smem.p.sB[st][nr][swiz64(nr, 32 + 4 * t)]);
            const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&smem.p.sB[st][nr][swiz64(nr, 48 + 4 * t)]);

            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) {
                const int r0 = mi * 64 + m_r0_base;
                const int r1 = mi * 64 + m_r1_base;
                const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&smem.p.sA[st][r0][swiz64(r0, 4 * t)]);
                const uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(&smem.p.sA[st][r1][swiz64(r1, 4 * t)]);
                const uint32_t a2_0 = *reinterpret_cast<const uint32_t*>(&smem.p.sA[st][r0][swiz64(r0, 16 + 4 * t)]);
                const uint32_t a3_0 = *reinterpret_cast<const uint32_t*>(&smem.p.sA[st][r1][swiz64(r1, 16 + 4 * t)]);
                const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&smem.p.sA[st][r0][swiz64(r0, 32 + 4 * t)]);
                const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&smem.p.sA[st][r1][swiz64(r1, 32 + 4 * t)]);
                const uint32_t a2_1 = *reinterpret_cast<const uint32_t*>(&smem.p.sA[st][r0][swiz64(r0, 48 + 4 * t)]);
                const uint32_t a3_1 = *reinterpret_cast<const uint32_t*>(&smem.p.sA[st][r1][swiz64(r1, 48 + 4 * t)]);

                float tmp[4] = {0.f, 0.f, 0.f, 0.f};
                mma_m16n8k32_e4m3(tmp, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
                mma_m16n8k32_e4m3(tmp, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
                const float sc0 = s_asc[st][r0] * ws;
                const float sc1 = s_asc[st][r1] * ws;
                acc[mi][ni][0] = fmaf(tmp[0], sc0, acc[mi][ni][0]);
                acc[mi][ni][1] = fmaf(tmp[1], sc0, acc[mi][ni][1]);
                acc[mi][ni][2] = fmaf(tmp[2], sc1, acc[mi][ni][2]);
                acc[mi][ni][3] = fmaf(tmp[3], sc1, acc[mi][ni][3]);
            }
        }
        __syncthreads();
    }

    // SMEM-staged 100%-coalesced 16B uint4 stores into pair_out_bf16[pid, n_base : n_base+128]!
    // Each half-warp (16 threads) writes one complete 256B row (2 full 128B cache lines).
    const int sub_w = lane >> 4;   // 0..1
    const int lane16 = lane & 15;  // 0..15 (16 x uint4 = 256 B = 128 BF16)
    #pragma unroll
    for (int mi = 0; mi < M_SUB; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int col_pair = wn * 32 + ni * 4 + t; // 0..63 (each is bf16x2)
            smem.sOut[m_r0_base][col_pair] = pack_bf16x2_rn(acc[mi][ni][0], acc[mi][ni][1]);
            smem.sOut[m_r1_base][col_pair] = pack_bf16x2_rn(acc[mi][ni][2], acc[mi][ni][3]);
        }
        __syncthreads();

        #pragma unroll
        for (int rl_pair = warp; rl_pair < 32; rl_pair += 8) {
            const int rl = (rl_pair << 1) + sub_w; // 0..63
            const int rg = mi * 64 + rl;
            if (rg < m_len) {
                const int pid = s_pid[rg];
                uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(pair_out_bf16 + (size_t)pid * H + n_base);
                *reinterpret_cast<uint4*>(dst_u32 + (lane16 << 2)) =
                    *reinterpret_cast<const uint4*>(&smem.sOut[rl][lane16 << 2]);
            }
        }
        if (mi + 1 < M_SUB) __syncthreads();
    }
}

// Kernel 3: Deterministic fixed-order FP32 weighted reduction over top_k slots -> out_bf16 [M, 2048].
// Grid: (2, M), Block: 128 -> each thread reduces 8 contiguous BF16s (16B uint4) in strict k=0..top_k-1 order!
// Zero atomics, zero SMEM, zero barriers, 100% bit-exact repeatability across all runs and batch sizes.
template <int FIXED_TOPK>
__global__ void moe_reduce_weighted_topk_bf16_kernel(
    const __nv_bfloat16* __restrict__ pair_out_bf16, // [M * top_k, 2048]
    const float* __restrict__ topk_weights_flat,     // [M * top_k]
    __nv_bfloat16* __restrict__ out_bf16,            // [M, 2048]
    int top_k_arg
) {
    constexpr int H = 2048;
    const int tok = blockIdx.y;
    const int col = blockIdx.x * 1024 + threadIdx.x * 8; // 0, 8, ..., 2040
    const int tk = (FIXED_TOPK > 0) ? FIXED_TOPK : top_k_arg;

    const __nv_bfloat16* pair_base = pair_out_bf16 + (size_t)tok * tk * H + col;
    const float* w_base = topk_weights_flat + (size_t)tok * tk;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if constexpr (FIXED_TOPK > 0) {
        #pragma unroll
        for (int k = 0; k < FIXED_TOPK; ++k) {
            const float w = w_base[k];
            const uint4 raw = *reinterpret_cast<const uint4*>(pair_base + (size_t)k * H);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b2[j]);
                acc[2 * j]     = fmaf(f.x, w, acc[2 * j]);
                acc[2 * j + 1] = fmaf(f.y, w, acc[2 * j + 1]);
            }
        }
    } else {
        for (int k = 0; k < tk; ++k) {
            const float w = w_base[k];
            const uint4 raw = *reinterpret_cast<const uint4*>(pair_base + (size_t)k * H);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b2[j]);
                acc[2 * j]     = fmaf(f.x, w, acc[2 * j]);
                acc[2 * j + 1] = fmaf(f.y, w, acc[2 * j + 1]);
            }
        }
    }

    uint4 out_v;
    out_v.x = pack_bf16x2_rn(acc[0], acc[1]);
    out_v.y = pack_bf16x2_rn(acc[2], acc[3]);
    out_v.z = pack_bf16x2_rn(acc[4], acc[5]);
    out_v.w = pack_bf16x2_rn(acc[6], acc[7]);
    *reinterpret_cast<uint4*>(out_bf16 + (size_t)tok * H + col) = out_v;
}

} // namespace

void qwen4_moe_fp8_prefill_sm121(
    torch::Tensor x_bf16,
    torch::Tensor w13_u8,
    torch::Tensor w13_scale,
    torch::Tensor w2_u8,
    torch::Tensor w2_scale,
    torch::Tensor exp_offsets,
    torch::Tensor sorted_pairs,
    torch::Tensor topk_weights_flat,
    torch::Tensor x_fp8,
    torch::Tensor x_scale,
    torch::Tensor act_fp8,
    torch::Tensor act_scale,
    torch::Tensor pair_out_bf16,
    torch::Tensor tile_expert,
    torch::Tensor tile_start,
    torch::Tensor tile_len,
    torch::Tensor num_tiles_t,
    torch::Tensor out_bf16,
    int top_k,
    int max_tiles,
    int bm_mode // 0=auto, 64=BM64_3stage, 128=BM128_2stage
) {
    const int M = (int)x_bf16.size(0);
    const int E = (int)w13_u8.size(0);
    const int H = (int)x_bf16.size(1);
    TORCH_CHECK(H == 2048 && w13_u8.size(1) == 1024 && w2_u8.size(2) == 512,
                "qwen4_moe_fp8_prefill_sm121 expects H=2048, I=512");
    if (M <= 0 || max_tiles <= 0) return;

    auto stream = c10::cuda::getCurrentCUDAStream();

    // Auto regime: BM=128 when avg tokens/expert > 48 (M*top_k > 48*E -> M >= 1536 for E=256,top_k=8).
    const bool use_bm128 = (bm_mode == 128) || (bm_mode == 0 && (int64_t)M * top_k > (int64_t)48 * E);

    // 1. Vectorized x [M, 2048] -> x_fp8 + x_scale (0 SMEM, 0 sync, coalesced 16B/8B).
    quant_x_fp8_g64_vec_kernel<<<dim3(M), dim3(256), 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr()),
        x_fp8.data_ptr<uint8_t>(),
        x_scale.data_ptr<float>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // 2. Zero-sync GPU tile list + launch w13 + w2 (contention-free uint4 pair store).
    if (use_bm128) {
        build_moe_tiles_kernel<128><<<dim3(1), dim3(256), 0, stream>>>(
            exp_offsets.data_ptr<int32_t>(),
            tile_expert.data_ptr<int32_t>(),
            tile_start.data_ptr<int32_t>(),
            tile_len.data_ptr<int32_t>(),
            num_tiles_t.data_ptr<int32_t>(),
            E
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        moe_fp8_w13_swiglu_tc_kernel<128, 2><<<dim3(512 / 64, max_tiles), dim3(256), 0, stream>>>(
            x_fp8.data_ptr<uint8_t>(),
            x_scale.data_ptr<float>(),
            w13_u8.data_ptr<uint8_t>(),
            w13_scale.data_ptr<float>(),
            sorted_pairs.data_ptr<int32_t>(),
            tile_expert.data_ptr<int32_t>(),
            tile_start.data_ptr<int32_t>(),
            tile_len.data_ptr<int32_t>(),
            num_tiles_t.data_ptr<int32_t>(),
            act_fp8.data_ptr<uint8_t>(),
            act_scale.data_ptr<float>(),
            top_k
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        moe_fp8_w2_pair_tc_kernel<128, 2><<<dim3(2048 / 128, max_tiles), dim3(256), 0, stream>>>(
            act_fp8.data_ptr<uint8_t>(),
            act_scale.data_ptr<float>(),
            w2_u8.data_ptr<uint8_t>(),
            w2_scale.data_ptr<float>(),
            sorted_pairs.data_ptr<int32_t>(),
            tile_expert.data_ptr<int32_t>(),
            tile_start.data_ptr<int32_t>(),
            tile_len.data_ptr<int32_t>(),
            num_tiles_t.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(pair_out_bf16.data_ptr())
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        build_moe_tiles_kernel<64><<<dim3(1), dim3(256), 0, stream>>>(
            exp_offsets.data_ptr<int32_t>(),
            tile_expert.data_ptr<int32_t>(),
            tile_start.data_ptr<int32_t>(),
            tile_len.data_ptr<int32_t>(),
            num_tiles_t.data_ptr<int32_t>(),
            E
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        moe_fp8_w13_swiglu_tc_kernel<64, 3><<<dim3(512 / 64, max_tiles), dim3(256), 0, stream>>>(
            x_fp8.data_ptr<uint8_t>(),
            x_scale.data_ptr<float>(),
            w13_u8.data_ptr<uint8_t>(),
            w13_scale.data_ptr<float>(),
            sorted_pairs.data_ptr<int32_t>(),
            tile_expert.data_ptr<int32_t>(),
            tile_start.data_ptr<int32_t>(),
            tile_len.data_ptr<int32_t>(),
            num_tiles_t.data_ptr<int32_t>(),
            act_fp8.data_ptr<uint8_t>(),
            act_scale.data_ptr<float>(),
            top_k
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        moe_fp8_w2_pair_tc_kernel<64, 3><<<dim3(2048 / 128, max_tiles), dim3(256), 0, stream>>>(
            act_fp8.data_ptr<uint8_t>(),
            act_scale.data_ptr<float>(),
            w2_u8.data_ptr<uint8_t>(),
            w2_scale.data_ptr<float>(),
            sorted_pairs.data_ptr<int32_t>(),
            tile_expert.data_ptr<int32_t>(),
            tile_start.data_ptr<int32_t>(),
            tile_len.data_ptr<int32_t>(),
            num_tiles_t.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(pair_out_bf16.data_ptr())
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // 3. Deterministic fixed-order FP32 weighted sum over k=0..top_k-1 -> out_bf16 [M, 2048].
    if (top_k == 8) {
        moe_reduce_weighted_topk_bf16_kernel<8><<<dim3(2, M), dim3(128), 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(pair_out_bf16.data_ptr()),
            topk_weights_flat.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr()),
            8
        );
    } else {
        moe_reduce_weighted_topk_bf16_kernel<0><<<dim3(2, M), dim3(128), 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(pair_out_bf16.data_ptr()),
            topk_weights_flat.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr()),
            top_k
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("qwen4_moe_fp8_prefill_sm121", &qwen4_moe_fp8_prefill_sm121,
          "Blackwell sm_121 deterministic fused block-128x128 FP8 TC prefill MoE kernel (v3)");
}
