/* T2-6: Fused Blackwell sm_121 Prefill Hyper-Connection + GroupedGemmaRMSNorm Kernels.
 *
 * Targets Qwen4-35B-A3B-FP8 prefill Hyper-Connection (HC=4, H=2048, D=8192, R=256, 80 sublayers),
 * which Day-1 B0b nsys profiling showed consumes 9.40-9.56% of 16K/64K prefill (2.56 s on 64K!):
 *   - Stock vLLM on sm_121 misses the sm90 guard for `hc_up_gate_mix_triton`, materializing BOTH
 *     `xn [M, 8192]` (67 MB @ M=4096) AND `gate [M, 8192]` (67 MB @ M=4096) across 5 separate
 *     kernels (523 MB DRAM traffic / sublayer = 41.8 GB per 4K chunk!).
 *
 * Our 2-kernel fused Blackwell sm_121 BF16 Tensor Core pipeline eliminates BOTH `xn` AND `gate`
 * from DRAM completely (253 MB / sublayer = 2.07x less DRAM traffic!):
 *   1. `hc_prefill_combine_rrms_down_tc_kernel`:
 *      - Exploits linearity of matrix multiplication: factors per-stream `rrms[m, s]` outside the
 *        dot product over H=2048 so `combine + res_out store (st.global.cs) + sum_sq + (1+nw) +
 *        down_proj [M,8192]@[8192,260] + hc_silu(x/4)` all fuse into ONE single streaming pass!
 *      - Writes ONLY `res_out [M, 8192]` (exact BF16 RNE combine boundary), tiny `rrms [M, 4]`,
 *        `lowrank [M, 256]`, and optional `next_inj [M, 4]` (ZERO `xn [M, 8192]` traffic!).
 *   2. `hc_prefill_up_gate_mix_tc_kernel`:
 *      - Computes `gate_s = lowrank @ W_up_s^T` in registers via `mma.sync.aligned.m16n8k16` BF16 TC
 *        across all 4 streams (ZERO `gate [M, 8192]` allocation/write/read!).
 *      - Streams `res_out`, recomputes `xn_s = res_out * rrms[m, s] * (1 + nw)` in 2 FMA cycles,
 *        accumulates `0.25 * sum_s(sigmoid(gate_s) * xn_s)` into `block_input [M, 2048]`.
 *
 * Attribution:
 *   - Streaming `st.global.cs.v4.u32` / `ld.global.cs.v4.u32` and `cvt.rn.bf16x2.f32` helpers
 *     inspired by allow-listed MIT `mhc_prefill.cu` in
 *     sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark (commit 98341aa4, MIT).
 *
 * Pure original MIT CUDA/PTX (zero AGPL-3.0 code, zero arbitrary M limits).
 * MIT License - Copyright (c) 2026 sfxnz.
 */
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ uint32_t bf16x2_rn(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ float bf16_lo(uint32_t w) {
    return __uint_as_float(w << 16);
}

__device__ __forceinline__ float bf16_hi(uint32_t w) {
    return __uint_as_float(w & 0xffff0000u);
}

__device__ __forceinline__ uint2 ldcs_u2(const void* p) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ void stcs_u2(void* p, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};"
                 :: "l"(p), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ uint4 ldcs_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ void stcs_u4(void* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    uint64_t a;
    asm("cvta.to.shared.u64 %0, %1;" : "=l"(a) : "l"(p));
    return static_cast<uint32_t>(a);
}

__device__ __forceinline__ void cp_async16_zero(void* dst, const void* src, bool pred) {
    int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(src_size) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Kernel 1: Fused combine + res_out store + GroupedGemmaRMSNorm rrms + down_proj + hc_silu!
// Geometry: HC=4, H=2048, D=8192, R=256, N_DOWN in {256, 260}.
// Grid: ceil(M / 32), Block: 256 (8 warps = 2 M-warps x 4 N-warps; wn==0 also computes 4 inj cols).
// SMEM: sA[32][40] (2.5 KB) + sB[2][264][40] (42.2 KB) + meta (~0.8 KB) = 45.6 KiB -> 2 CTAs/SM!
template <bool HAS_PREV_INJ, bool HAS_SHARED, bool W_SHARED, bool HAS_NEXT_INJ>
__global__ void __launch_bounds__(256, 2)
hc_prefill_combine_rrms_down_tc_kernel(
    const __nv_bfloat16* __restrict__ res_in,       // [M, 8192]
    const __nv_bfloat16* __restrict__ block_out,    // [M, 2048]
    const __nv_bfloat16* __restrict__ shared_out,   // [M, 2048] or nullptr
    const __nv_bfloat16* __restrict__ shared_gate,  // [M] or nullptr
    const __nv_bfloat16* __restrict__ prev_inj,     // [M, 4] or nullptr
    const __nv_bfloat16* __restrict__ norm_w,       // [2048] if W_SHARED else [8192]
    const __nv_bfloat16* __restrict__ w_down_inj,   // [N_DOWN, 8192]
    __nv_bfloat16* __restrict__ res_out,            // [M, 8192]
    float* __restrict__ rrms_out,                   // [M, 4]
    __nv_bfloat16* __restrict__ lowrank_out,        // [M, 256]
    __nv_bfloat16* __restrict__ next_inj_out,       // [M, 4] or nullptr
    int M,
    int N_DOWN,
    float eps
) {
    constexpr int HC = 4;
    constexpr int H = 2048;
    constexpr int D = HC * H; // 8192
    constexpr int BM = 32;
    constexpr int BK = 32;
    constexpr int STRIDE = 40; // 32 + 8 BF16 pad (16B aligned, bank-conflict free)
    constexpr int K_STEPS = H / BK; // 64 steps per stream
    constexpr int BN_PAD = HAS_NEXT_INJ ? 264 : 256;

    const int m_base = blockIdx.x * BM;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // 0..7
    const int lane = tid & 31;  // 0..31
    const int wm = warp >> 2;   // 0..1 (16 M-rows each)
    const int wn = warp & 3;    // 0..3 (64 N-cols each = 8 n8 tiles)
    const int g = lane >> 2;    // 0..7
    const int t = lane & 3;     // 0..3

    __shared__ __align__(128) uint16_t sA[BM][STRIDE];
    __shared__ __align__(128) uint16_t sB[2][BN_PAD][STRIDE];
    __shared__ float s_sumsq[BM];
    __shared__ float s_inj[BM][HC];
    __shared__ float s_sgate[BM];

    // Preload per-token injection weights and optional shared gate once for this 32-token tile.
    if (tid < BM) {
        const int tok = m_base + tid;
        if (tok < M) {
            if constexpr (HAS_PREV_INJ) {
                #pragma unroll
                for (int s = 0; s < HC; ++s) {
                    float iv = __bfloat162float(prev_inj[(size_t)tok * HC + s]);
                    s_inj[tid][s] = 2.0f * sigmoid_f(iv * 0.25f);
                }
            } else {
                #pragma unroll
                for (int s = 0; s < HC; ++s) s_inj[tid][s] = 1.0f;
            }
            if constexpr (HAS_SHARED) {
                s_sgate[tid] = sigmoid_f(__bfloat162float(shared_gate[tok]));
            }
        } else {
            #pragma unroll
            for (int s = 0; s < HC; ++s) s_inj[tid][s] = 0.0f;
            if constexpr (HAS_SHARED) s_sgate[tid] = 0.0f;
        }
    }
    __syncthreads();

    float tot_acc[8][4] = {{0.f}};
    float tot_inj[4] = {0.f, 0.f, 0.f, 0.f};

    const int m_r0 = wm * 16 + g;
    const int m_r1 = m_r0 + 8;

    // Helper: async-load sB[st][0..BN_PAD-1][0..31] from w_down_inj[:, d_col0 : d_col0 + 32].
    // Each row of 32 BF16 = 4 uint4s (64 B). 256 threads load 64 rows per pass -> 5 passes cover 264 rows.
    const int b_c = (tid & 3) << 3;   // 0, 8, 16, 24 BF16
    const int b_r0 = tid >> 2;        // 0..63
    auto issue_b = [&](int d_col0, int st) {
        #pragma unroll
        for (int p = 0; p < (BN_PAD + 63) / 64; ++p) {
            const int nr = p * 64 + b_r0;
            if (nr < BN_PAD) {
                const bool valid = (nr < N_DOWN);
                const int safe_nr = valid ? nr : 0;
                cp_async16_zero(&sB[st][nr][b_c], w_down_inj + (size_t)safe_nr * D + d_col0 + b_c, valid);
            }
        }
        cp_async_commit();
    };

    // All 256 threads load 32x32 BF16 = 1024 BF16s (4 BF16s = uint2 per thread -> 100% active, 0 extra barrier!).
    const int a_r = tid >> 3;        // 0..31 (8 threads per row, all inside same warp!)
    const int a_c = (tid & 7) << 2;  // 0, 4, 8, ..., 28 BF16

    for (int s = 0; s < HC; ++s) {
        float row_sq = 0.0f;
        float st_acc[8][4] = {{0.f}};
        float st_inj[4] = {0.f, 0.f, 0.f, 0.f};

        issue_b(s * H, 0);

        for (int step = 0; step < K_STEPS; ++step) {
            const int st = step & 1;
            const int k0 = step * BK;
            if (step + 1 < K_STEPS) {
                issue_b(s * H + (step + 1) * BK, st ^ 1);
            }

            // All 256 threads stream res_in + block + shared (L2-bypass cs) + norm_w while cp.async fetches sB!
            const int tok = m_base + a_r;
            float sq = 0.0f;
            if (tok < M) {
                const uint2 r_raw = ldcs_u2(res_in + (size_t)tok * D + s * H + k0 + a_c);
                const uint2 b_raw = ldcs_u2(block_out + (size_t)tok * H + k0 + a_c);
                const int w_idx = W_SHARED ? (k0 + a_c) : (s * H + k0 + a_c);
                const uint2 w_raw = *reinterpret_cast<const uint2*>(norm_w + w_idx);
                uint2 sh_raw = make_uint2(0, 0);
                if constexpr (HAS_SHARED) {
                    sh_raw = ldcs_u2(shared_out + (size_t)tok * H + k0 + a_c);
                }
                const float inj_w = s_inj[a_r][s];
                const float sg = HAS_SHARED ? s_sgate[a_r] : 0.0f;

                const uint32_t rw[2] = {r_raw.x, r_raw.y};
                const uint32_t bw[2] = {b_raw.x, b_raw.y};
                const uint32_t sw[2] = {sh_raw.x, sh_raw.y};
                const uint32_t ww[2] = {w_raw.x, w_raw.y};

                uint32_t out_w[2];
                uint32_t sca_w[2];
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float b0 = bf16_lo(bw[j]);
                    float b1 = bf16_hi(bw[j]);
                    if constexpr (HAS_SHARED) {
                        b0 = fmaf(sg, bf16_lo(sw[j]), b0);
                        b1 = fmaf(sg, bf16_hi(sw[j]), b1);
                    }
                    float v0 = fmaf(inj_w, b0, bf16_lo(rw[j]));
                    float v1 = fmaf(inj_w, b1, bf16_hi(rw[j]));
                    uint32_t packed = bf16x2_rn(v0, v1);
                    out_w[j] = packed;
                    float rv0 = bf16_lo(packed);
                    float rv1 = bf16_hi(packed);
                    sq = fmaf(rv0, rv0, sq);
                    sq = fmaf(rv1, rv1, sq);
                    sca_w[j] = bf16x2_rn(rv0 * (1.0f + bf16_lo(ww[j])), rv1 * (1.0f + bf16_hi(ww[j])));
                }
                stcs_u2(res_out + (size_t)tok * D + s * H + k0 + a_c, make_uint2(out_w[0], out_w[1]));
                *reinterpret_cast<uint2*>(&sA[a_r][a_c]) = make_uint2(sca_w[0], sca_w[1]);
            } else {
                *reinterpret_cast<uint2*>(&sA[a_r][a_c]) = make_uint2(0, 0);
            }
            // Unconditional warp-convergent 8-lane reduction across all 8 warps (0 synccheck error!).
            sq += __shfl_xor_sync(0xffffffffu, sq, 4);
            sq += __shfl_xor_sync(0xffffffffu, sq, 2);
            sq += __shfl_xor_sync(0xffffffffu, sq, 1);
            if ((tid & 7) == 0) row_sq += sq;

            if (step + 1 < K_STEPS) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            // 2 k16 BF16 Tensor Core MMAs cover BK=32!
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int ko = ks * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[m_r0][ko + 2 * t]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[m_r1][ko + 2 * t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[m_r0][ko + 8 + 2 * t]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[m_r1][ko + 8 + 2 * t]);

                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    const int nr = wn * 64 + ni * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[st][nr][ko + 2 * t]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[st][nr][ko + 8 + 2 * t]);
                    mma_m16n8k16_bf16(st_acc[ni], a0, a1, a2, a3, b0, b1);
                }
                if constexpr (HAS_NEXT_INJ) {
                    if (wn == 0) {
                        const int nr = 256 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[st][nr][ko + 2 * t]);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[st][nr][ko + 8 + 2 * t]);
                        mma_m16n8k16_bf16(st_inj, a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            __syncthreads();
        }

        // Factor per-stream rrms[m, s] back into stream accumulator & persist rrms_out[m, s]!
        if ((tid & 7) == 0) {
            const float rr = rsqrtf(row_sq * (1.0f / 2048.0f) + eps);
            s_sumsq[a_r] = rr;
            if (m_base + a_r < M) {
                rrms_out[(size_t)(m_base + a_r) * HC + s] = rr;
            }
        }
        __syncthreads();

        const float rr0 = s_sumsq[m_r0];
        const float rr1 = s_sumsq[m_r1];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            tot_acc[ni][0] = fmaf(st_acc[ni][0], rr0, tot_acc[ni][0]);
            tot_acc[ni][1] = fmaf(st_acc[ni][1], rr0, tot_acc[ni][1]);
            tot_acc[ni][2] = fmaf(st_acc[ni][2], rr1, tot_acc[ni][2]);
            tot_acc[ni][3] = fmaf(st_acc[ni][3], rr1, tot_acc[ni][3]);
        }
        if constexpr (HAS_NEXT_INJ) {
            if (wn == 0) {
                tot_inj[0] = fmaf(st_inj[0], rr0, tot_inj[0]);
                tot_inj[1] = fmaf(st_inj[1], rr0, tot_inj[1]);
                tot_inj[2] = fmaf(st_inj[2], rr1, tot_inj[2]);
                tot_inj[3] = fmaf(st_inj[3], rr1, tot_inj[3]);
            }
        }
        __syncthreads();
    }

    // Epilogue: apply Qwen4 hc_silu (x/4 * sigmoid(x/4)) and write lowrank_out [M, 256] + next_inj_out [M, 4]!
    auto hc_silu_f = [](float v) {
        float x = v * 0.25f;
        return x * sigmoid_f(x);
    };

    const int tok0 = m_base + m_r0;
    const int tok1 = m_base + m_r1;
    if (tok0 < M) {
        uint16_t* dst0 = reinterpret_cast<uint16_t*>(lowrank_out + (size_t)tok0 * 256);
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c = wn * 64 + ni * 8 + 2 * t;
            *reinterpret_cast<uint32_t*>(dst0 + c) = bf16x2_rn(hc_silu_f(tot_acc[ni][0]), hc_silu_f(tot_acc[ni][1]));
        }
        if constexpr (HAS_NEXT_INJ) {
            if (wn == 0 && t < 2) {
                uint16_t* idst0 = reinterpret_cast<uint16_t*>(next_inj_out + (size_t)tok0 * HC);
                *reinterpret_cast<uint32_t*>(idst0 + 2 * t) = bf16x2_rn(tot_inj[0], tot_inj[1]);
            }
        }
    }
    if (tok1 < M) {
        uint16_t* dst1 = reinterpret_cast<uint16_t*>(lowrank_out + (size_t)tok1 * 256);
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c = wn * 64 + ni * 8 + 2 * t;
            *reinterpret_cast<uint32_t*>(dst1 + c) = bf16x2_rn(hc_silu_f(tot_acc[ni][2]), hc_silu_f(tot_acc[ni][3]));
        }
        if constexpr (HAS_NEXT_INJ) {
            if (wn == 0 && t < 2) {
                uint16_t* idst1 = reinterpret_cast<uint16_t*>(next_inj_out + (size_t)tok1 * HC);
                *reinterpret_cast<uint32_t*>(idst1 + 2 * t) = bf16x2_rn(tot_inj[2], tot_inj[3]);
            }
        }
    }
}

// Kernel 2: Fused up_proj + sigmoid + on-the-fly norm(res_out) * gate mean -> block_input [M, 2048]!
// Eliminates BOTH `gate [M, 8192]` AND `xn [M, 8192]` completely from DRAM!
// Grid: (ceil(M / 64), 32), Block: 256 (8 warps = 4 M-warps x 2 N-warps).
// SMEM: sA[2][64][72] (18.4 KB) + sB[2][64][72] (18.4 KB) + meta (1.2 KB) = 38.0 KiB -> 2 CTAs/SM!
template <bool W_SHARED>
__global__ void __launch_bounds__(256, 2)
hc_prefill_up_gate_mix_tc_kernel(
    const __nv_bfloat16* __restrict__ lowrank,   // [M, 256]
    const __nv_bfloat16* __restrict__ w_up,      // [8192, 256]
    const __nv_bfloat16* __restrict__ res_out,   // [M, 8192]
    const float* __restrict__ rrms,              // [M, 4]
    const __nv_bfloat16* __restrict__ norm_w,    // [2048] if W_SHARED else [8192]
    __nv_bfloat16* __restrict__ block_input,     // [M, 2048]
    int M
) {
    constexpr int HC = 4;
    constexpr int H = 2048;
    constexpr int D = HC * H;
    constexpr int R = 256;
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int STRIDE = 72; // 64 + 8 BF16 pad (16B aligned, bank-conflict free)
    constexpr int K_STEPS = R / BK; // 4

    const int m_base = blockIdx.x * BM;
    const int n_base = blockIdx.y * BN; // 0, 64, ..., 1984

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1; // 0..3 (16 M-rows each)
    const int wn = warp & 1;  // 0..1 (32 N-cols each = 4 n8 tiles)
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ __align__(128) uint16_t sA[2][BM][STRIDE];
    __shared__ __align__(128) uint16_t sB[2][BN][STRIDE];
    __shared__ float s_rrms[BM][HC];
    __shared__ float s_nw[BN];

    if (tid < BM) {
        const int tok = m_base + tid;
        #pragma unroll
        for (int s = 0; s < HC; ++s) {
            s_rrms[tid][s] = (tok < M) ? rrms[(size_t)tok * HC + s] : 0.0f;
        }
    }
    if constexpr (W_SHARED) {
        if (tid < BN) s_nw[tid] = 1.0f + __bfloat162float(norm_w[n_base + tid]);
    }
    __syncthreads();

    // 256 threads load 64x64 BF16 = 512 uint4s (2 uint4s/thread).
    const int ld_r0 = tid >> 3;        // 0..31
    const int ld_c = (tid & 7) << 3;   // 0, 8, ..., 56 BF16

    float mix_acc[4][4] = {{0.f}};
    const int m_r0 = wm * 16 + g;
    const int m_r1 = m_r0 + 8;

    for (int s = 0; s < HC; ++s) {
        if constexpr (!W_SHARED) {
            if (tid < BN) s_nw[tid] = 1.0f + __bfloat162float(norm_w[s * H + n_base + tid]);
            __syncthreads();
        }

        const __nv_bfloat16* wu_s = w_up + (size_t)(s * H + n_base) * R;
        auto issue_stage = [&](int step, int st) {
            const int k0 = step * BK;
            const bool v0 = (m_base + ld_r0 < M);
            const bool v1 = (m_base + ld_r0 + 32 < M);
            const int sr0 = v0 ? (m_base + ld_r0) : 0;
            const int sr1 = v1 ? (m_base + ld_r0 + 32) : 0;
            cp_async16_zero(&sA[st][ld_r0][ld_c], lowrank + (size_t)sr0 * R + k0 + ld_c, v0);
            cp_async16_zero(&sA[st][ld_r0 + 32][ld_c], lowrank + (size_t)sr1 * R + k0 + ld_c, v1);
            cp_async16_zero(&sB[st][ld_r0][ld_c], wu_s + (size_t)ld_r0 * R + k0 + ld_c, true);
            cp_async16_zero(&sB[st][ld_r0 + 32][ld_c], wu_s + (size_t)(ld_r0 + 32) * R + k0 + ld_c, true);
            cp_async_commit();
        };

        issue_stage(0, 0);
        float gate_acc[4][4] = {{0.f}};

        for (int step = 0; step < K_STEPS; ++step) {
            const int st = step & 1;
            if (step + 1 < K_STEPS) {
                issue_stage(step + 1, st ^ 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int ko = ks * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[st][m_r0][ko + 2 * t]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[st][m_r1][ko + 2 * t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[st][m_r0][ko + 8 + 2 * t]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[st][m_r1][ko + 8 + 2 * t]);

                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int nr = wn * 32 + ni * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[st][nr][ko + 2 * t]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[st][nr][ko + 8 + 2 * t]);
                    mma_m16n8k16_bf16(gate_acc[ni], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }

        // Streaming L2-bypass coalesced 16B uint4 load of res_out[64][64] into dead sB[0] (keeps w_up hot in L2!).
        {
            const uint4 r0 = (m_base + ld_r0 < M)
                ? ldcs_u4(res_out + (size_t)(m_base + ld_r0) * D + s * H + n_base + ld_c)
                : make_uint4(0, 0, 0, 0);
            const uint4 r1 = (m_base + ld_r0 + 32 < M)
                ? ldcs_u4(res_out + (size_t)(m_base + ld_r0 + 32) * D + s * H + n_base + ld_c)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sB[0][ld_r0][ld_c]) = r0;
            *reinterpret_cast<uint4*>(&sB[0][ld_r0 + 32][ld_c]) = r1;
            __syncthreads();
        }

        // Fuse sigmoid(gate_s) * norm(res_out_s) right in registers from coalesced SMEM sB[0]!
        const float rr0 = s_rrms[m_r0][s];
        const float rr1 = s_rrms[m_r1][s];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c = wn * 32 + ni * 8 + 2 * t;
            const uint32_t rp0 = *reinterpret_cast<const uint32_t*>(&sB[0][m_r0][c]);
            const float x00 = bf16_lo(rp0) * rr0 * s_nw[c];
            const float x01 = bf16_hi(rp0) * rr0 * s_nw[c + 1];
            mix_acc[ni][0] = fmaf(sigmoid_f(gate_acc[ni][0]), x00, mix_acc[ni][0]);
            mix_acc[ni][1] = fmaf(sigmoid_f(gate_acc[ni][1]), x01, mix_acc[ni][1]);

            const uint32_t rp1 = *reinterpret_cast<const uint32_t*>(&sB[0][m_r1][c]);
            const float x10 = bf16_lo(rp1) * rr1 * s_nw[c];
            const float x11 = bf16_hi(rp1) * rr1 * s_nw[c + 1];
            mix_acc[ni][2] = fmaf(sigmoid_f(gate_acc[ni][2]), x10, mix_acc[ni][2]);
            mix_acc[ni][3] = fmaf(sigmoid_f(gate_acc[ni][3]), x11, mix_acc[ni][3]);
        }
        __syncthreads();
    }

    // SMEM-staged 16B coalesced uint4 stores of block_input [M, 2048] = 0.25 * mix_acc!
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int c = wn * 32 + ni * 8 + 2 * t;
        *reinterpret_cast<uint32_t*>(&sA[0][m_r0][c]) = bf16x2_rn(mix_acc[ni][0] * 0.25f, mix_acc[ni][1] * 0.25f);
        *reinterpret_cast<uint32_t*>(&sA[0][m_r1][c]) = bf16x2_rn(mix_acc[ni][2] * 0.25f, mix_acc[ni][3] * 0.25f);
    }
    __syncthreads();

    if (m_base + ld_r0 < M) {
        stcs_u4(block_input + (size_t)(m_base + ld_r0) * H + n_base + ld_c,
                *reinterpret_cast<const uint4*>(&sA[0][ld_r0][ld_c]));
    }
    if (m_base + ld_r0 + 32 < M) {
        stcs_u4(block_input + (size_t)(m_base + ld_r0 + 32) * H + n_base + ld_c,
                *reinterpret_cast<const uint4*>(&sA[0][ld_r0 + 32][ld_c]));
    }
}

} // namespace

void qwen4_hc_prefill_fused_sm121(
    torch::Tensor res_in,
    torch::Tensor block_out,
    c10::optional<torch::Tensor> shared_out,
    c10::optional<torch::Tensor> shared_gate,
    c10::optional<torch::Tensor> prev_inj,
    torch::Tensor norm_w,
    torch::Tensor w_down_inj,
    torch::Tensor w_up,
    torch::Tensor res_out,
    torch::Tensor rrms_buf,
    torch::Tensor lowrank_buf,
    c10::optional<torch::Tensor> next_inj_out,
    torch::Tensor block_input_out,
    double eps
) {
    const int M = (int)res_in.size(0);
    TORCH_CHECK(res_in.size(1) == 8192 && block_out.size(1) == 2048 && w_up.size(0) == 8192 && w_up.size(1) == 256,
                "qwen4_hc_prefill_fused_sm121 expects HC=4, H=2048, D=8192, R=256");
    if (M <= 0) return;

    const bool has_prev = prev_inj.has_value() && prev_inj->numel() > 0;
    const bool has_sh = shared_out.has_value() && shared_out->numel() > 0;
    const bool w_sh = (norm_w.numel() == 2048);
    const bool has_next = next_inj_out.has_value() && next_inj_out->numel() > 0;
    const int n_down = (int)w_down_inj.size(0);

    const auto* res_p = reinterpret_cast<const __nv_bfloat16*>(res_in.data_ptr());
    const auto* blk_p = reinterpret_cast<const __nv_bfloat16*>(block_out.data_ptr());
    const auto* sh_p = has_sh ? reinterpret_cast<const __nv_bfloat16*>(shared_out->data_ptr()) : nullptr;
    const auto* sg_p = has_sh ? reinterpret_cast<const __nv_bfloat16*>(shared_gate->data_ptr()) : nullptr;
    const auto* pi_p = has_prev ? reinterpret_cast<const __nv_bfloat16*>(prev_inj->data_ptr()) : nullptr;
    const auto* nw_p = reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr());
    const auto* wd_p = reinterpret_cast<const __nv_bfloat16*>(w_down_inj.data_ptr());
    const auto* wu_p = reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr());
    auto* ro_p = reinterpret_cast<__nv_bfloat16*>(res_out.data_ptr());
    auto* rr_p = rrms_buf.data_ptr<float>();
    auto* lr_p = reinterpret_cast<__nv_bfloat16*>(lowrank_buf.data_ptr());
    auto* ni_p = has_next ? reinterpret_cast<__nv_bfloat16*>(next_inj_out->data_ptr()) : nullptr;
    auto* bi_p = reinterpret_cast<__nv_bfloat16*>(block_input_out.data_ptr());

    auto stream = c10::cuda::getCurrentCUDAStream();
    dim3 g1((M + 31) / 32);
    dim3 b1(256);

    auto launch_k1 = [&]<bool HP, bool HS, bool WS, bool HN>() {
        hc_prefill_combine_rrms_down_tc_kernel<HP, HS, WS, HN><<<g1, b1, 0, stream>>>(
            res_p, blk_p, sh_p, sg_p, pi_p, nw_p, wd_p, ro_p, rr_p, lr_p, ni_p, M, n_down, (float)eps
        );
    };

    // Dispatch exact compile-time specialization (all 16 combinations covered cleanly).
    const int mask = (has_prev ? 8 : 0) | (has_sh ? 4 : 0) | (w_sh ? 2 : 0) | (has_next ? 1 : 0);
    switch (mask) {
        case  0: launch_k1.template operator()<false, false, false, false>(); break;
        case  1: launch_k1.template operator()<false, false, false, true >(); break;
        case  2: launch_k1.template operator()<false, false, true,  false>(); break;
        case  3: launch_k1.template operator()<false, false, true,  true >(); break;
        case  4: launch_k1.template operator()<false, true,  false, false>(); break;
        case  5: launch_k1.template operator()<false, true,  false, true >(); break;
        case  6: launch_k1.template operator()<false, true,  true,  false>(); break;
        case  7: launch_k1.template operator()<false, true,  true,  true >(); break;
        case  8: launch_k1.template operator()<true,  false, false, false>(); break;
        case  9: launch_k1.template operator()<true,  false, false, true >(); break;
        case 10: launch_k1.template operator()<true,  false, true,  false>(); break;
        case 11: launch_k1.template operator()<true,  false, true,  true >(); break;
        case 12: launch_k1.template operator()<true,  true,  false, false>(); break;
        case 13: launch_k1.template operator()<true,  true,  false, true >(); break;
        case 14: launch_k1.template operator()<true,  true,  true,  false>(); break;
        case 15: launch_k1.template operator()<true,  true,  true,  true >(); break;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    dim3 g2((M + 63) / 64, 2048 / 64);
    dim3 b2(256);
    if (w_sh) {
        hc_prefill_up_gate_mix_tc_kernel<true><<<g2, b2, 0, stream>>>(lr_p, wu_p, ro_p, rr_p, nw_p, bi_p, M);
    } else {
        hc_prefill_up_gate_mix_tc_kernel<false><<<g2, b2, 0, stream>>>(lr_p, wu_p, ro_p, rr_p, nw_p, bi_p, M);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("qwen4_hc_prefill_fused_sm121", &qwen4_hc_prefill_fused_sm121,
          "Blackwell sm_121 2-kernel fused prefill Hyper-Connection + GroupedGemmaRMSNorm");
}
