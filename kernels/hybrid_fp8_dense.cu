/* T2-1: Blackwell sm_121 Hybrid W8A16 MXFP8 (block-32 UE8M0) & Per-Channel FP8 Small-M GEMV.
 *
 * Designed as the decode half (M <= 16) of the regime-split online FP8 dense linear module:
 *   - Decode (M <= 16): reads the EXACT SAME MXFP8 (E4M3 + block-32 UE8M0) weight tensor used by
 *     FlashInfer `mm_mxfp8(backend="cudnn")` in prefill (M >= 128), requiring ZERO duplicate weight
 *     storage and ZERO activation quantization error (BF16 activations in registers/SMEM).
 *   - Also provides per-channel FP8 W8A16 GEMV for lm_head (248320x2048) or non-32-aligned shapes.
 *   - Uses shared-memory tiled X loads (512 BF16/step = 1 KB/row) + low-register streaming dequant
 *     (2 FP8 weights at a time -> 0 register spills across M=1..16) + split-K for small N (<=1024)
 *     so all 48 GB10 SMs saturate LPDDR5X bandwidth.
 *   - Every kernel checks C10_CUDA_KERNEL_LAUNCH_CHECK() and uses getCurrentCUDAStream().
 *
 * MIT License - Copyright (c) 2026 sfxnz.
 */
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace {

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    uint32_t bits = ((uint32_t)e) << 23;
    return __uint_as_float(bits);
}

// SMEM-tiled MXFP8 (block-32 UE8M0) W8A16 GEMV for M <= MAX_M.
// 1 CTA = 4 warps = 4 output rows. 32 lanes * 16 elems = 512 elems/K-step.
// Every 2 consecutive lanes (lane & ~1) share one 32-element UE8M0 block scale (kb >> 5).
// Supports split-K (gridDim.y = split_k; split_k == 1 writes directly to BF16 out with zero atomics!).
template <int MAX_M, bool SPLIT_K>
__global__ void mxfp8_w8a16_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,          // [M, K]
    const uint8_t* __restrict__ w_u8,             // [N, K] FP8 E4M3
    const uint8_t* __restrict__ w_sf_lin,         // [N, K / 32] UE8M0 linear row-major
    __nv_bfloat16* __restrict__ out_bf16,         // [M, N] (used when !SPLIT_K)
    float* __restrict__ out_f32,                  // [M, N] (atomicAdd target when SPLIT_K)
    int M, int N, int K, int k_per_split
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int sp = blockIdx.y;

    const int k_start = sp * k_per_split;
    int k_end = k_start + k_per_split;
    if (k_end > K) k_end = K;
    if (k_start >= k_end) return;

    // Shared memory tile for X: [MAX_M, 512] BF16 (1 KB per row; MAX_M=16 -> 16 KiB).
    __shared__ __align__(16) __nv_bfloat16 sx[MAX_M * 512];

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const bool row_valid = (row < N);
    const uint8_t* wrow = row_valid ? (w_u8 + (size_t)row * K) : nullptr;
    const uint8_t* srow = row_valid ? (w_sf_lin + (size_t)row * (K >> 5)) : nullptr;

    for (int kbase = k_start; kbase < k_end; kbase += 512) {
        const int rem = k_end - kbase;
        const int tile_k = (rem < 512) ? rem : 512;
        const int vec_cnt = tile_k >> 3; // 8 BF16 per uint4

        // Cooperative coalesced load of X[0..M-1, kbase..kbase+tile_k-1] into SMEM.
        for (int m = 0; m < M; ++m) {
            const uint4* xsrc = reinterpret_cast<const uint4*>(x + (size_t)m * K + kbase);
            uint4* xdst = reinterpret_cast<uint4*>(sx + m * 512);
            for (int i = threadIdx.x; i < vec_cnt; i += blockDim.x) {
                xdst[i] = xsrc[i];
            }
        }
        __syncthreads();

        const int l_off = lane * 16;
        if (row_valid && l_off < tile_k) {
            const int kb = kbase + l_off;
            const float sc = ue8m0_to_f32(srow[kb >> 5]);
            const uint4 wu = *reinterpret_cast<const uint4*>(wrow + kb);
            const uint32_t ww[4] = {wu.x, wu.y, wu.z, wu.w};

            // Process 4 uint32 words (= 16 FP8 weights) with low register pressure!
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 wf0 = __half22float2(
                    __nv_cvt_fp8x2_to_halfraw2((uint16_t)(ww[j] & 0xFFFFu), __NV_E4M3)
                );
                const float2 wf1 = __half22float2(
                    __nv_cvt_fp8x2_to_halfraw2((uint16_t)(ww[j] >> 16), __NV_E4M3)
                );
                const float w0 = wf0.x * sc, w1 = wf0.y * sc;
                const float w2 = wf1.x * sc, w3 = wf1.y * sc;
                const int s_col = l_off + j * 4;

                for (int m = 0; m < M; ++m) {
                    const uint2 xu = *reinterpret_cast<const uint2*>(sx + m * 512 + s_col);
                    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xu);
                    const float2 a0 = __bfloat1622float2(xp[0]);
                    const float2 a1 = __bfloat1622float2(xp[1]);
                    acc[m] = fmaf(w0, a0.x, acc[m]);
                    acc[m] = fmaf(w1, a0.y, acc[m]);
                    acc[m] = fmaf(w2, a1.x, acc[m]);
                    acc[m] = fmaf(w3, a1.y, acc[m]);
                }
            }
        }
        __syncthreads();
    }

    if (!row_valid) return;
    for (int m = 0; m < M; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) {
            if constexpr (SPLIT_K) {
                atomicAdd(&out_f32[(size_t)m * N + row], v);
            } else {
                out_bf16[(size_t)m * N + row] = __float2bfloat16(v);
            }
        }
    }
}

// Per-channel FP8 E4M3 W8A16 GEMV (for lm_head or per-channel FP8 linear layers).
template <int MAX_M, bool SPLIT_K>
__global__ void fp8_perch_w8a16_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,          // [M, K]
    const uint8_t* __restrict__ w_u8,             // [N, K] FP8 E4M3
    const float* __restrict__ row_scale,          // [N] FP32
    __nv_bfloat16* __restrict__ out_bf16,         // [M, N]
    float* __restrict__ out_f32,                  // [M, N]
    int M, int N, int K, int k_per_split
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int sp = blockIdx.y;

    const int k_start = sp * k_per_split;
    int k_end = k_start + k_per_split;
    if (k_end > K) k_end = K;
    if (k_start >= k_end) return;

    __shared__ __align__(16) __nv_bfloat16 sx[MAX_M * 512];

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const bool row_valid = (row < N);
    const uint8_t* wrow = row_valid ? (w_u8 + (size_t)row * K) : nullptr;
    const float sc = row_valid ? row_scale[row] : 0.0f;

    for (int kbase = k_start; kbase < k_end; kbase += 512) {
        const int rem = k_end - kbase;
        const int tile_k = (rem < 512) ? rem : 512;
        const int vec_cnt = tile_k >> 3;
        for (int m = 0; m < M; ++m) {
            const uint4* xsrc = reinterpret_cast<const uint4*>(x + (size_t)m * K + kbase);
            uint4* xdst = reinterpret_cast<uint4*>(sx + m * 512);
            for (int i = threadIdx.x; i < vec_cnt; i += blockDim.x) xdst[i] = xsrc[i];
        }
        __syncthreads();

        const int l_off = lane * 16;
        if (row_valid && l_off < tile_k) {
            const uint4 wu = *reinterpret_cast<const uint4*>(wrow + kbase + l_off);
            const uint32_t ww[4] = {wu.x, wu.y, wu.z, wu.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 wf0 = __half22float2(
                    __nv_cvt_fp8x2_to_halfraw2((uint16_t)(ww[j] & 0xFFFFu), __NV_E4M3)
                );
                const float2 wf1 = __half22float2(
                    __nv_cvt_fp8x2_to_halfraw2((uint16_t)(ww[j] >> 16), __NV_E4M3)
                );
                const int s_col = l_off + j * 4;
                for (int m = 0; m < M; ++m) {
                    const uint2 xu = *reinterpret_cast<const uint2*>(sx + m * 512 + s_col);
                    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xu);
                    const float2 a0 = __bfloat1622float2(xp[0]);
                    const float2 a1 = __bfloat1622float2(xp[1]);
                    acc[m] = fmaf(wf0.x, a0.x, acc[m]);
                    acc[m] = fmaf(wf0.y, a0.y, acc[m]);
                    acc[m] = fmaf(wf1.x, a1.x, acc[m]);
                    acc[m] = fmaf(wf1.y, a1.y, acc[m]);
                }
            }
        }
        __syncthreads();
    }

    if (!row_valid) return;
    for (int m = 0; m < M; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) {
            v *= sc;
            if constexpr (SPLIT_K) {
                atomicAdd(&out_f32[(size_t)m * N + row], v);
            } else {
                out_bf16[(size_t)m * N + row] = __float2bfloat16(v);
            }
        }
    }
}

static inline int choose_split_k(int N, int K) {
    // Saturate GB10's 48 SMs (need >= 192 CTAs for 4 waves) while keeping k_per_split >= 512.
    int n_ctas = (N + 3) / 4;
    int split_k = 1;
    if (n_ctas < 192 && K >= 1024) {
        split_k = (192 + n_ctas - 1) / n_ctas;
        int max_sk = K / 512;
        if (split_k > max_sk) split_k = max_sk;
        if (split_k > 8) split_k = 8;
        if (split_k < 1) split_k = 1;
    }
    return split_k;
}

} // namespace

void mxfp8_w8a16_sm121(
    torch::Tensor x,
    torch::Tensor w_u8,
    torch::Tensor w_sf_lin,
    torch::Tensor out_bf16,
    torch::Tensor tmp_f32
) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(w_u8.is_cuda() && w_u8.is_contiguous() && w_u8.scalar_type() == torch::kUInt8);
    TORCH_CHECK(w_sf_lin.is_cuda() && w_sf_lin.is_contiguous() && w_sf_lin.scalar_type() == torch::kUInt8);
    const int M = (int)x.size(0);
    const int K = (int)x.size(1);
    const int N = (int)w_u8.size(0);
    TORCH_CHECK(M >= 1 && M <= 16, "mxfp8_w8a16_sm121 handles M in 1..16");
    TORCH_CHECK(K % 32 == 0 && K % 16 == 0, "K must be multiple of 32");

    const int split_k = choose_split_k(N, K);
    const int k_per_split = ((K / split_k + 511) / 512) * 512;
    const int eff_sk = (K + k_per_split - 1) / k_per_split;
    auto stream = c10::cuda::getCurrentCUDAStream();
    dim3 grid((N + 3) / 4, eff_sk);
    dim3 block(128);

    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const auto* wp = w_u8.data_ptr<uint8_t>();
    const auto* sp = w_sf_lin.data_ptr<uint8_t>();
    auto* op = reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr());

    if (eff_sk == 1) {
        if (M == 1) {
            mxfp8_w8a16_gemv_kernel<1, false><<<grid, block, 0, stream>>>(xp, wp, sp, op, nullptr, M, N, K, k_per_split);
        } else if (M <= 4) {
            mxfp8_w8a16_gemv_kernel<4, false><<<grid, block, 0, stream>>>(xp, wp, sp, op, nullptr, M, N, K, k_per_split);
        } else if (M <= 8) {
            mxfp8_w8a16_gemv_kernel<8, false><<<grid, block, 0, stream>>>(xp, wp, sp, op, nullptr, M, N, K, k_per_split);
        } else {
            mxfp8_w8a16_gemv_kernel<16, false><<<grid, block, 0, stream>>>(xp, wp, sp, op, nullptr, M, N, K, k_per_split);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        tmp_f32.zero_();
        float* fp = tmp_f32.data_ptr<float>();
        if (M == 1) {
            mxfp8_w8a16_gemv_kernel<1, true><<<grid, block, 0, stream>>>(xp, wp, sp, nullptr, fp, M, N, K, k_per_split);
        } else if (M <= 4) {
            mxfp8_w8a16_gemv_kernel<4, true><<<grid, block, 0, stream>>>(xp, wp, sp, nullptr, fp, M, N, K, k_per_split);
        } else if (M <= 8) {
            mxfp8_w8a16_gemv_kernel<8, true><<<grid, block, 0, stream>>>(xp, wp, sp, nullptr, fp, M, N, K, k_per_split);
        } else {
            mxfp8_w8a16_gemv_kernel<16, true><<<grid, block, 0, stream>>>(xp, wp, sp, nullptr, fp, M, N, K, k_per_split);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        out_bf16.copy_(tmp_f32);
    }
}

void fp8_perch_w8a16_sm121(
    torch::Tensor x,
    torch::Tensor w_u8,
    torch::Tensor row_scale,
    torch::Tensor out_bf16,
    torch::Tensor tmp_f32
) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(w_u8.is_cuda() && w_u8.is_contiguous() && w_u8.scalar_type() == torch::kUInt8);
    TORCH_CHECK(row_scale.is_cuda() && row_scale.is_contiguous() && row_scale.scalar_type() == torch::kFloat32);
    const int M = (int)x.size(0);
    const int K = (int)x.size(1);
    const int N = (int)w_u8.size(0);
    TORCH_CHECK(M >= 1 && M <= 16, "fp8_perch_w8a16_sm121 handles M in 1..16");
    TORCH_CHECK(K % 16 == 0, "K must be multiple of 16");

    const int split_k = choose_split_k(N, K);
    const int k_per_split = ((K / split_k + 511) / 512) * 512;
    const int eff_sk = (K + k_per_split - 1) / k_per_split;
    auto stream = c10::cuda::getCurrentCUDAStream();
    dim3 grid((N + 3) / 4, eff_sk);
    dim3 block(128);

    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const auto* wp = w_u8.data_ptr<uint8_t>();
    const float* sp = row_scale.data_ptr<float>();
    auto* op = reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr());

    if (eff_sk == 1) {
        if (M == 1) {
            fp8_perch_w8a16_gemv_kernel<1, false><<<grid, block, 0, stream>>>(xp, wp, sp, op, nullptr, M, N, K, k_per_split);
        } else if (M <= 4) {
            fp8_perch_w8a16_gemv_kernel<4, false><<<grid, block, 0, stream>>>(xp, wp, sp, op, nullptr, M, N, K, k_per_split);
        } else if (M <= 8) {
            fp8_perch_w8a16_gemv_kernel<8, false><<<grid, block, 0, stream>>>(xp, wp, sp, op, nullptr, M, N, K, k_per_split);
        } else {
            fp8_perch_w8a16_gemv_kernel<16, false><<<grid, block, 0, stream>>>(xp, wp, sp, op, nullptr, M, N, K, k_per_split);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        tmp_f32.zero_();
        float* fp = tmp_f32.data_ptr<float>();
        if (M == 1) {
            fp8_perch_w8a16_gemv_kernel<1, true><<<grid, block, 0, stream>>>(xp, wp, sp, nullptr, fp, M, N, K, k_per_split);
        } else if (M <= 4) {
            fp8_perch_w8a16_gemv_kernel<4, true><<<grid, block, 0, stream>>>(xp, wp, sp, nullptr, fp, M, N, K, k_per_split);
        } else if (M <= 8) {
            fp8_perch_w8a16_gemv_kernel<8, true><<<grid, block, 0, stream>>>(xp, wp, sp, nullptr, fp, M, N, K, k_per_split);
        } else {
            fp8_perch_w8a16_gemv_kernel<16, true><<<grid, block, 0, stream>>>(xp, wp, sp, nullptr, fp, M, N, K, k_per_split);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        out_bf16.copy_(tmp_f32);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mxfp8_w8a16_sm121", &mxfp8_w8a16_sm121, "SM121 MXFP8 block-32 W8A16 decode GEMV");
    m.def("fp8_perch_w8a16_sm121", &fp8_perch_w8a16_sm121, "SM121 per-channel FP8 W8A16 decode GEMV");
}
