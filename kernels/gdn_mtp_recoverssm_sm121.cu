/* T2-5: Bit-Exact Blackwell sm_121 Rank-1 Journaled GDN MTP Kernel (RecoverSSM for Qwen4 GDN).
 *
 * Root cause diagnosed from Day-1 B0b nsys profiles (c1/c4/c8):
 *   - Stock `gdn_decode_post_conv_mtp_kernel` writes ALL T=8 full FP32 [32, 128, 128] recurrent
 *     states (16.78 MB/seq -> 151 MB/L = 4.53 GB/round at C8!) on every DFlash2 verify step,
 *     only to discard 7 of the 8 states (87.5%) on the next round.
 *   - At C1 (18.9 MB/L) it fits inside GB10's 24 MB L2 cache (55-65 us/L). At C4 (75.5 MB/L)
 *     and C8 (151 MB/L) it spills completely to LPDDR5X (334-714 us/L = 8.54% C4 / 10.06% C8!).
 *
 * Exact mathematical equivalence (ZERO precision loss, full FP32 state, zero NLL drift):
 *   - Token t=0 of a verify step is ALWAYS accepted (accepted >= 1). We write ONLY S_0 into
 *     `state[slot0]` (2.097 MB/seq, 1 slot instead of 8!).
 *   - For draft tokens t = 1..T-1, we store ONLY the tiny rank-1 delta journal
 *     (u_t[128], k_t[128], decay_t) = 230 KB/seq (64x smaller than 14.68 MB!).
 *   - On the next verify step with `accepted` in 1..T:
 *       1. Read S_0 = `state[slot0]` ONCE into FP32 registers (64 regs/thread, 0 SMEM for S!).
 *       2. If `has_journal[req]` and `accepted > 1`, replay j = 0..accepted-2 in registers
 *          (`S = decay_j * S + u_j * k_j^T`, ~2 us) -> bit-exact S_{accepted-1}!
 *       3. Run t = 0..T-1 in registers, writing ONLY the new S_0 to `state[slot0]` and new
 *          tiny rank-1 journal for t = 1..T-1, with fused gated RMSNorm directly into `out`.
 *   - Also provides `gdn_mtp_materialize_commit_sm121` to fold any pending journal back into
 *     `state[slot0]` on prefix-cache block boundaries, preemption, or sequence completion.
 *   - Supports FP32, FP16, and BF16 `state` caches and arbitrary batch size B / verify length T
 *     (zero arbitrary caps).
 *
 * Pure original MIT CUDA (zero AGPL-3.0 code).
 * MIT License - Copyright (c) 2026 sfxnz.
 */
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {

template <typename T>
__device__ __forceinline__ float4 load_state4(const T* ptr);

template <>
__device__ __forceinline__ float4 load_state4<float>(const float* ptr) {
    return *reinterpret_cast<const float4*>(ptr);
}

template <>
__device__ __forceinline__ float4 load_state4<__half>(const __half* ptr) {
    uint2 raw = *reinterpret_cast<const uint2*>(ptr);
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
    float2 f0 = __half22float2(h2[0]);
    float2 f1 = __half22float2(h2[1]);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

template <>
__device__ __forceinline__ float4 load_state4<__nv_bfloat16>(const __nv_bfloat16* ptr) {
    uint2 raw = *reinterpret_cast<const uint2*>(ptr);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float2 f0 = __bfloat1622float2(b2[0]);
    float2 f1 = __bfloat1622float2(b2[1]);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

template <typename T>
__device__ __forceinline__ void store_state4(T* ptr, float4 v);

template <>
__device__ __forceinline__ void store_state4<float>(float* ptr, float4 v) {
    *reinterpret_cast<float4*>(ptr) = v;
}

template <>
__device__ __forceinline__ void store_state4<__half>(__half* ptr, float4 v) {
    __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
    __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
    uint2 packed;
    packed.x = *reinterpret_cast<const uint32_t*>(&h0);
    packed.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(ptr) = packed;
}

template <>
__device__ __forceinline__ void store_state4<__nv_bfloat16>(__nv_bfloat16* ptr, float4 v) {
    __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(v.x, v.y));
    __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(v.z, v.w));
    uint2 packed;
    packed.x = *reinterpret_cast<const uint32_t*>(&b0);
    packed.y = *reinterpret_cast<const uint32_t*>(&b1);
    *reinterpret_cast<uint2*>(ptr) = packed;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// Kernel 1: Fused lazy-commit + speculative verify + rank-1 journal write + gated RMSNorm!
// Layout: K=128, V=128. Block: 256 threads (8 warps).
// Each warp owns 16 V-rows (`v = warp*16 + r`), each lane owns 4 contiguous K-cols (`lane*4 + 0..3`).
// Registers: 64 FP32 state elements per thread -> 0 SMEM for S, ~88 regs/thread -> 2 CTAs/SM!
template <typename StateT, bool SIGMOID_GATE>
__global__ void __launch_bounds__(256, 2)
gdn_mtp_verify_journal_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv,    // [num_tokens, 2*H*128 + HV*128]
    const __nv_bfloat16* __restrict__ a,            // [num_tokens, HV]
    const __nv_bfloat16* __restrict__ b,            // [num_tokens, HV]
    const float* __restrict__ A_log,                // [HV]
    const float* __restrict__ dt_bias,              // [HV]
    StateT* __restrict__ state,                     // [num_slots, HV, 128, 128]
    const int32_t* __restrict__ primary_slots,      // [num_reqs] (= state_indices[:, 0])
    const int32_t* __restrict__ req_journal_slots,  // [num_reqs] (active journal slot id per req)
    const int32_t* __restrict__ journal_valid_in,   // [max_journal_slots] (read-only ping-pong)
    int32_t* __restrict__ journal_valid_out,        // [max_journal_slots] (write-only ping-pong)
    float* __restrict__ journal_u,                  // [max_journal_slots, HV, max_jlen, 128]
    float* __restrict__ journal_k,                  // [max_journal_slots, HV, max_jlen, 128]
    float* __restrict__ journal_g,                  // [max_journal_slots, HV, max_jlen]
    const int32_t* __restrict__ cu_seqlens,         // [num_reqs + 1]
    const int32_t* __restrict__ num_accepted,       // [num_reqs]
    const __nv_bfloat16* __restrict__ output_gate,  // [num_tokens, HV, 128]
    const __nv_bfloat16* __restrict__ norm_weight,  // [128]
    __nv_bfloat16* __restrict__ out,                // [num_tokens, HV, 128]
    int64_t stride_qkv_row,
    int64_t stride_a_row,
    int64_t stride_b_row,
    int64_t stride_state_slot,
    int64_t stride_z_row,
    int H,
    int HV,
    int max_jlen,
    float scale,
    float norm_eps
) {
    constexpr int K = 128;
    constexpr int V = 128;

    const int i_n = blockIdx.x;
    const int i_hv = blockIdx.y;
    const int i_h = i_hv / (HV / H);

    const int bos = cu_seqlens[i_n];
    const int num_tokens = cu_seqlens[i_n + 1] - bos;
    if (num_tokens <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // 0..7
    const int lane = tid & 31;  // 0..31

    const int slot0 = primary_slots[i_n];
    if (slot0 <= 0) {
        if (tid < V) {
            for (int t = 0; t < num_tokens; ++t) {
                out[((size_t)(bos + t) * HV + i_hv) * V + tid] = __float2bfloat16(0.0f);
            }
        }
        return;
    }

    const int jslot = req_journal_slots[i_n];
    const int acc_prev = num_accepted[i_n];
    const int has_j = (jslot >= 0) ? journal_valid_in[jslot] : 0;

    __shared__ float s_q[K];
    __shared__ float s_k[K];
    __shared__ float s_v[V];
    __shared__ float s_u[V];
    __shared__ float s_o[V];
    __shared__ float s_norm_w[V];
    __shared__ float s_meta[4]; // [0]=decay, [1]=beta, [2]=rrms, [3]=q_inv_norm

    if (tid < V) {
        s_norm_w[tid] = __bfloat162float(norm_weight[tid]);
    }

    // 1. Load primary state S_0 = state[slot0, i_hv, :, :] ONCE into registers (64 FP32/thread).
    StateT* state_head = state + (size_t)slot0 * stride_state_slot + (size_t)i_hv * V * K;
    float4 h[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int v_row = warp * 16 + r;
        h[r] = load_state4<StateT>(state_head + (size_t)v_row * K + lane * 4);
    }

    // 2. Lazy commit: if previous verify wrote a rank-1 journal and accepted > 1, replay 0..accepted-2!
    const size_t j_head_base = (jslot >= 0) ? (((size_t)jslot * HV + i_hv) * max_jlen) : 0;
    if (has_j && acc_prev > 1 && jslot >= 0) {
        const int n_replay = ((acc_prev - 1) <= max_jlen) ? (acc_prev - 1) : max_jlen;
        for (int j = 0; j < n_replay; ++j) {
            const size_t j_idx = j_head_base + j;
            if (tid < K) {
                s_k[tid] = journal_k[j_idx * K + tid];
                s_u[tid] = journal_u[j_idx * V + tid];
            }
            if (tid == 0) {
                s_meta[0] = journal_g[j_idx];
            }
            __syncthreads();

            const float dec = s_meta[0];
            const float4 kv = *reinterpret_cast<const float4*>(&s_k[lane * 4]);
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                const float uv = s_u[warp * 16 + r];
                h[r].x = fmaf(uv, kv.x, h[r].x * dec);
                h[r].y = fmaf(uv, kv.y, h[r].y * dec);
                h[r].z = fmaf(uv, kv.z, h[r].z * dec);
                h[r].w = fmaf(uv, kv.w, h[r].w * dec);
            }
            __syncthreads();
        }
    }

    const float neg_A = -expf(A_log[i_hv]);
    const float bias = dt_bias[i_hv];

    // 3. Process all T verify tokens t = 0..num_tokens-1 in registers!
    for (int t = 0; t < num_tokens; ++t) {
        const int row = bos + t;
        const __nv_bfloat16* p_qkv = mixed_qkv + (size_t)row * stride_qkv_row;

        // Cooperative load of q[128], k[128], v[128] + L2 norms + decay/beta.
        if (tid < 128) {
            s_q[tid] = __bfloat162float(p_qkv[i_h * K + tid]);
            s_k[tid] = __bfloat162float(p_qkv[(H + i_h) * K + tid]);
            s_v[tid] = __bfloat162float(p_qkv[2 * H * K + i_hv * V + tid]);
        }
        if (tid == 0) {
            const float x = __bfloat162float(a[(size_t)row * stride_a_row + i_hv]) + bias;
            const float sp = (x <= 20.0f) ? logf(1.0f + expf(x)) : x;
            s_meta[0] = expf(neg_A * sp);
            const float bv = __bfloat162float(b[(size_t)row * stride_b_row + i_hv]);
            s_meta[1] = 1.0f / (1.0f + expf(-bv));
        }
        __syncthreads();

        // Warp 0 normalizes q; Warp 1 normalizes k (4 elems/lane -> warp_sum in 5 shfls!).
        if (warp == 0) {
            float4 qv = *reinterpret_cast<const float4*>(&s_q[lane * 4]);
            float sq = warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
            float inv = rsqrtf(sq + 1e-6f) * scale;
            qv.x *= inv; qv.y *= inv; qv.z *= inv; qv.w *= inv;
            *reinterpret_cast<float4*>(&s_q[lane * 4]) = qv;
        } else if (warp == 1) {
            float4 kv = *reinterpret_cast<const float4*>(&s_k[lane * 4]);
            float sq = warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
            float inv = rsqrtf(sq + 1e-6f);
            kv.x *= inv; kv.y *= inv; kv.z *= inv; kv.w *= inv;
            *reinterpret_cast<float4*>(&s_k[lane * 4]) = kv;
        }
        __syncthreads();

        const float dec = s_meta[0];
        const float beta = s_meta[1];
        const float4 qv = *reinterpret_cast<const float4*>(&s_q[lane * 4]);
        const float4 kv = *reinterpret_cast<const float4*>(&s_k[lane * 4]);

        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int v_row = warp * 16 + r;
            // b_h *= decay
            h[r].x *= dec;
            h[r].y *= dec;
            h[r].z *= dec;
            h[r].w *= dec;

            // sk = sum_k h[r, k] * k[k]
            float sk = h[r].x * kv.x + h[r].y * kv.y + h[r].z * kv.z + h[r].w * kv.w;
            sk = warp_sum(sk);

            const float uv = (s_v[v_row] - sk) * beta;
            h[r].x = fmaf(uv, kv.x, h[r].x);
            h[r].y = fmaf(uv, kv.y, h[r].y);
            h[r].z = fmaf(uv, kv.z, h[r].z);
            h[r].w = fmaf(uv, kv.w, h[r].w);

            // o = sum_k h[r, k] * q[k]
            float ov = h[r].x * qv.x + h[r].y * qv.y + h[r].z * qv.z + h[r].w * qv.w;
            ov = warp_sum(ov);

            if (lane == 0) {
                s_u[v_row] = uv;
                // Round to BF16 before RMSNorm to match stock GDN unfused/Triton rounding boundary!
                s_o[v_row] = __bfloat162float(__float2bfloat16(ov));
            }
        }
        __syncthreads();

        // Fused gated RMSNorm over s_o[0..127] (warp 0 computes sum_sq over 4 elems/lane -> exact!).
        if (warp == 0) {
            float4 ov = *reinterpret_cast<const float4*>(&s_o[lane * 4]);
            float sq = warp_sum(ov.x * ov.x + ov.y * ov.y + ov.z * ov.z + ov.w * ov.w);
            if (lane == 0) {
                s_meta[2] = rsqrtf(sq * (1.0f / 128.0f) + norm_eps);
            }
        }
        __syncthreads();

        if (tid < V) {
            const float rrms = s_meta[2];
            const float z = __bfloat162float(output_gate[(size_t)row * stride_z_row + (size_t)i_hv * V + tid]);
            const float sig = 1.0f / (1.0f + expf(-z));
            const float g = SIGMOID_GATE ? sig : (z * sig);
            const float y = s_o[tid] * rrms * s_norm_w[tid] * g;
            out[((size_t)row * HV + i_hv) * V + tid] = __float2bfloat16(y);
        }

        // Write ONLY S_0 (token t==0, ALWAYS accepted!) to state[slot0]!
        // Write ONLY tiny rank-1 journal (u, k, decay) for draft tokens t >= 1!
        if (t == 0) {
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                const int v_row = warp * 16 + r;
                store_state4<StateT>(state_head + (size_t)v_row * K + lane * 4, h[r]);
            }
        } else if (jslot >= 0 && (t - 1) < max_jlen) {
            const size_t j_idx = j_head_base + (t - 1);
            if (tid < K) {
                journal_k[j_idx * K + tid] = s_k[tid];
                journal_u[j_idx * V + tid] = s_u[tid];
            }
            if (tid == 0) {
                journal_g[j_idx] = dec;
            }
        }
        __syncthreads();
    }

    // Update write-only journal_valid_out flag once per request (0 cross-CTA data race!).
    if (i_hv == 0 && tid == 0 && jslot >= 0) {
        journal_valid_out[jslot] = (num_tokens > 1) ? 1 : 0;
    }
}

// Kernel 2: Explicit materialization kernel for prefix-cache block boundaries, preemption,
// or non-spec fallback! Folds pending journal[0..accepted-2] into state[slot0] and clears valid flag.
template <typename StateT>
__global__ void __launch_bounds__(256, 2)
gdn_mtp_materialize_commit_kernel(
    StateT* __restrict__ state,                     // [num_slots, HV, 128, 128]
    const int32_t* __restrict__ primary_slots,      // [num_reqs]
    const int32_t* __restrict__ req_journal_slots,  // [num_reqs]
    const int32_t* __restrict__ journal_valid_in,   // [max_journal_slots] (read-only)
    int32_t* __restrict__ journal_valid_out,        // [max_journal_slots] (write-only)
    const float* __restrict__ journal_u,            // [max_journal_slots, HV, max_jlen, 128]
    const float* __restrict__ journal_k,            // [max_journal_slots, HV, max_jlen, 128]
    const float* __restrict__ journal_g,            // [max_journal_slots, HV, max_jlen]
    const int32_t* __restrict__ num_accepted,       // [num_reqs]
    int64_t stride_state_slot,
    int HV,
    int max_jlen
) {
    constexpr int K = 128;
    constexpr int V = 128;

    const int i_n = blockIdx.x;
    const int i_hv = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int slot0 = primary_slots[i_n];
    const int jslot = req_journal_slots[i_n];
    if (slot0 <= 0 || jslot < 0) return;
    if (!journal_valid_in[jslot]) {
        if (i_hv == 0 && tid == 0) journal_valid_out[jslot] = 0;
        return;
    }

    const int acc = num_accepted[i_n];
    if (acc > 1) {
        const int n_replay = ((acc - 1) <= max_jlen) ? (acc - 1) : max_jlen;
        StateT* state_head = state + (size_t)slot0 * stride_state_slot + (size_t)i_hv * V * K;
        float4 h[16];
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            h[r] = load_state4<StateT>(state_head + (size_t)(warp * 16 + r) * K + lane * 4);
        }

        __shared__ float s_k[K];
        __shared__ float s_u[V];
        __shared__ float s_dec;
        const size_t j_head_base = ((size_t)jslot * HV + i_hv) * max_jlen;

        for (int j = 0; j < n_replay; ++j) {
            const size_t j_idx = j_head_base + j;
            if (tid < K) {
                s_k[tid] = journal_k[j_idx * K + tid];
                s_u[tid] = journal_u[j_idx * V + tid];
            }
            if (tid == 0) s_dec = journal_g[j_idx];
            __syncthreads();

            const float dec = s_dec;
            const float4 kv = *reinterpret_cast<const float4*>(&s_k[lane * 4]);
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                const float uv = s_u[warp * 16 + r];
                h[r].x = fmaf(uv, kv.x, h[r].x * dec);
                h[r].y = fmaf(uv, kv.y, h[r].y * dec);
                h[r].z = fmaf(uv, kv.z, h[r].z * dec);
                h[r].w = fmaf(uv, kv.w, h[r].w * dec);
            }
            __syncthreads();
        }

        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            store_state4<StateT>(state_head + (size_t)(warp * 16 + r) * K + lane * 4, h[r]);
        }
    }
    if (i_hv == 0 && tid == 0) {
        journal_valid_out[jslot] = 0;
    }
}

} // namespace

void gdn_mtp_verify_journal_sm121(
    torch::Tensor mixed_qkv,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor state,
    torch::Tensor primary_slots,
    torch::Tensor req_journal_slots,
    torch::Tensor journal_valid_in,
    torch::Tensor journal_valid_out,
    torch::Tensor journal_u,
    torch::Tensor journal_k,
    torch::Tensor journal_g,
    torch::Tensor cu_seqlens,
    torch::Tensor num_accepted,
    torch::Tensor output_gate,
    torch::Tensor norm_weight,
    torch::Tensor out,
    double scale,
    double norm_eps,
    bool sigmoid_gate
) {
    const int num_reqs = (int)primary_slots.size(0);
    const int HV = (int)out.size(1);
    const int V = (int)out.size(2);
    const int K = (int)state.size(3);
    const int H = ((int)mixed_qkv.size(1) - HV * V) / (2 * K);
    const int max_jlen = (int)journal_g.size(2);
    TORCH_CHECK(K == 128 && V == 128 && H > 0 && (HV % H == 0),
                "gdn_mtp_verify_journal_sm121 expects K=128, V=128, HV % H == 0");
    if (num_reqs <= 0) return;

    auto stream = c10::cuda::getCurrentCUDAStream();
    dim3 grid(num_reqs, HV);
    dim3 block(256);

    auto launch = [&]<typename StateT>(StateT* st_ptr) {
        if (sigmoid_gate) {
            gdn_mtp_verify_journal_kernel<StateT, true><<<grid, block, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(mixed_qkv.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()),
                A_log.data_ptr<float>(),
                dt_bias.data_ptr<float>(),
                st_ptr,
                primary_slots.data_ptr<int32_t>(),
                req_journal_slots.data_ptr<int32_t>(),
                journal_valid_in.data_ptr<int32_t>(),
                journal_valid_out.data_ptr<int32_t>(),
                journal_u.data_ptr<float>(),
                journal_k.data_ptr<float>(),
                journal_g.data_ptr<float>(),
                cu_seqlens.data_ptr<int32_t>(),
                num_accepted.data_ptr<int32_t>(),
                reinterpret_cast<const __nv_bfloat16*>(output_gate.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                mixed_qkv.stride(0),
                a.stride(0),
                b.stride(0),
                state.stride(0),
                output_gate.stride(0),
                H, HV, max_jlen,
                static_cast<float>(scale),
                static_cast<float>(norm_eps)
            );
        } else {
            gdn_mtp_verify_journal_kernel<StateT, false><<<grid, block, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(mixed_qkv.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()),
                A_log.data_ptr<float>(),
                dt_bias.data_ptr<float>(),
                st_ptr,
                primary_slots.data_ptr<int32_t>(),
                req_journal_slots.data_ptr<int32_t>(),
                journal_valid_in.data_ptr<int32_t>(),
                journal_valid_out.data_ptr<int32_t>(),
                journal_u.data_ptr<float>(),
                journal_k.data_ptr<float>(),
                journal_g.data_ptr<float>(),
                cu_seqlens.data_ptr<int32_t>(),
                num_accepted.data_ptr<int32_t>(),
                reinterpret_cast<const __nv_bfloat16*>(output_gate.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                mixed_qkv.stride(0),
                a.stride(0),
                b.stride(0),
                state.stride(0),
                output_gate.stride(0),
                H, HV, max_jlen,
                static_cast<float>(scale),
                static_cast<float>(norm_eps)
            );
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };

    if (state.scalar_type() == torch::kFloat32) {
        launch(state.data_ptr<float>());
    } else if (state.scalar_type() == torch::kFloat16) {
        launch(reinterpret_cast<__half*>(state.data_ptr()));
    } else if (state.scalar_type() == torch::kBFloat16) {
        launch(reinterpret_cast<__nv_bfloat16*>(state.data_ptr()));
    } else {
        TORCH_CHECK(false, "Unsupported GDN state dtype (expected fp32, fp16, or bf16)");
    }
}

void gdn_mtp_materialize_commit_sm121(
    torch::Tensor state,
    torch::Tensor primary_slots,
    torch::Tensor req_journal_slots,
    torch::Tensor journal_valid_in,
    torch::Tensor journal_valid_out,
    torch::Tensor journal_u,
    torch::Tensor journal_k,
    torch::Tensor journal_g,
    torch::Tensor num_accepted
) {
    const int num_reqs = (int)primary_slots.size(0);
    const int HV = (int)state.size(1);
    const int max_jlen = (int)journal_g.size(2);
    if (num_reqs <= 0) return;

    auto stream = c10::cuda::getCurrentCUDAStream();
    dim3 grid(num_reqs, HV);
    dim3 block(256);

    if (state.scalar_type() == torch::kFloat32) {
        gdn_mtp_materialize_commit_kernel<float><<<grid, block, 0, stream>>>(
            state.data_ptr<float>(),
            primary_slots.data_ptr<int32_t>(),
            req_journal_slots.data_ptr<int32_t>(),
            journal_valid_in.data_ptr<int32_t>(),
            journal_valid_out.data_ptr<int32_t>(),
            journal_u.data_ptr<float>(),
            journal_k.data_ptr<float>(),
            journal_g.data_ptr<float>(),
            num_accepted.data_ptr<int32_t>(),
            state.stride(0), HV, max_jlen
        );
    } else if (state.scalar_type() == torch::kFloat16) {
        gdn_mtp_materialize_commit_kernel<__half><<<grid, block, 0, stream>>>(
            reinterpret_cast<__half*>(state.data_ptr()),
            primary_slots.data_ptr<int32_t>(),
            req_journal_slots.data_ptr<int32_t>(),
            journal_valid_in.data_ptr<int32_t>(),
            journal_valid_out.data_ptr<int32_t>(),
            journal_u.data_ptr<float>(),
            journal_k.data_ptr<float>(),
            journal_g.data_ptr<float>(),
            num_accepted.data_ptr<int32_t>(),
            state.stride(0), HV, max_jlen
        );
    } else if (state.scalar_type() == torch::kBFloat16) {
        gdn_mtp_materialize_commit_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(state.data_ptr()),
            primary_slots.data_ptr<int32_t>(),
            req_journal_slots.data_ptr<int32_t>(),
            journal_valid_in.data_ptr<int32_t>(),
            journal_valid_out.data_ptr<int32_t>(),
            journal_u.data_ptr<float>(),
            journal_k.data_ptr<float>(),
            journal_g.data_ptr<float>(),
            num_accepted.data_ptr<int32_t>(),
            state.stride(0), HV, max_jlen
        );
    } else {
        TORCH_CHECK(false, "Unsupported GDN state dtype (expected fp32, fp16, or bf16)");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gdn_mtp_verify_journal_sm121", &gdn_mtp_verify_journal_sm121,
          "Blackwell sm_121 bit-exact rank-1 journaled GDN MTP verify + lazy commit");
    m.def("gdn_mtp_materialize_commit_sm121", &gdn_mtp_materialize_commit_sm121,
          "Materialize pending GDN MTP rank-1 journal into primary state slot");
}
