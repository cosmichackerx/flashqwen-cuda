#include "kernels.cuh"
#include "config.hpp"

#include <cmath>
#include <cstdint>

namespace flashqwen {

namespace {

constexpr int WARP_SIZE = 32;

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__global__ void bf16_to_fp16_kernel(const __nv_bfloat16* __restrict__ src, half* __restrict__ dst, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2half_rn(__bfloat162float(src[i]));
    }
}

__global__ void fp32_to_fp16_kernel(const float* __restrict__ src, half* __restrict__ dst, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2half_rn(src[i]);
    }
}

__global__ void embedding_lookup_kernel(
    const half* __restrict__ table,
    const int* __restrict__ token_ids,
    half* __restrict__ out,
    int hidden_size
) {
    int row = blockIdx.x;
    int tok = token_ids[row];
    const half* src = table + static_cast<int64_t>(tok) * hidden_size;
    half* dst = out + static_cast<int64_t>(row) * hidden_size;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        dst[i] = src[i];
    }
}

__global__ void rmsnorm_kernel(
    const half* __restrict__ x,
    const half* __restrict__ weight,
    half* __restrict__ out,
    int dim,
    float eps
) {
    const int row = blockIdx.x;
    const half* x_row = x + static_cast<int64_t>(row) * dim;
    half* o_row = out + static_cast<int64_t>(row) * dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = __half2float(x_row[i]);
        sum_sq += v * v;
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float shared[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) shared[wid] = sum_sq;
    __syncthreads();

    if (wid == 0) {
        int nwarps = (blockDim.x + 31) >> 5;
        float total = (lane < nwarps) ? shared[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) shared[0] = rsqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();

    float inv_rms = shared[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = __half2float(x_row[i]) * inv_rms * __half2float(weight[i]);
        o_row[i] = __float2half_rn(v);
    }
}

/// Fused Qwen3 per-head QK-RMSNorm + NeoX half-split RoPE (supports batched [n_tokens, n_heads, head_dim]).
/// Grid: (n_heads, n_tokens)
__global__ void qk_rmsnorm_rope_batched_kernel(
    half* __restrict__ x,
    const half* __restrict__ norm_weight,
    int n_heads,
    int head_dim,
    int start_pos,
    float eps,
    float rope_theta
) {
    const int head = blockIdx.x;
    const int tok = blockIdx.y;
    const int pos = start_pos + tok;
    half* h = x + (static_cast<int64_t>(tok) * n_heads + head) * head_dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float v = __half2float(h[i]);
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float shared[32];
    __shared__ float buf[256];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) shared[wid] = sum_sq;
    __syncthreads();

    if (wid == 0) {
        int nwarps = (blockDim.x + 31) >> 5;
        float t = (lane < nwarps) ? shared[lane] : 0.0f;
        t = warp_reduce_sum(t);
        if (lane == 0) shared[0] = rsqrtf(t / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    float inv_rms = shared[0];
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        buf[i] = __half2float(h[i]) * inv_rms * __half2float(norm_weight[i]);
    }
    __syncthreads();

    int half_d = head_dim >> 1;
    for (int i = threadIdx.x; i < half_d; i += blockDim.x) {
        float freq = 1.0f / powf(rope_theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
        float angle = static_cast<float>(pos) * freq;
        float cs = cosf(angle);
        float sn = sinf(angle);
        float x0 = buf[i];
        float x1 = buf[i + half_d];
        h[i]          = __float2half_rn(x0 * cs - x1 * sn);
        h[i + half_d] = __float2half_rn(x1 * cs + x0 * sn);
    }
}

__global__ void swiglu_kernel(const half* __restrict__ gate, const half* __restrict__ up, half* __restrict__ out, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = __half2float(gate[i]);
        float silu_g = g / (1.0f + expf(-g));
        out[i] = __float2half_rn(silu_g * __half2float(up[i]));
    }
}

__global__ void residual_add_kernel(half* __restrict__ x, const half* __restrict__ y, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = __float2half_rn(__half2float(x[i]) + __half2float(y[i]));
    }
}

/// Roofline-optimized FP16 GEMV (decode M=1).
/// Uses 128-bit float4 vectorized loads (8 FP16 per thread per instruction) + warp shuffle.
/// Assigns 8 warps per block = 8 output rows per block for high SM occupancy on T4 sm_75.
__global__ void gemv_fp16_vec8_kernel(
    const half* __restrict__ W,
    const half* __restrict__ x,
    half* __restrict__ y,
    int out_dim,
    int in_dim
) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (row >= out_dim) return;

    const int n_vec8 = in_dim >> 3; // in_dim / 8
    const uint4* W8 = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(row) * in_dim);
    const uint4* x8 = reinterpret_cast<const uint4*>(x);

    float acc = 0.0f;
    for (int k = lane; k < n_vec8; k += WARP_SIZE) {
        uint4 wv = W8[k];
        uint4 xv = x8[k];
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        const half2* xh = reinterpret_cast<const half2*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __half22float2(wh[j]);
            float2 xf = __half22float2(xh[j]);
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
    }
    const int tail_start = n_vec8 << 3;
    if (tail_start < in_dim) {
        const half* W_row = W + static_cast<int64_t>(row) * in_dim;
        for (int k = tail_start + lane; k < in_dim; k += WARP_SIZE) {
            acc = fmaf(__half2float(W_row[k]), __half2float(x[k]), acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y[row] = __float2half_rn(acc);
    }
}

/// Fallback half2 warp GEMV for unaligned pointers / small dims.
__global__ void gemv_fp16_warp_kernel(
    const half* __restrict__ W,
    const half* __restrict__ x,
    half* __restrict__ y,
    int out_dim,
    int in_dim
) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (row >= out_dim) return;

    const int in_dim2 = in_dim >> 1;
    const half2* W2 = reinterpret_cast<const half2*>(W + static_cast<int64_t>(row) * in_dim);
    const half2* x2 = reinterpret_cast<const half2*>(x);

    float acc = 0.0f;
    for (int k = lane; k < in_dim2; k += WARP_SIZE) {
        float2 wv = __half22float2(W2[k]);
        float2 xv = __half22float2(x2[k]);
        acc = fmaf(wv.x, xv.x, acc);
        acc = fmaf(wv.y, xv.y, acc);
    }
    if ((in_dim & 1) && lane == 0) {
        const half* W_row = W + static_cast<int64_t>(row) * in_dim;
        acc = fmaf(__half2float(W_row[in_dim - 1]), __half2float(x[in_dim - 1]), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y[row] = __float2half_rn(acc);
    }
}

/// Copy batched K/V tokens [n_tokens, n_kv_heads, head_dim] into contiguous KV cache at start_pos.
__global__ void store_kv_batched_kernel(
    const half* __restrict__ k_new,
    const half* __restrict__ v_new,
    half* __restrict__ k_cache,
    half* __restrict__ v_cache,
    int n_tokens,
    int kv_stride,
    int start_pos
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(n_tokens) * kv_stride;
    if (idx < total) {
        int64_t dst = static_cast<int64_t>(start_pos) * kv_stride + idx;
        k_cache[dst] = k_new[idx];
        v_cache[dst] = v_new[idx];
    }
}

/// Fused single-pass causal GQA attention (both decode and batched prefill).
/// Grid: (n_q_heads, n_tokens). Assumes K/V for 0..start_pos+n_tokens-1 already stored in cache.
__global__ void gqa_causal_attention_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    half* __restrict__ out,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int start_pos,
    float scale
) {
    const int qh = blockIdx.x;
    const int tok = blockIdx.y;
    const int pos = start_pos + tok;
    const int gqa = n_q_heads / n_kv_heads;
    const int kvh = qh / gqa;
    const int kv_stride = n_kv_heads * head_dim;
    const int q_stride = n_q_heads * head_dim;

    __shared__ float q_s[256];
    __shared__ float acc_s[256];
    __shared__ float red_s[32];
    __shared__ float stats_s[3];

    const half* q_ptr = q + static_cast<int64_t>(tok) * q_stride + qh * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        q_s[d] = __half2float(q_ptr[d]) * scale;
        acc_s[d] = 0.0f;
    }
    if (threadIdx.x == 0) {
        stats_s[0] = -1e30f;
        stats_s[1] = 0.0f;
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;

    for (int t = 0; t <= pos; ++t) {
        const half* kt = k_cache + static_cast<int64_t>(t) * kv_stride + kvh * head_dim;
        const half* vt = v_cache + static_cast<int64_t>(t) * kv_stride + kvh * head_dim;

        float dot = 0.0f;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            dot = fmaf(q_s[d], __half2float(kt[d]), dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) red_s[wid] = dot;
        __syncthreads();

        if (wid == 0) {
            float score = (lane < nwarps) ? red_s[lane] : 0.0f;
            score = warp_reduce_sum(score);
            if (lane == 0) {
                float m_old = stats_s[0];
                float m_new = fmaxf(m_old, score);
                float alpha = expf(m_old - m_new);
                float p = expf(score - m_new);
                stats_s[0] = m_new;
                stats_s[1] = stats_s[1] * alpha + p;
                stats_s[2] = alpha;
                red_s[0] = p;
            }
        }
        __syncthreads();

        float alpha = stats_s[2];
        float p = red_s[0];
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            acc_s[d] = fmaf(p, __half2float(vt[d]), acc_s[d] * alpha);
        }
        __syncthreads();
    }

    float inv_l = 1.0f / stats_s[1];
    half* o_ptr = out + static_cast<int64_t>(tok) * q_stride + qh * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        o_ptr[d] = __float2half_rn(acc_s[d] * inv_l);
    }
}

__global__ void argmax_fp16_kernel(const half* __restrict__ logits, int* __restrict__ out_idx, int vocab_size) {
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        float v = __half2float(logits[i]);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        int oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; }
    __syncthreads();

    if (wid == 0) {
        best_v = (lane < nwarps) ? sv[lane] : -1e30f;
        best_i = (lane < nwarps) ? si[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            int oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (ov > best_v) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) *out_idx = best_i;
    }
}

} // namespace

void launch_bf16_to_fp16(const __nv_bfloat16* src, half* dst, int64_t n, cudaStream_t stream) {
    int threads = 256;
    int blocks = static_cast<int>((n + threads - 1) / threads);
    bf16_to_fp16_kernel<<<blocks, threads, 0, stream>>>(src, dst, n);
}

void launch_fp32_to_fp16(const float* src, half* dst, int64_t n, cudaStream_t stream) {
    int threads = 256;
    int blocks = static_cast<int>((n + threads - 1) / threads);
    fp32_to_fp16_kernel<<<blocks, threads, 0, stream>>>(src, dst, n);
}

void launch_embedding_lookup(const half* table, const int* token_ids, half* out, int n_tokens, int hidden_size, cudaStream_t stream) {
    embedding_lookup_kernel<<<n_tokens, 256, 0, stream>>>(table, token_ids, out, hidden_size);
}

void launch_rmsnorm(const half* x, const half* weight, half* out, int rows, int dim, float eps, cudaStream_t stream) {
    rmsnorm_kernel<<<rows, 256, 0, stream>>>(x, weight, out, dim, eps);
}

void launch_qk_rmsnorm_rope_inplace(half* x, const half* norm_weight, int n_heads, int head_dim, int pos, float eps, float rope_theta, cudaStream_t stream) {
    dim3 grid(n_heads, 1);
    qk_rmsnorm_rope_batched_kernel<<<grid, 128, 0, stream>>>(x, norm_weight, n_heads, head_dim, pos, eps, rope_theta);
}

void launch_qk_rmsnorm_rope_batched_inplace(half* x, const half* norm_weight, int n_tokens, int n_heads, int head_dim, int start_pos, float eps, float rope_theta, cudaStream_t stream) {
    dim3 grid(n_heads, n_tokens);
    qk_rmsnorm_rope_batched_kernel<<<grid, 128, 0, stream>>>(x, norm_weight, n_heads, head_dim, start_pos, eps, rope_theta);
}

void launch_swiglu(const half* gate, const half* up, half* out, int64_t n, cudaStream_t stream) {
    int threads = 256;
    int blocks = static_cast<int>((n + threads - 1) / threads);
    swiglu_kernel<<<blocks, threads, 0, stream>>>(gate, up, out, n);
}

void launch_residual_add_inplace(half* x, const half* y, int64_t n, cudaStream_t stream) {
    int threads = 256;
    int blocks = static_cast<int>((n + threads - 1) / threads);
    residual_add_kernel<<<blocks, threads, 0, stream>>>(x, y, n);
}

void launch_gemv_fp16_warp(const half* W, const half* x, half* y, int out_dim, int in_dim, cudaStream_t stream) {
    const bool vec8_ok = ((in_dim & 7) == 0) &&
                         ((reinterpret_cast<uintptr_t>(W) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(x) & 15) == 0);
    if (vec8_ok) {
        constexpr int warps_per_block = 8;
        int blocks = (out_dim + warps_per_block - 1) / warps_per_block;
        gemv_fp16_vec8_kernel<<<blocks, warps_per_block * WARP_SIZE, 0, stream>>>(W, x, y, out_dim, in_dim);
    } else {
        constexpr int warps_per_block = 4;
        int blocks = (out_dim + warps_per_block - 1) / warps_per_block;
        gemv_fp16_warp_kernel<<<blocks, warps_per_block * WARP_SIZE, 0, stream>>>(W, x, y, out_dim, in_dim);
    }
}

void launch_gqa_decode_attention(
    const half* q, const half* k_new, const half* v_new,
    half* k_cache, half* v_cache, half* out,
    int n_q_heads, int n_kv_heads, int head_dim, int pos, float scale, cudaStream_t stream
) {
    const int kv_stride = n_kv_heads * head_dim;
    int threads = 256;
    int blocks = (kv_stride + threads - 1) / threads;
    store_kv_batched_kernel<<<blocks, threads, 0, stream>>>(k_new, v_new, k_cache, v_cache, 1, kv_stride, pos);
    dim3 grid(n_q_heads, 1);
    gqa_causal_attention_kernel<<<grid, 128, 0, stream>>>(
        q, k_cache, v_cache, out, n_q_heads, n_kv_heads, head_dim, pos, scale
    );
}

void launch_gqa_prefill_attention(
    const half* q, const half* k_new, const half* v_new,
    half* k_cache, half* v_cache, half* out,
    int n_tokens, int n_q_heads, int n_kv_heads, int head_dim, int start_pos, float scale, cudaStream_t stream
) {
    const int kv_stride = n_kv_heads * head_dim;
    int64_t total = static_cast<int64_t>(n_tokens) * kv_stride;
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    store_kv_batched_kernel<<<blocks, threads, 0, stream>>>(k_new, v_new, k_cache, v_cache, n_tokens, kv_stride, start_pos);
    dim3 grid(n_q_heads, n_tokens);
    gqa_causal_attention_kernel<<<grid, 128, 0, stream>>>(
        q, k_cache, v_cache, out, n_q_heads, n_kv_heads, head_dim, start_pos, scale
    );
}

void launch_argmax_fp16(const half* logits, int* out_idx, int vocab_size, cudaStream_t stream) {
    argmax_fp16_kernel<<<1, 1024, 0, stream>>>(logits, out_idx, vocab_size);
}

} // namespace flashqwen
