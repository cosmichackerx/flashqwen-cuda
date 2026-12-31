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
    if (i < n) dst[i] = __float2half_rn(__bfloat162float(src[i]));
}

__global__ void fp32_to_fp16_kernel(const float* __restrict__ src, half* __restrict__ dst, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

/// One thread per group of 32 FP16 weights -> packs into 4 uint32_t + 1 half scale.
__global__ void quantize_fp16_to_w4a16_kernel(
    const half* __restrict__ src,
    uint32_t* __restrict__ qweight,
    half* __restrict__ scales,
    int out_dim,
    int in_dim
) {
    const int n_groups_per_row = in_dim / W4A16_GROUP_SIZE;
    const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total_groups = static_cast<int64_t>(out_dim) * n_groups_per_row;
    if (gid >= total_groups) return;

    const half* w = src + gid * W4A16_GROUP_SIZE;
    float max_abs = 0.0f;
    #pragma unroll
    for (int i = 0; i < W4A16_GROUP_SIZE; ++i) {
        float av = fabsf(__half2float(w[i]));
        if (av > max_abs) max_abs = av;
    }
    const float scale_f = (max_abs > 1e-8f) ? (max_abs / 7.0f) : 1.0f;
    const half scale_h = __float2half_rn(scale_f);
    const float inv_s = (max_abs > 1e-8f) ? (1.0f / __half2float(scale_h)) : 0.0f;
    scales[gid] = scale_h;

    uint32_t* q_out = qweight + gid * (W4A16_GROUP_SIZE / 8); // 4 uint32_t
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t packed = 0;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            float vf = __half2float(w[p * 8 + b]) * inv_s;
            int qi = static_cast<int>(rintf(vf));
            if (qi < -8) qi = -8;
            if (qi > 7) qi = 7;
            uint32_t u = static_cast<uint32_t>(qi + 8) & 0xFu;
            packed |= (u << (b * 4));
        }
        q_out[p] = packed;
    }
}

/// One thread per uint32_t (8 unpacked FP16 weights).
__global__ void dequantize_w4a16_to_fp16_kernel(
    const uint32_t* __restrict__ qweight,
    const half* __restrict__ scales,
    half* __restrict__ dst,
    int64_t total_words
) {
    const int64_t wi = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (wi >= total_words) return;

    const uint32_t packed = qweight[wi];
    const float s = __half2float(scales[wi >> 2]); // 4 words per group of 32
    half* out = dst + (wi << 3);
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        int q = static_cast<int>((packed >> (b * 4)) & 0xFu) - 8;
        out[b] = __float2half_rn(static_cast<float>(q) * s);
    }
}

/// Fused W4A16 INT4 dequant-GEMV (decode M=1) — winning Turing sm_75 kernel!
/// Measured A/B on Tesla T4 (qwen3-1.7b):
///   - uint32_t (8 weights/lane, 4 warps/block): 127.84 tok/s (123.7 GB/s)  <-- WINNER
///   - uint4   (32 weights/lane, 4 warps/block): 119.88 tok/s (116.0 GB/s)  (higher reg pressure)
__global__ void gemv_w4a16_warp_kernel(
    const uint32_t* __restrict__ qweight,
    const half* __restrict__ scales,
    const half* __restrict__ x,
    half* __restrict__ y,
    int out_dim,
    int in_dim
) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (row >= out_dim) return;

    const int n_words = in_dim >> 3;        // in_dim / 8
    const int n_groups = in_dim >> 5;       // in_dim / 32
    const uint32_t* qw_row = qweight + static_cast<int64_t>(row) * n_words;
    const half* sc_row = scales + static_cast<int64_t>(row) * n_groups;
    const uint4* x8 = reinterpret_cast<const uint4*>(x);

    float acc = 0.0f;
    for (int wi = lane; wi < n_words; wi += WARP_SIZE) {
        const uint32_t packed = qw_row[wi];
        const float s = __half2float(sc_row[wi >> 2]);
        const uint4 xv = x8[wi];
        const half2* xh = reinterpret_cast<const half2*>(&xv);

        float gdot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __half22float2(xh[j]);
            int q0 = static_cast<int>((packed >> (j * 8)) & 0xFu) - 8;
            int q1 = static_cast<int>((packed >> (j * 8 + 4)) & 0xFu) - 8;
            gdot = fmaf(static_cast<float>(q0), xf.x, gdot);
            gdot = fmaf(static_cast<float>(q1), xf.y, gdot);
        }
        acc = fmaf(gdot, s, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y[row] = __float2half_rn(acc);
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
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) dst[i] = src[i];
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
        o_row[i] = __float2half_rn(__half2float(x_row[i]) * inv_rms * __half2float(weight[i]));
    }
}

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
        out[i] = __float2half_rn((g / (1.0f + expf(-g))) * __half2float(up[i]));
    }
}

__global__ void residual_add_kernel(half* __restrict__ x, const half* __restrict__ y, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = __float2half_rn(__half2float(x[i]) + __half2float(y[i]));
}

/// 4-warp half2 FP16 GEMV tuned for Tesla T4 sm_75 (212.8 GB/s / 66.5% peak HBM BW).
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
    if (lane == 0) y[row] = __float2half_rn(acc);
}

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
    if (threadIdx.x == 0) { stats_s[0] = -1e30f; stats_s[1] = 0.0f; }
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
        if (v > best_v) { best_v = v; best_i = i; }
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
    bf16_to_fp16_kernel<<<static_cast<int>((n + threads - 1) / threads), threads, 0, stream>>>(src, dst, n);
}

void launch_fp32_to_fp16(const float* src, half* dst, int64_t n, cudaStream_t stream) {
    int threads = 256;
    fp32_to_fp16_kernel<<<static_cast<int>((n + threads - 1) / threads), threads, 0, stream>>>(src, dst, n);
}

void launch_quantize_fp16_to_w4a16(const half* src, uint32_t* qweight, half* scales, int out_dim, int in_dim, cudaStream_t stream) {
    int64_t total_groups = static_cast<int64_t>(out_dim) * (in_dim / W4A16_GROUP_SIZE);
    int threads = 256;
    quantize_fp16_to_w4a16_kernel<<<static_cast<int>((total_groups + threads - 1) / threads), threads, 0, stream>>>(
        src, qweight, scales, out_dim, in_dim
    );
}

void launch_dequantize_w4a16_to_fp16(const uint32_t* qweight, const half* scales, half* dst, int out_dim, int in_dim, cudaStream_t stream) {
    int64_t total_words = static_cast<int64_t>(out_dim) * (in_dim >> 3);
    int threads = 256;
    dequantize_w4a16_to_fp16_kernel<<<static_cast<int>((total_words + threads - 1) / threads), threads, 0, stream>>>(
        qweight, scales, dst, total_words
    );
}

void launch_gemv_w4a16(const uint32_t* qweight, const half* scales, const half* x, half* y, int out_dim, int in_dim, cudaStream_t stream) {
    constexpr int warps_per_block = 4;
    int blocks = (out_dim + warps_per_block - 1) / warps_per_block;
    gemv_w4a16_warp_kernel<<<blocks, warps_per_block * WARP_SIZE, 0, stream>>>(qweight, scales, x, y, out_dim, in_dim);
}

void launch_embedding_lookup(const half* table, const int* token_ids, half* out, int n_tokens, int hidden_size, cudaStream_t stream) {
    embedding_lookup_kernel<<<n_tokens, 256, 0, stream>>>(table, token_ids, out, hidden_size);
}

void launch_rmsnorm(const half* x, const half* weight, half* out, int rows, int dim, float eps, cudaStream_t stream) {
    rmsnorm_kernel<<<rows, 256, 0, stream>>>(x, weight, out, dim, eps);
}

void launch_qk_rmsnorm_rope_inplace(half* x, const half* norm_weight, int n_heads, int head_dim, int pos, float eps, float rope_theta, cudaStream_t stream) {
    qk_rmsnorm_rope_batched_kernel<<<dim3(n_heads, 1), 128, 0, stream>>>(x, norm_weight, n_heads, head_dim, pos, eps, rope_theta);
}

void launch_qk_rmsnorm_rope_batched_inplace(half* x, const half* norm_weight, int n_tokens, int n_heads, int head_dim, int start_pos, float eps, float rope_theta, cudaStream_t stream) {
    qk_rmsnorm_rope_batched_kernel<<<dim3(n_heads, n_tokens), 128, 0, stream>>>(x, norm_weight, n_heads, head_dim, start_pos, eps, rope_theta);
}

void launch_swiglu(const half* gate, const half* up, half* out, int64_t n, cudaStream_t stream) {
    int threads = 256;
    swiglu_kernel<<<static_cast<int>((n + threads - 1) / threads), threads, 0, stream>>>(gate, up, out, n);
}

void launch_residual_add_inplace(half* x, const half* y, int64_t n, cudaStream_t stream) {
    int threads = 256;
    residual_add_kernel<<<static_cast<int>((n + threads - 1) / threads), threads, 0, stream>>>(x, y, n);
}

void launch_gemv_fp16_warp(const half* W, const half* x, half* y, int out_dim, int in_dim, cudaStream_t stream) {
    constexpr int warps_per_block = 4;
    int blocks = (out_dim + warps_per_block - 1) / warps_per_block;
    gemv_fp16_warp_kernel<<<blocks, warps_per_block * WARP_SIZE, 0, stream>>>(W, x, y, out_dim, in_dim);
}

void launch_gqa_decode_attention(
    const half* q, const half* k_new, const half* v_new,
    half* k_cache, half* v_cache, half* out,
    int n_q_heads, int n_kv_heads, int head_dim, int pos, float scale, cudaStream_t stream
) {
    const int kv_stride = n_kv_heads * head_dim;
    int threads = 256;
    store_kv_batched_kernel<<<(kv_stride + threads - 1) / threads, threads, 0, stream>>>(k_new, v_new, k_cache, v_cache, 1, kv_stride, pos);
    gqa_causal_attention_kernel<<<dim3(n_q_heads, 1), 128, 0, stream>>>(q, k_cache, v_cache, out, n_q_heads, n_kv_heads, head_dim, pos, scale);
}

void launch_gqa_prefill_attention(
    const half* q, const half* k_new, const half* v_new,
    half* k_cache, half* v_cache, half* out,
    int n_tokens, int n_q_heads, int n_kv_heads, int head_dim, int start_pos, float scale, cudaStream_t stream
) {
    const int kv_stride = n_kv_heads * head_dim;
    int64_t total = static_cast<int64_t>(n_tokens) * kv_stride;
    int threads = 256;
    store_kv_batched_kernel<<<static_cast<int>((total + threads - 1) / threads), threads, 0, stream>>>(k_new, v_new, k_cache, v_cache, n_tokens, kv_stride, start_pos);
    gqa_causal_attention_kernel<<<dim3(n_q_heads, n_tokens), 128, 0, stream>>>(q, k_cache, v_cache, out, n_q_heads, n_kv_heads, head_dim, start_pos, scale);
}

void launch_argmax_fp16(const half* logits, int* out_idx, int vocab_size, cudaStream_t stream) {
    argmax_fp16_kernel<<<1, 1024, 0, stream>>>(logits, out_idx, vocab_size);
}

} // namespace flashqwen
