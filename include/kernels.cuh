#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace flashqwen {

/// Symmetric group-wise INT4 quantization group size (32 FP16 weights -> 4 uint32_t + 1 half scale = 18 bytes = 4.5 bits/weight).
constexpr int W4A16_GROUP_SIZE = 32;

/// Convert raw BF16 weights on GPU into FP16 (ideal for T4 sm_75 Tensor Cores / half2).
void launch_bf16_to_fp16(const __nv_bfloat16* src, half* dst, int64_t n, cudaStream_t stream = nullptr);

/// Convert raw FP32 weights on GPU into FP16.
void launch_fp32_to_fp16(const float* src, half* dst, int64_t n, cudaStream_t stream = nullptr);

/// Quantize FP16 row-major weight matrix [out_dim, in_dim] into symmetric group-wise W4A16 on GPU.
/// `qweight`: [out_dim, in_dim / 8] uint32_t (8 unsigned 4-bit nibbles, offset by +8 -> [-8..7])
/// `scales`:  [out_dim, in_dim / W4A16_GROUP_SIZE] half
void launch_quantize_fp16_to_w4a16(
    const half* src,
    uint32_t* qweight,
    half* scales,
    int out_dim,
    int in_dim,
    cudaStream_t stream = nullptr
);

/// Dequantize a W4A16 matrix back to FP16 scratch buffer (used for batched cuBLAS prefill).
void launch_dequantize_w4a16_to_fp16(
    const uint32_t* qweight,
    const half* scales,
    half* dst,
    int out_dim,
    int in_dim,
    cudaStream_t stream = nullptr
);

/// Fused W4A16 INT4 dequant-GEMV for memory-bandwidth-bound M=1 decode (~3.56x less HBM traffic than FP16!):
/// y[out_dim] = dequant(qweight, scales) @ x[in_dim]
void launch_gemv_w4a16(
    const uint32_t* qweight,
    const half* scales,
    const half* x,
    half* y,
    int out_dim,
    int in_dim,
    cudaStream_t stream = nullptr
);

/// Token embedding gather: out[b, :] = table[tokens[b], :]
void launch_embedding_lookup(
    const half* table,
    const int* token_ids,
    half* out,
    int n_tokens,
    int hidden_size,
    cudaStream_t stream = nullptr
);

/// RMSNorm across last dimension `dim` for `rows` vectors.
void launch_rmsnorm(
    const half* x,
    const half* weight,
    half* out,
    int rows,
    int dim,
    float eps,
    cudaStream_t stream = nullptr
);

/// Fused Qwen3 per-head QK-RMSNorm + NeoX half-split RoPE applied in-place.
void launch_qk_rmsnorm_rope_inplace(
    half* x,
    const half* norm_weight,
    int n_heads,
    int head_dim,
    int pos,
    float eps,
    float rope_theta,
    cudaStream_t stream = nullptr
);

void launch_qk_rmsnorm_rope_batched_inplace(
    half* x,
    const half* norm_weight,
    int n_tokens,
    int n_heads,
    int head_dim,
    int start_pos,
    float eps,
    float rope_theta,
    cudaStream_t stream = nullptr
);

/// Fused SwiGLU: out[i] = silu(gate[i]) * up[i]
void launch_swiglu(const half* gate, const half* up, half* out, int64_t n, cudaStream_t stream = nullptr);

/// Elementwise residual addition: x[i] += y[i]
void launch_residual_add_inplace(half* x, const half* y, int64_t n, cudaStream_t stream = nullptr);

/// Memory-bandwidth-optimized FP16 GEMV for decode step (M=1).
/// Uses 4-warp half2 kernel tuned for Tesla T4 sm_75 (212.8 GB/s / 66.5% peak HBM BW).
void launch_gemv_fp16_warp(
    const half* W,
    const half* x,
    half* y,
    int out_dim,
    int in_dim,
    cudaStream_t stream = nullptr
);

/// Fused single-pass causal GQA attention for decode step (1 query token at `pos`).
void launch_gqa_decode_attention(
    const half* q,
    const half* k_new,
    const half* v_new,
    half* k_cache,
    half* v_cache,
    half* out,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int pos,
    float scale,
    cudaStream_t stream = nullptr
);

/// Fused batched causal GQA prefill attention.
void launch_gqa_prefill_attention(
    const half* q,
    const half* k_new,
    const half* v_new,
    half* k_cache,
    half* v_cache,
    half* out,
    int n_tokens,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int start_pos,
    float scale,
    cudaStream_t stream = nullptr
);

/// On-device greedy argmax over FP16 logits vector -> writes single token ID to `out_idx`.
void launch_argmax_fp16(const half* logits, int* out_idx, int vocab_size, cudaStream_t stream = nullptr);

} // namespace flashqwen
