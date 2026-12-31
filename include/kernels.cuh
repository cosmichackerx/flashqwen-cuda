#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace flashqwen {

/// Convert raw BF16 weights on GPU into FP16 (ideal for T4 sm_75 Tensor Cores / half2).
void launch_bf16_to_fp16(const __nv_bfloat16* src, half* dst, int64_t n, cudaStream_t stream = nullptr);

/// Convert raw FP32 weights on GPU into FP16.
void launch_fp32_to_fp16(const float* src, half* dst, int64_t n, cudaStream_t stream = nullptr);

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
/// x shape: [n_tokens, n_heads, head_dim]; position of token t is `start_pos + t`.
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

/// Memory-bandwidth-optimized FP16 GEMV for decode step (M=1):
/// y[out_dim] = W[out_dim, in_dim] @ x[in_dim]
/// Uses 128-bit float4 vectorized loads (8 FP16/load) + warp shuffle reductions.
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
    const half* q,             // [n_q_heads, head_dim]
    const half* k_new,         // [n_kv_heads, head_dim]
    const half* v_new,         // [n_kv_heads, head_dim]
    half* k_cache,             // [max_seq_len, n_kv_heads, head_dim]
    half* v_cache,             // [max_seq_len, n_kv_heads, head_dim]
    half* out,                 // [n_q_heads, head_dim]
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int pos,
    float scale,
    cudaStream_t stream = nullptr
);

/// Fused batched causal GQA prefill attention:
/// Stores K/V [n_tokens, n_kv_heads, head_dim] into cache at [start_pos..start_pos+n_tokens-1]
/// and computes causal attention for every (token, q_head) pair using online FP32 softmax.
void launch_gqa_prefill_attention(
    const half* q,             // [n_tokens, n_q_heads, head_dim]
    const half* k_new,         // [n_tokens, n_kv_heads, head_dim]
    const half* v_new,         // [n_tokens, n_kv_heads, head_dim]
    half* k_cache,             // [max_seq_len, n_kv_heads, head_dim]
    half* v_cache,             // [max_seq_len, n_kv_heads, head_dim]
    half* out,                 // [n_tokens, n_q_heads, head_dim]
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
