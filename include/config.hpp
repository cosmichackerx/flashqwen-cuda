#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <string>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "[CUDA ERROR] %s:%d: %s (%s)\n",              \
                         __FILE__, __LINE__, cudaGetErrorString(err__), #call);\
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

#define CUBLAS_CHECK(call)                                                     \
    do {                                                                       \
        cublasStatus_t st__ = (call);                                          \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                   \
            std::fprintf(stderr, "[cuBLAS ERROR] %s:%d: status=%d (%s)\n",     \
                         __FILE__, __LINE__, static_cast<int>(st__), #call);   \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

namespace flashqwen {

struct Qwen3Config {
    int hidden_size = 2048;
    int intermediate_size = 6144;
    int num_hidden_layers = 28;
    int num_attention_heads = 16;
    int num_key_value_heads = 8;
    int head_dim = 128;
    int vocab_size = 151936;
    int max_seq_len = 2048;
    int eos_token_id = 151645;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 1000000.0f;
    bool tie_word_embeddings = true;

    int q_dim() const { return num_attention_heads * head_dim; }
    int kv_dim() const { return num_key_value_heads * head_dim; }
    int gqa_group() const { return num_attention_heads / num_key_value_heads; }
};

/// Minimal zero-dependency config.json field extractor (numeric/bool).
bool load_qwen3_config(const std::string& path, Qwen3Config& cfg);

} // namespace flashqwen
