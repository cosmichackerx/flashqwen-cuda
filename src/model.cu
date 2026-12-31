#include "config.hpp"
#include "kernels.cuh"
#include "safetensors.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

namespace flashqwen {

namespace {

bool extract_int(const std::string& json, const std::string& key, int& out) {
    std::regex re("\"" + key + "\"\\s*:\\s*(-?\\d+)");
    std::smatch m;
    if (std::regex_search(json, m, re)) { out = std::stoi(m[1].str()); return true; }
    return false;
}

bool extract_float(const std::string& json, const std::string& key, float& out) {
    std::regex re("\"" + key + "\"\\s*:\\s*(-?\\d+(?:\\.\\d+)?(?:[eE][+-]?\\d+)?)");
    std::smatch m;
    if (std::regex_search(json, m, re)) { out = std::stof(m[1].str()); return true; }
    return false;
}

bool extract_bool(const std::string& json, const std::string& key, bool& out) {
    std::regex re("\"" + key + "\"\\s*:\\s*(true|false)");
    std::smatch m;
    if (std::regex_search(json, m, re)) { out = (m[1].str() == "true"); return true; }
    return false;
}

half* upload_as_fp16(const SafeTensorsFile& sf, const std::string& name, cudaStream_t stream) {
    const TensorInfo& ti = sf.info(name);
    const uint64_t n = ti.numel();
    half* d_fp16 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_fp16, n * sizeof(half)));

    if (ti.dtype == "F16") {
        CUDA_CHECK(cudaMemcpyAsync(d_fp16, sf.raw_ptr(name), n * sizeof(half), cudaMemcpyHostToDevice, stream));
    } else if (ti.dtype == "BF16") {
        __nv_bfloat16* d_tmp = nullptr;
        CUDA_CHECK(cudaMalloc(&d_tmp, n * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpyAsync(d_tmp, sf.raw_ptr(name), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        launch_bf16_to_fp16(d_tmp, d_fp16, static_cast<int64_t>(n), stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(d_tmp));
    } else if (ti.dtype == "F32") {
        float* d_tmp = nullptr;
        CUDA_CHECK(cudaMalloc(&d_tmp, n * sizeof(float)));
        CUDA_CHECK(cudaMemcpyAsync(d_tmp, sf.raw_ptr(name), n * sizeof(float), cudaMemcpyHostToDevice, stream));
        launch_fp32_to_fp16(d_tmp, d_fp16, static_cast<int64_t>(n), stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(d_tmp));
    } else {
        std::fprintf(stderr, "[loader] unsupported dtype '%s' for %s\n", ti.dtype.c_str(), name.c_str());
        std::exit(EXIT_FAILURE);
    }
    return d_fp16;
}

} // namespace

bool load_qwen3_config(const std::string& path, Qwen3Config& cfg) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string s = oss.str();

    extract_int(s, "hidden_size", cfg.hidden_size);
    extract_int(s, "intermediate_size", cfg.intermediate_size);
    extract_int(s, "num_hidden_layers", cfg.num_hidden_layers);
    extract_int(s, "num_attention_heads", cfg.num_attention_heads);
    extract_int(s, "num_key_value_heads", cfg.num_key_value_heads);
    extract_int(s, "head_dim", cfg.head_dim);
    extract_int(s, "vocab_size", cfg.vocab_size);
    extract_int(s, "eos_token_id", cfg.eos_token_id);
    extract_float(s, "rms_norm_eps", cfg.rms_norm_eps);
    extract_float(s, "rope_theta", cfg.rope_theta);
    extract_bool(s, "tie_word_embeddings", cfg.tie_word_embeddings);
    return true;
}

struct LayerWeights {
    half* input_ln = nullptr;
    half* q_proj = nullptr;
    half* k_proj = nullptr;
    half* v_proj = nullptr;
    half* o_proj = nullptr;
    half* q_norm = nullptr;
    half* k_norm = nullptr;
    half* post_ln = nullptr;
    half* gate_proj = nullptr;
    half* up_proj = nullptr;
    half* down_proj = nullptr;
};

class Qwen3Engine {
public:
    Qwen3Engine(const Qwen3Config& cfg, const std::string& safetensors_path)
        : cfg_(cfg), decode_weight_bytes_(0) {
        CUDA_CHECK(cudaStreamCreate(&stream_));
        CUBLAS_CHECK(cublasCreate(&cublas_));
        CUBLAS_CHECK(cublasSetStream(cublas_, stream_));

        auto t0 = std::chrono::steady_clock::now();
        SafeTensorsFile sf(safetensors_path);

        embed_tokens_ = upload_as_fp16(sf, "model.embed_tokens.weight", stream_);
        final_norm_ = upload_as_fp16(sf, "model.norm.weight", stream_);
        if (!cfg_.tie_word_embeddings && sf.has("lm_head.weight")) {
            lm_head_ = upload_as_fp16(sf, "lm_head.weight", stream_);
        } else {
            lm_head_ = embed_tokens_;
        }

        layers_.resize(cfg_.num_hidden_layers);
        for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
            const std::string p = "model.layers." + std::to_string(i) + ".";
            LayerWeights& lw = layers_[i];
            lw.input_ln  = upload_as_fp16(sf, p + "input_layernorm.weight", stream_);
            lw.q_proj    = upload_as_fp16(sf, p + "self_attn.q_proj.weight", stream_);
            lw.k_proj    = upload_as_fp16(sf, p + "self_attn.k_proj.weight", stream_);
            lw.v_proj    = upload_as_fp16(sf, p + "self_attn.v_proj.weight", stream_);
            lw.o_proj    = upload_as_fp16(sf, p + "self_attn.o_proj.weight", stream_);
            lw.q_norm    = upload_as_fp16(sf, p + "self_attn.q_norm.weight", stream_);
            lw.k_norm    = upload_as_fp16(sf, p + "self_attn.k_norm.weight", stream_);
            lw.post_ln   = upload_as_fp16(sf, p + "post_attention_layernorm.weight", stream_);
            lw.gate_proj = upload_as_fp16(sf, p + "mlp.gate_proj.weight", stream_);
            lw.up_proj   = upload_as_fp16(sf, p + "mlp.up_proj.weight", stream_);
            lw.down_proj = upload_as_fp16(sf, p + "mlp.down_proj.weight", stream_);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_));

        const int64_t h = cfg_.hidden_size;
        const int64_t qd = cfg_.q_dim();
        const int64_t kvd = cfg_.kv_dim();
        const int64_t inter = cfg_.intermediate_size;
        const int64_t per_layer = (qd * h + 2 * kvd * h + h * qd + 3 * inter * h) * sizeof(half);
        const int64_t head_bytes = static_cast<int64_t>(cfg_.vocab_size) * h * sizeof(half);
        decode_weight_bytes_ = per_layer * cfg_.num_hidden_layers + head_bytes;

        // Allocate KV cache [num_layers, max_seq_len, n_kv_heads, head_dim]
        const size_t kv_layer_elems = static_cast<size_t>(cfg_.max_seq_len) * cfg_.kv_dim();
        k_caches_.resize(cfg_.num_hidden_layers, nullptr);
        v_caches_.resize(cfg_.num_hidden_layers, nullptr);
        for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
            CUDA_CHECK(cudaMalloc(&k_caches_[i], kv_layer_elems * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&v_caches_[i], kv_layer_elems * sizeof(half)));
        }

        // Allocate reusable buffers sized for single-token decode (and prefill up to max_prefill_)
        max_prefill_ = cfg_.max_seq_len;
        CUDA_CHECK(cudaMalloc(&d_toks_, static_cast<size_t>(max_prefill_) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_next_tok_, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_x_, static_cast<size_t>(max_prefill_) * h * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_xb_, static_cast<size_t>(max_prefill_) * h * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_q_, static_cast<size_t>(max_prefill_) * qd * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_k_, static_cast<size_t>(max_prefill_) * kvd * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_v_, static_cast<size_t>(max_prefill_) * kvd * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_attn_, static_cast<size_t>(max_prefill_) * qd * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_gate_, static_cast<size_t>(max_prefill_) * inter * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_up_, static_cast<size_t>(max_prefill_) * inter * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_act_, static_cast<size_t>(max_prefill_) * inter * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_logits_, static_cast<size_t>(cfg_.vocab_size) * sizeof(half)));

        auto t1 = std::chrono::steady_clock::now();
        load_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    ~Qwen3Engine() {
        for (auto* p : k_caches_) cudaFree(p);
        for (auto* p : v_caches_) cudaFree(p);
        for (auto& lw : layers_) {
            cudaFree(lw.input_ln); cudaFree(lw.q_proj); cudaFree(lw.k_proj); cudaFree(lw.v_proj);
            cudaFree(lw.o_proj); cudaFree(lw.q_norm); cudaFree(lw.k_norm); cudaFree(lw.post_ln);
            cudaFree(lw.gate_proj); cudaFree(lw.up_proj); cudaFree(lw.down_proj);
        }
        if (lm_head_ && lm_head_ != embed_tokens_) cudaFree(lm_head_);
        cudaFree(embed_tokens_); cudaFree(final_norm_);
        cudaFree(d_toks_); cudaFree(d_next_tok_); cudaFree(d_x_); cudaFree(d_xb_);
        cudaFree(d_q_); cudaFree(d_k_); cudaFree(d_v_); cudaFree(d_attn_);
        cudaFree(d_gate_); cudaFree(d_up_); cudaFree(d_act_); cudaFree(d_logits_);
        cublasDestroy(cublas_);
        cudaStreamDestroy(stream_);
    }

    double load_ms() const { return load_ms_; }
    int64_t decode_weight_bytes() const { return decode_weight_bytes_; }

    /// Batched cuBLAS Tensor-Core prefill for `n_tokens` starting at KV position `start_pos`.
    /// Reads every weight matrix ONCE instead of `n_tokens` times, writing logits for the LAST token.
    void forward_prefill(const int* token_ids, int n_tokens, int start_pos) {
        CUDA_CHECK(cudaMemcpyAsync(d_toks_, token_ids, static_cast<size_t>(n_tokens) * sizeof(int), cudaMemcpyHostToDevice, stream_));
        launch_embedding_lookup(embed_tokens_, d_toks_, d_x_, n_tokens, cfg_.hidden_size, stream_);

        const int h = cfg_.hidden_size;
        const int qd = cfg_.q_dim();
        const int kvd = cfg_.kv_dim();
        const int inter = cfg_.intermediate_size;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
        const float alpha = 1.0f;
        const float beta = 0.0f;

        // Row-major Y[T, out] = X[T, in] @ W[out, in]^T
        // In col-major view: Y_cm[out, T] = W_cm[in, out]^T @ X_cm[in, T]
        auto matmul = [&](const half* W, const half* X, half* Y, int out_dim, int in_dim, int T) {
            CUBLAS_CHECK(cublasGemmEx(
                cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                out_dim, T, in_dim,
                &alpha,
                W, CUDA_R_16F, in_dim,
                X, CUDA_R_16F, in_dim,
                &beta,
                Y, CUDA_R_16F, out_dim,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
            ));
        };

        for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
            const LayerWeights& lw = layers_[i];

            launch_rmsnorm(d_x_, lw.input_ln, d_xb_, n_tokens, h, cfg_.rms_norm_eps, stream_);
            matmul(lw.q_proj, d_xb_, d_q_, qd, h, n_tokens);
            matmul(lw.k_proj, d_xb_, d_k_, kvd, h, n_tokens);
            matmul(lw.v_proj, d_xb_, d_v_, kvd, h, n_tokens);

            launch_qk_rmsnorm_rope_batched_inplace(d_q_, lw.q_norm, n_tokens, cfg_.num_attention_heads, cfg_.head_dim, start_pos, cfg_.rms_norm_eps, cfg_.rope_theta, stream_);
            launch_qk_rmsnorm_rope_batched_inplace(d_k_, lw.k_norm, n_tokens, cfg_.num_key_value_heads, cfg_.head_dim, start_pos, cfg_.rms_norm_eps, cfg_.rope_theta, stream_);

            launch_gqa_prefill_attention(
                d_q_, d_k_, d_v_,
                k_caches_[i], v_caches_[i], d_attn_,
                n_tokens, cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim,
                start_pos, attn_scale, stream_
            );

            matmul(lw.o_proj, d_attn_, d_xb_, h, qd, n_tokens);
            launch_residual_add_inplace(d_x_, d_xb_, static_cast<int64_t>(n_tokens) * h, stream_);

            launch_rmsnorm(d_x_, lw.post_ln, d_xb_, n_tokens, h, cfg_.rms_norm_eps, stream_);
            matmul(lw.gate_proj, d_xb_, d_gate_, inter, h, n_tokens);
            matmul(lw.up_proj, d_xb_, d_up_, inter, h, n_tokens);
            launch_swiglu(d_gate_, d_up_, d_act_, static_cast<int64_t>(n_tokens) * inter, stream_);
            matmul(lw.down_proj, d_act_, d_xb_, h, inter, n_tokens);
            launch_residual_add_inplace(d_x_, d_xb_, static_cast<int64_t>(n_tokens) * h, stream_);
        }

        // Only compute final RMSNorm + lm_head logits for the LAST prompt token!
        const half* last_x = d_x_ + static_cast<int64_t>(n_tokens - 1) * h;
        launch_rmsnorm(last_x, final_norm_, d_xb_, 1, h, cfg_.rms_norm_eps, stream_);
        matmul(lm_head_, d_xb_, d_logits_, cfg_.vocab_size, h, 1);
    }

    /// Single-token autoregressive decode at KV position `pos`.
    void forward_token(int token_id, int pos, bool use_cublas) {
        CUDA_CHECK(cudaMemcpyAsync(d_toks_, &token_id, sizeof(int), cudaMemcpyHostToDevice, stream_));
        launch_embedding_lookup(embed_tokens_, d_toks_, d_x_, 1, cfg_.hidden_size, stream_);

        const int h = cfg_.hidden_size;
        const int qd = cfg_.q_dim();
        const int kvd = cfg_.kv_dim();
        const int inter = cfg_.intermediate_size;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));

        auto matvec = [&](const half* W, const half* x, half* y, int out_dim, int in_dim) {
            if (use_cublas) {
                const float alpha = 1.0f;
                const float beta = 0.0f;
                CUBLAS_CHECK(cublasGemmEx(
                    cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                    out_dim, 1, in_dim,
                    &alpha,
                    W, CUDA_R_16F, in_dim,
                    x, CUDA_R_16F, in_dim,
                    &beta,
                    y, CUDA_R_16F, out_dim,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
                ));
            } else {
                launch_gemv_fp16_warp(W, x, y, out_dim, in_dim, stream_);
            }
        };

        for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
            const LayerWeights& lw = layers_[i];

            launch_rmsnorm(d_x_, lw.input_ln, d_xb_, 1, h, cfg_.rms_norm_eps, stream_);
            matvec(lw.q_proj, d_xb_, d_q_, qd, h);
            matvec(lw.k_proj, d_xb_, d_k_, kvd, h);
            matvec(lw.v_proj, d_xb_, d_v_, kvd, h);

            launch_qk_rmsnorm_rope_inplace(d_q_, lw.q_norm, cfg_.num_attention_heads, cfg_.head_dim, pos, cfg_.rms_norm_eps, cfg_.rope_theta, stream_);
            launch_qk_rmsnorm_rope_inplace(d_k_, lw.k_norm, cfg_.num_key_value_heads, cfg_.head_dim, pos, cfg_.rms_norm_eps, cfg_.rope_theta, stream_);

            launch_gqa_decode_attention(
                d_q_, d_k_, d_v_,
                k_caches_[i], v_caches_[i], d_attn_,
                cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim,
                pos, attn_scale, stream_
            );

            matvec(lw.o_proj, d_attn_, d_xb_, h, qd);
            launch_residual_add_inplace(d_x_, d_xb_, h, stream_);

            launch_rmsnorm(d_x_, lw.post_ln, d_xb_, 1, h, cfg_.rms_norm_eps, stream_);
            matvec(lw.gate_proj, d_xb_, d_gate_, inter, h);
            matvec(lw.up_proj, d_xb_, d_up_, inter, h);
            launch_swiglu(d_gate_, d_up_, d_act_, inter, stream_);
            matvec(lw.down_proj, d_act_, d_xb_, h, inter);
            launch_residual_add_inplace(d_x_, d_xb_, h, stream_);
        }

        launch_rmsnorm(d_x_, final_norm_, d_xb_, 1, h, cfg_.rms_norm_eps, stream_);
        matvec(lm_head_, d_xb_, d_logits_, cfg_.vocab_size, h);
    }

    int greedy_next_token() {
        launch_argmax_fp16(d_logits_, d_next_tok_, cfg_.vocab_size, stream_);
        int next_id = 0;
        CUDA_CHECK(cudaMemcpyAsync(&next_id, d_next_tok_, sizeof(int), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        return next_id;
    }

    std::vector<float> copy_logits_fp32() {
        std::vector<half> h_logits(cfg_.vocab_size);
        CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), d_logits_, static_cast<size_t>(cfg_.vocab_size) * sizeof(half), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        std::vector<float> out(cfg_.vocab_size);
        for (int i = 0; i < cfg_.vocab_size; ++i) out[i] = __half2float(h_logits[i]);
        return out;
    }

    cudaStream_t stream() const { return stream_; }

private:
    Qwen3Config cfg_;
    int64_t decode_weight_bytes_;
    int max_prefill_ = 512;
    double load_ms_ = 0.0;

    cudaStream_t stream_ = nullptr;
    cublasHandle_t cublas_ = nullptr;

    half* embed_tokens_ = nullptr;
    half* final_norm_ = nullptr;
    half* lm_head_ = nullptr;
    std::vector<LayerWeights> layers_;
    std::vector<half*> k_caches_;
    std::vector<half*> v_caches_;

    int* d_toks_ = nullptr;
    int* d_next_tok_ = nullptr;
    half* d_x_ = nullptr;
    half* d_xb_ = nullptr;
    half* d_q_ = nullptr;
    half* d_k_ = nullptr;
    half* d_v_ = nullptr;
    half* d_attn_ = nullptr;
    half* d_gate_ = nullptr;
    half* d_up_ = nullptr;
    half* d_act_ = nullptr;
    half* d_logits_ = nullptr;
};

struct EngineHandle { Qwen3Engine* ptr; };

extern "C" EngineHandle* fq_create(const char* config_path, const char* safetensors_path, int max_seq_len) {
    Qwen3Config cfg;
    if (!load_qwen3_config(config_path, cfg)) {
        std::fprintf(stderr, "[flashqwen] failed to read config: %s\n", config_path);
        std::exit(EXIT_FAILURE);
    }
    cfg.max_seq_len = max_seq_len;
    auto* h = new EngineHandle();
    h->ptr = new Qwen3Engine(cfg, safetensors_path);
    return h;
}

extern "C" void fq_destroy(EngineHandle* h) {
    if (!h) return;
    delete h->ptr;
    delete h;
}

extern "C" double fq_load_ms(EngineHandle* h) { return h->ptr->load_ms(); }
extern "C" int64_t fq_decode_weight_bytes(EngineHandle* h) { return h->ptr->decode_weight_bytes(); }
extern "C" void fq_forward_prefill(EngineHandle* h, const int* token_ids, int n_tokens, int start_pos) {
    h->ptr->forward_prefill(token_ids, n_tokens, start_pos);
}
extern "C" void fq_forward_token(EngineHandle* h, int token_id, int pos, int use_cublas) {
    h->ptr->forward_token(token_id, pos, use_cublas != 0);
}
extern "C" int fq_greedy_next(EngineHandle* h) { return h->ptr->greedy_next_token(); }
extern "C" void fq_copy_logits_f32(EngineHandle* h, float* dst) {
    auto v = h->ptr->copy_logits_fp32();
    std::memcpy(dst, v.data(), v.size() * sizeof(float));
}
extern "C" void fq_sync(EngineHandle* h) { CUDA_CHECK(cudaStreamSynchronize(h->ptr->stream())); }

} // namespace flashqwen
