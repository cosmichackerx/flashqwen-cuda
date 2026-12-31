#include "config.hpp"
#include "kernels.cuh"
#include "safetensors.hpp"

#include <algorithm>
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

struct WeightMat {
    half* fp16 = nullptr;       // Present in FP16 mode
    uint32_t* q4 = nullptr;     // Present in W4A16 mode
    half* scales = nullptr;     // Present in W4A16 mode
    int out_dim = 0;
    int in_dim = 0;

    void release() {
        if (fp16) { cudaFree(fp16); fp16 = nullptr; }
        if (q4) { cudaFree(q4); q4 = nullptr; }
        if (scales) { cudaFree(scales); scales = nullptr; }
    }
};

WeightMat upload_linear(const SafeTensorsFile& sf, const std::string& name, int out_dim, int in_dim, bool w4a16, cudaStream_t stream) {
    WeightMat wm;
    wm.out_dim = out_dim;
    wm.in_dim = in_dim;
    half* tmp = upload_as_fp16(sf, name, stream);
    if (!w4a16) {
        wm.fp16 = tmp;
        return wm;
    }
    const size_t q_words = static_cast<size_t>(out_dim) * (in_dim >> 3);
    const size_t n_scales = static_cast<size_t>(out_dim) * (in_dim / W4A16_GROUP_SIZE);
    CUDA_CHECK(cudaMalloc(&wm.q4, q_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&wm.scales, n_scales * sizeof(half)));
    launch_quantize_fp16_to_w4a16(tmp, wm.q4, wm.scales, out_dim, in_dim, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(tmp));
    return wm;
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
    WeightMat q_proj, k_proj, v_proj, o_proj;
    half* q_norm = nullptr;
    half* k_norm = nullptr;
    half* post_ln = nullptr;
    WeightMat gate_proj, up_proj, down_proj;
};

class Qwen3Engine {
public:
    Qwen3Engine(const Qwen3Config& cfg, const std::string& safetensors_path, bool w4a16)
        : cfg_(cfg), w4a16_(w4a16), decode_weight_bytes_(0) {
        CUDA_CHECK(cudaStreamCreate(&stream_));
        CUBLAS_CHECK(cublasCreate(&cublas_));
        CUBLAS_CHECK(cublasSetStream(cublas_, stream_));

        auto t0 = std::chrono::steady_clock::now();
        SafeTensorsFile sf(safetensors_path);

        const int h = cfg_.hidden_size;
        const int qd = cfg_.q_dim();
        const int kvd = cfg_.kv_dim();
        const int inter = cfg_.intermediate_size;

        embed_tokens_ = upload_as_fp16(sf, "model.embed_tokens.weight", stream_);
        final_norm_ = upload_as_fp16(sf, "model.norm.weight", stream_);
        if (w4a16_) {
            const std::string head_name = (!cfg_.tie_word_embeddings && sf.has("lm_head.weight"))
                ? "lm_head.weight" : "model.embed_tokens.weight";
            lm_head_ = upload_linear(sf, head_name, cfg_.vocab_size, h, true, stream_);
        } else {
            lm_head_.out_dim = cfg_.vocab_size;
            lm_head_.in_dim = h;
            lm_head_.fp16 = (!cfg_.tie_word_embeddings && sf.has("lm_head.weight"))
                ? upload_as_fp16(sf, "lm_head.weight", stream_) : embed_tokens_;
        }

        layers_.resize(cfg_.num_hidden_layers);
        for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
            const std::string p = "model.layers." + std::to_string(i) + ".";
            LayerWeights& lw = layers_[i];
            lw.input_ln  = upload_as_fp16(sf, p + "input_layernorm.weight", stream_);
            lw.q_proj    = upload_linear(sf, p + "self_attn.q_proj.weight", qd, h, w4a16_, stream_);
            lw.k_proj    = upload_linear(sf, p + "self_attn.k_proj.weight", kvd, h, w4a16_, stream_);
            lw.v_proj    = upload_linear(sf, p + "self_attn.v_proj.weight", kvd, h, w4a16_, stream_);
            lw.o_proj    = upload_linear(sf, p + "self_attn.o_proj.weight", h, qd, w4a16_, stream_);
            lw.q_norm    = upload_as_fp16(sf, p + "self_attn.q_norm.weight", stream_);
            lw.k_norm    = upload_as_fp16(sf, p + "self_attn.k_norm.weight", stream_);
            lw.post_ln   = upload_as_fp16(sf, p + "post_attention_layernorm.weight", stream_);
            lw.gate_proj = upload_linear(sf, p + "mlp.gate_proj.weight", inter, h, w4a16_, stream_);
            lw.up_proj   = upload_linear(sf, p + "mlp.up_proj.weight", inter, h, w4a16_, stream_);
            lw.down_proj = upload_linear(sf, p + "mlp.down_proj.weight", h, inter, w4a16_, stream_);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_));

        // Exact weight bytes streamed from HBM per M=1 decode step
        auto mat_bytes = [&](int o, int i) -> int64_t {
            if (!w4a16_) return static_cast<int64_t>(o) * i * sizeof(half);
            return static_cast<int64_t>(o) * (i >> 3) * sizeof(uint32_t)
                 + static_cast<int64_t>(o) * (i / W4A16_GROUP_SIZE) * sizeof(half);
        };
        const int64_t per_layer = mat_bytes(qd, h) + 2 * mat_bytes(kvd, h) + mat_bytes(h, qd) + 3 * mat_bytes(inter, h);
        decode_weight_bytes_ = per_layer * cfg_.num_hidden_layers + mat_bytes(cfg_.vocab_size, h);

        // Allocate compact reusable dequant scratch buffer for W4A16 batched prefill (max layer matrix = 24 MB!)
        if (w4a16_) {
            const size_t max_layer_elems = std::max({
                static_cast<size_t>(qd) * h,
                static_cast<size_t>(inter) * h,
                static_cast<size_t>(h) * inter,
            });
            CUDA_CHECK(cudaMalloc(&d_dequant_scratch_, max_layer_elems * sizeof(half)));
        }

        // Allocate KV cache
        const size_t kv_layer_elems = static_cast<size_t>(cfg_.max_seq_len) * kvd;
        k_caches_.resize(cfg_.num_hidden_layers, nullptr);
        v_caches_.resize(cfg_.num_hidden_layers, nullptr);
        for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
            CUDA_CHECK(cudaMalloc(&k_caches_[i], kv_layer_elems * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&v_caches_[i], kv_layer_elems * sizeof(half)));
        }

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
            cudaFree(lw.input_ln); lw.q_proj.release(); lw.k_proj.release(); lw.v_proj.release();
            lw.o_proj.release(); cudaFree(lw.q_norm); cudaFree(lw.k_norm); cudaFree(lw.post_ln);
            lw.gate_proj.release(); lw.up_proj.release(); lw.down_proj.release();
        }
        if (lm_head_.fp16 && lm_head_.fp16 != embed_tokens_) cudaFree(lm_head_.fp16);
        if (lm_head_.q4) cudaFree(lm_head_.q4);
        if (lm_head_.scales) cudaFree(lm_head_.scales);
        if (d_dequant_scratch_) cudaFree(d_dequant_scratch_);
        cudaFree(embed_tokens_); cudaFree(final_norm_);
        cudaFree(d_toks_); cudaFree(d_next_tok_); cudaFree(d_x_); cudaFree(d_xb_);
        cudaFree(d_q_); cudaFree(d_k_); cudaFree(d_v_); cudaFree(d_attn_);
        cudaFree(d_gate_); cudaFree(d_up_); cudaFree(d_act_); cudaFree(d_logits_);
        cublasDestroy(cublas_);
        cudaStreamDestroy(stream_);
    }

    double load_ms() const { return load_ms_; }
    int64_t decode_weight_bytes() const { return decode_weight_bytes_; }

    void matvec(const WeightMat& wm, const half* x, half* y, bool use_cublas) {
        if (w4a16_) {
            launch_gemv_w4a16(wm.q4, wm.scales, x, y, wm.out_dim, wm.in_dim, stream_);
        } else if (use_cublas) {
            const float alpha = 1.0f, beta = 0.0f;
            CUBLAS_CHECK(cublasGemmEx(
                cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                wm.out_dim, 1, wm.in_dim,
                &alpha, wm.fp16, CUDA_R_16F, wm.in_dim,
                x, CUDA_R_16F, wm.in_dim,
                &beta, y, CUDA_R_16F, wm.out_dim,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
            ));
        } else {
            launch_gemv_fp16_warp(wm.fp16, x, y, wm.out_dim, wm.in_dim, stream_);
        }
    }

    void matmul_prefill(const WeightMat& wm, const half* X, half* Y, int T) {
        const half* W = wm.fp16;
        if (w4a16_) {
            launch_dequantize_w4a16_to_fp16(wm.q4, wm.scales, d_dequant_scratch_, wm.out_dim, wm.in_dim, stream_);
            W = d_dequant_scratch_;
        }
        const float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(
            cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
            wm.out_dim, T, wm.in_dim,
            &alpha, W, CUDA_R_16F, wm.in_dim,
            X, CUDA_R_16F, wm.in_dim,
            &beta, Y, CUDA_R_16F, wm.out_dim,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
        ));
    }

    void forward_prefill(const int* token_ids, int n_tokens, int start_pos) {
        CUDA_CHECK(cudaMemcpyAsync(d_toks_, token_ids, static_cast<size_t>(n_tokens) * sizeof(int), cudaMemcpyHostToDevice, stream_));
        launch_embedding_lookup(embed_tokens_, d_toks_, d_x_, n_tokens, cfg_.hidden_size, stream_);

        const int h = cfg_.hidden_size;
        const int inter = cfg_.intermediate_size;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));

        for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
            const LayerWeights& lw = layers_[i];
            launch_rmsnorm(d_x_, lw.input_ln, d_xb_, n_tokens, h, cfg_.rms_norm_eps, stream_);
            matmul_prefill(lw.q_proj, d_xb_, d_q_, n_tokens);
            matmul_prefill(lw.k_proj, d_xb_, d_k_, n_tokens);
            matmul_prefill(lw.v_proj, d_xb_, d_v_, n_tokens);

            launch_qk_rmsnorm_rope_batched_inplace(d_q_, lw.q_norm, n_tokens, cfg_.num_attention_heads, cfg_.head_dim, start_pos, cfg_.rms_norm_eps, cfg_.rope_theta, stream_);
            launch_qk_rmsnorm_rope_batched_inplace(d_k_, lw.k_norm, n_tokens, cfg_.num_key_value_heads, cfg_.head_dim, start_pos, cfg_.rms_norm_eps, cfg_.rope_theta, stream_);

            launch_gqa_prefill_attention(
                d_q_, d_k_, d_v_, k_caches_[i], v_caches_[i], d_attn_,
                n_tokens, cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim,
                start_pos, attn_scale, stream_
            );

            matmul_prefill(lw.o_proj, d_attn_, d_xb_, n_tokens);
            launch_residual_add_inplace(d_x_, d_xb_, static_cast<int64_t>(n_tokens) * h, stream_);

            launch_rmsnorm(d_x_, lw.post_ln, d_xb_, n_tokens, h, cfg_.rms_norm_eps, stream_);
            matmul_prefill(lw.gate_proj, d_xb_, d_gate_, n_tokens);
            matmul_prefill(lw.up_proj, d_xb_, d_up_, n_tokens);
            launch_swiglu(d_gate_, d_up_, d_act_, static_cast<int64_t>(n_tokens) * inter, stream_);
            matmul_prefill(lw.down_proj, d_act_, d_xb_, n_tokens);
            launch_residual_add_inplace(d_x_, d_xb_, static_cast<int64_t>(n_tokens) * h, stream_);
        }

        const half* last_x = d_x_ + static_cast<int64_t>(n_tokens - 1) * h;
        launch_rmsnorm(last_x, final_norm_, d_xb_, 1, h, cfg_.rms_norm_eps, stream_);
        matvec(lm_head_, d_xb_, d_logits_, false); // Uses fused W4A16 GEMV (avoids 622 MB lm_head scratch!)
    }

    void forward_token(int token_id, int pos, bool use_cublas) {
        CUDA_CHECK(cudaMemcpyAsync(d_toks_, &token_id, sizeof(int), cudaMemcpyHostToDevice, stream_));
        launch_embedding_lookup(embed_tokens_, d_toks_, d_x_, 1, cfg_.hidden_size, stream_);

        const int h = cfg_.hidden_size;
        const int inter = cfg_.intermediate_size;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));

        for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
            const LayerWeights& lw = layers_[i];
            launch_rmsnorm(d_x_, lw.input_ln, d_xb_, 1, h, cfg_.rms_norm_eps, stream_);
            matvec(lw.q_proj, d_xb_, d_q_, use_cublas);
            matvec(lw.k_proj, d_xb_, d_k_, use_cublas);
            matvec(lw.v_proj, d_xb_, d_v_, use_cublas);

            launch_qk_rmsnorm_rope_inplace(d_q_, lw.q_norm, cfg_.num_attention_heads, cfg_.head_dim, pos, cfg_.rms_norm_eps, cfg_.rope_theta, stream_);
            launch_qk_rmsnorm_rope_inplace(d_k_, lw.k_norm, cfg_.num_key_value_heads, cfg_.head_dim, pos, cfg_.rms_norm_eps, cfg_.rope_theta, stream_);

            launch_gqa_decode_attention(
                d_q_, d_k_, d_v_, k_caches_[i], v_caches_[i], d_attn_,
                cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim,
                pos, attn_scale, stream_
            );

            matvec(lw.o_proj, d_attn_, d_xb_, use_cublas);
            launch_residual_add_inplace(d_x_, d_xb_, h, stream_);

            launch_rmsnorm(d_x_, lw.post_ln, d_xb_, 1, h, cfg_.rms_norm_eps, stream_);
            matvec(lw.gate_proj, d_xb_, d_gate_, use_cublas);
            matvec(lw.up_proj, d_xb_, d_up_, use_cublas);
            launch_swiglu(d_gate_, d_up_, d_act_, inter, stream_);
            matvec(lw.down_proj, d_act_, d_xb_, use_cublas);
            launch_residual_add_inplace(d_x_, d_xb_, h, stream_);
        }

        launch_rmsnorm(d_x_, final_norm_, d_xb_, 1, h, cfg_.rms_norm_eps, stream_);
        matvec(lm_head_, d_xb_, d_logits_, use_cublas);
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
    bool w4a16_ = false;
    int64_t decode_weight_bytes_;
    int max_prefill_ = 512;
    double load_ms_ = 0.0;

    cudaStream_t stream_ = nullptr;
    cublasHandle_t cublas_ = nullptr;

    half* embed_tokens_ = nullptr;
    half* final_norm_ = nullptr;
    WeightMat lm_head_;
    half* d_dequant_scratch_ = nullptr;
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

extern "C" EngineHandle* fq_create_v2(const char* config_path, const char* safetensors_path, int max_seq_len, int w4a16) {
    Qwen3Config cfg;
    if (!load_qwen3_config(config_path, cfg)) {
        std::fprintf(stderr, "[flashqwen] failed to read config: %s\n", config_path);
        std::exit(EXIT_FAILURE);
    }
    cfg.max_seq_len = max_seq_len;
    auto* h = new EngineHandle();
    h->ptr = new Qwen3Engine(cfg, safetensors_path, w4a16 != 0);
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
