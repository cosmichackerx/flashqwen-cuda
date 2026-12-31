#include "config.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace flashqwen {
struct EngineHandle;
extern "C" EngineHandle* fq_create_v2(const char* config_path, const char* safetensors_path, int max_seq_len, int w4a16);
extern "C" void fq_destroy(EngineHandle* h);
extern "C" double fq_load_ms(EngineHandle* h);
extern "C" int64_t fq_decode_weight_bytes(EngineHandle* h);
extern "C" void fq_forward_prefill(EngineHandle* h, const int* token_ids, int n_tokens, int start_pos);
extern "C" void fq_forward_token(EngineHandle* h, int token_id, int pos, int use_cublas);
extern "C" int fq_greedy_next(EngineHandle* h);
extern "C" void fq_copy_logits_f32(EngineHandle* h, float* dst);
extern "C" void fq_sync(EngineHandle* h);
} // namespace flashqwen

static std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoi(tok));
    }
    return out;
}

int main(int argc, char** argv) {
    std::string model_dir;
    std::string prompt_ids_str = "151644,872,198,10844,12966,151645,198,151644,77091,198";
    int max_new_tokens = 64;
    int max_seq_len = 512;
    bool use_cublas = false;
    bool seq_prefill = false;
    std::string quant = "fp16"; // "fp16" or "w4a16"
    std::string dump_logits_path;
    std::string json_out_path;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--prompt-ids" && i + 1 < argc) prompt_ids_str = argv[++i];
        else if (a == "--max-new-tokens" && i + 1 < argc) max_new_tokens = std::stoi(argv[++i]);
        else if (a == "--max-seq-len" && i + 1 < argc) max_seq_len = std::stoi(argv[++i]);
        else if (a == "--quant" && i + 1 < argc) quant = argv[++i];
        else if (a == "--use-cublas") use_cublas = true;
        else if (a == "--seq-prefill") seq_prefill = true;
        else if (a == "--dump-logits" && i + 1 < argc) dump_logits_path = argv[++i];
        else if (a == "--json-out" && i + 1 < argc) json_out_path = argv[++i];
        else if (a == "--help") {
            std::printf("Usage: flashqwen --model-dir DIR [--quant fp16|w4a16] [--prompt-ids 1,2,3] [--max-new-tokens 64] [--max-seq-len 512] [--use-cublas] [--seq-prefill] [--dump-logits PATH] [--json-out PATH]\n");
            return 0;
        }
    }
    if (model_dir.empty()) { std::fprintf(stderr, "Error: --model-dir is required.\n"); return 1; }
    const bool w4a16 = (quant == "w4a16" || quant == "int4");
    const std::string cfg_path = model_dir + "/config.json";
    const std::string st_path = model_dir + "/model.safetensors";

    flashqwen::Qwen3Config cfg;
    if (!flashqwen::load_qwen3_config(cfg_path, cfg)) { std::fprintf(stderr, "Error: failed to read %s\n", cfg_path.c_str()); return 1; }
    auto prompt_ids = parse_csv_ints(prompt_ids_str);
    if (prompt_ids.empty()) { std::fprintf(stderr, "Error: empty --prompt-ids.\n"); return 1; }

    cudaDeviceProp prop {};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    auto* eng = flashqwen::fq_create_v2(cfg_path.c_str(), st_path.c_str(), max_seq_len, w4a16 ? 1 : 0);
    const double load_ms = flashqwen::fq_load_ms(eng);
    const int64_t weight_bytes = flashqwen::fq_decode_weight_bytes(eng);

    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    const double vram_used_mb = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);

    // One warmup forward pass for fair TTFT
    if (!seq_prefill && prompt_ids.size() > 1) {
        flashqwen::fq_forward_prefill(eng, prompt_ids.data(), static_cast<int>(prompt_ids.size()), 0);
        flashqwen::fq_sync(eng);
    }

    auto t_pf0 = std::chrono::steady_clock::now();
    int pos = 0;
    if (!seq_prefill && prompt_ids.size() > 1) {
        flashqwen::fq_forward_prefill(eng, prompt_ids.data(), static_cast<int>(prompt_ids.size()), 0);
        pos = static_cast<int>(prompt_ids.size());
    } else {
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            flashqwen::fq_forward_token(eng, prompt_ids[i], pos++, use_cublas ? 1 : 0);
        }
    }
    if (!dump_logits_path.empty()) {
        std::vector<float> logits(cfg.vocab_size);
        flashqwen::fq_copy_logits_f32(eng, logits.data());
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(logits.size() * sizeof(float)));
    }
    int next_tok = flashqwen::fq_greedy_next(eng);
    auto t_pf1 = std::chrono::steady_clock::now();
    const double ttft_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();

    std::vector<int> generated;
    generated.push_back(next_tok);

    auto t_dec0 = std::chrono::steady_clock::now();
    for (int step = 1; step < max_new_tokens && pos < max_seq_len; ++step) {
        flashqwen::fq_forward_token(eng, next_tok, pos++, use_cublas ? 1 : 0);
        next_tok = flashqwen::fq_greedy_next(eng);
        generated.push_back(next_tok);
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    const double decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    const int n_dec = static_cast<int>(generated.size()) - 1;
    const double tok_per_s = (n_dec > 0 && decode_ms > 0.0) ? (n_dec / (decode_ms / 1000.0)) : 0.0;
    const double achieved_gb_s = (tok_per_s * static_cast<double>(weight_bytes)) / 1e9;
    const std::string backend = w4a16 ? "fused_w4a16_int4_gemv" : (use_cublas ? "cublas_fp16" : "custom_half2_warp_gemv_fp16");

    std::printf("GPU: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    std::printf("Backend: %s | Weight bytes/step: %.1f MB | Load: %.1f ms | VRAM: %.1f MB\n",
                backend.c_str(), weight_bytes / (1024.0 * 1024.0), load_ms, vram_used_mb);
    std::printf("Prompt tokens: %zu | TTFT: %.2f ms\n", prompt_ids.size(), ttft_ms);
    std::printf("Decoded tokens: %d | Decode time: %.2f ms | Throughput: %.2f tok/s | Effective BW: %.1f GB/s\n",
                n_dec, decode_ms, tok_per_s, achieved_gb_s);

    if (!json_out_path.empty()) {
        std::ofstream ofs(json_out_path);
        ofs << "{\n"
            << "  \"gpu\": \"" << prop.name << "\",\n"
            << "  \"sm\": \"sm_" << prop.major << prop.minor << "\",\n"
            << "  \"backend\": \"" << backend << "\",\n"
            << "  \"quant\": \"" << (w4a16 ? "w4a16" : "fp16") << "\",\n"
            << "  \"prefill\": \"" << (seq_prefill ? "sequential" : "batched_cublas") << "\",\n"
            << "  \"weight_mb_per_step\": " << (weight_bytes / (1024.0 * 1024.0)) << ",\n"
            << "  \"load_ms\": " << load_ms << ",\n"
            << "  \"vram_used_mb\": " << vram_used_mb << ",\n"
            << "  \"prompt_tokens\": " << prompt_ids.size() << ",\n"
            << "  \"ttft_ms\": " << ttft_ms << ",\n"
            << "  \"decoded_tokens\": " << n_dec << ",\n"
            << "  \"decode_ms\": " << decode_ms << ",\n"
            << "  \"tok_per_s\": " << tok_per_s << ",\n"
            << "  \"effective_bw_gb_s\": " << achieved_gb_s << ",\n"
            << "  \"generated_ids\": [";
        for (size_t i = 0; i < generated.size(); ++i) ofs << (i ? ", " : "") << generated[i];
        ofs << "]\n}\n";
    }

    flashqwen::fq_destroy(eng);
    return 0;
}
