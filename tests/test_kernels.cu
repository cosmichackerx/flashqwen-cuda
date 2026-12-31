#include "config.hpp"
#include "kernels.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace flashqwen;

static float max_abs_diff(const std::vector<half>& gpu_h, const std::vector<float>& ref) {
    float md = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) md = std::fmax(md, std::fabs(__half2float(gpu_h[i]) - ref[i]));
    return md;
}

static bool test_rmsnorm() {
    const int dim = 2048;
    const float eps = 1e-6f;
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> ref(dim);
    std::vector<half> hxh(dim), hwh(dim), ho(dim);
    float sum_sq = 0.0f;
    for (int i = 0; i < dim; ++i) {
        hxh[i] = __float2half_rn(dist(rng)); hwh[i] = __float2half_rn(0.5f + 0.5f * dist(rng));
        sum_sq += __half2float(hxh[i]) * __half2float(hxh[i]);
    }
    float inv = 1.0f / std::sqrt(sum_sq / dim + eps);
    for (int i = 0; i < dim; ++i) ref[i] = __half2float(hxh[i]) * inv * __half2float(hwh[i]);
    half *dx, *dw, *dout;
    CUDA_CHECK(cudaMalloc(&dx, dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dw, dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dout, dim * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(dx, hxh.data(), dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dw, hwh.data(), dim * sizeof(half), cudaMemcpyHostToDevice));
    launch_rmsnorm(dx, dw, dout, 1, dim, eps);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(ho.data(), dout, dim * sizeof(half), cudaMemcpyDeviceToHost));
    cudaFree(dx); cudaFree(dw); cudaFree(dout);
    float err = max_abs_diff(ho, ref);
    std::printf("[test_rmsnorm]        max_abs_err=%.6f -> %s\n", err, err < 1e-2f ? "PASS" : "FAIL");
    return err < 1e-2f;
}

static bool test_qk_rmsnorm_rope() {
    const int n_tokens = 3, n_heads = 4, head_dim = 128, start_pos = 5;
    const float eps = 1e-6f, theta = 1000000.0f;
    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<half> hx(n_tokens * n_heads * head_dim), hw(head_dim), ho(hx.size());
    std::vector<float> ref(hx.size());
    for (auto& v : hx) v = __float2half_rn(dist(rng));
    for (auto& v : hw) v = __float2half_rn(0.8f + 0.2f * dist(rng));
    for (int t = 0; t < n_tokens; ++t) {
        int pos = start_pos + t;
        for (int h = 0; h < n_heads; ++h) {
            size_t base = (static_cast<size_t>(t) * n_heads + h) * head_dim;
            float ss = 0.0f;
            for (int d = 0; d < head_dim; ++d) { float x = __half2float(hx[base + d]); ss += x * x; }
            float inv = 1.0f / std::sqrt(ss / head_dim + eps);
            std::vector<float> norm(head_dim);
            for (int d = 0; d < head_dim; ++d) norm[d] = __half2float(hx[base + d]) * inv * __half2float(hw[d]);
            int hd = head_dim / 2;
            for (int d = 0; d < hd; ++d) {
                float ang = pos / std::pow(theta, static_cast<float>(2 * d) / head_dim);
                float cs = std::cos(ang), sn = std::sin(ang);
                ref[base + d] = norm[d] * cs - norm[d + hd] * sn;
                ref[base + d + hd] = norm[d + hd] * cs + norm[d] * sn;
            }
        }
    }
    half *dx, *dw;
    CUDA_CHECK(cudaMalloc(&dx, hx.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dw, hw.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size() * sizeof(half), cudaMemcpyHostToDevice));
    launch_qk_rmsnorm_rope_batched_inplace(dx, dw, n_tokens, n_heads, head_dim, start_pos, eps, theta);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(ho.data(), dx, ho.size() * sizeof(half), cudaMemcpyDeviceToHost));
    cudaFree(dx); cudaFree(dw);
    float err = max_abs_diff(ho, ref);
    std::printf("[test_qk_norm_rope]   max_abs_err=%.6f -> %s\n", err, err < 1e-2f ? "PASS" : "FAIL");
    return err < 1e-2f;
}

static bool test_gemv_fp16() {
    const int out_dim = 512, in_dim = 2048;
    std::mt19937 rng(123);
    std::normal_distribution<float> dist(0.0f, 0.05f);
    std::vector<half> hW(out_dim * in_dim), hx(in_dim), hy(out_dim);
    std::vector<float> ref(out_dim, 0.0f);
    for (auto& v : hW) v = __float2half_rn(dist(rng));
    for (auto& v : hx) v = __float2half_rn(dist(rng));
    for (int r = 0; r < out_dim; ++r) {
        float acc = 0.0f;
        for (int k = 0; k < in_dim; ++k) acc += __half2float(hW[r * in_dim + k]) * __half2float(hx[k]);
        ref[r] = acc;
    }
    half *dW, *dx, *dy;
    CUDA_CHECK(cudaMalloc(&dW, hW.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dx, hx.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dy, hy.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(dW, hW.data(), hW.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(half), cudaMemcpyHostToDevice));
    launch_gemv_fp16_warp(dW, dx, dy, out_dim, in_dim);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hy.data(), dy, hy.size() * sizeof(half), cudaMemcpyDeviceToHost));
    cudaFree(dW); cudaFree(dx); cudaFree(dy);
    float err = max_abs_diff(hy, ref);
    std::printf("[test_gemv_half2]     max_abs_err=%.6f -> %s\n", err, err < 1e-2f ? "PASS" : "FAIL");
    return err < 1e-2f;
}

static bool test_w4a16_roundtrip_and_gemv() {
    const int out_dim = 256, in_dim = 2048;
    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0f, 0.05f);
    std::vector<half> hW(out_dim * in_dim), hW_dq(out_dim * in_dim), hx(in_dim), hy_q4(out_dim);
    for (auto& v : hW) v = __float2half_rn(dist(rng));
    for (auto& v : hx) v = __float2half_rn(dist(rng));

    half *dW, *dW_dq, *dscales, *dx, *dy;
    uint32_t* dq;
    size_t n_words = static_cast<size_t>(out_dim) * (in_dim / 8);
    size_t n_scales = static_cast<size_t>(out_dim) * (in_dim / W4A16_GROUP_SIZE);
    CUDA_CHECK(cudaMalloc(&dW, hW.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dW_dq, hW.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dq, n_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&dscales, n_scales * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dx, hx.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dy, hy_q4.size() * sizeof(half)));

    CUDA_CHECK(cudaMemcpy(dW, hW.data(), hW.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(half), cudaMemcpyHostToDevice));

    launch_quantize_fp16_to_w4a16(dW, dq, dscales, out_dim, in_dim);
    launch_dequantize_w4a16_to_fp16(dq, dscales, dW_dq, out_dim, in_dim);
    launch_gemv_w4a16(dq, dscales, dx, dy, out_dim, in_dim);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(hW_dq.data(), dW_dq, hW.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hy_q4.data(), dy, hy_q4.size() * sizeof(half), cudaMemcpyDeviceToHost));
    cudaFree(dW); cudaFree(dW_dq); cudaFree(dq); cudaFree(dscales); cudaFree(dx); cudaFree(dy);

    // 1) Check dequantized W4A16 weight cosine similarity vs FP16
    double dot = 0, n1 = 0, n2 = 0;
    for (size_t i = 0; i < hW.size(); ++i) {
        double a = __half2float(hW[i]), b = __half2float(hW_dq[i]);
        dot += a * b; n1 += a * a; n2 += b * b;
    }
    double w_cos = dot / (std::sqrt(n1) * std::sqrt(n2));
    // 2) Check fused W4A16 GEMV matches exact CPU matvec on dequantized weights!
    std::vector<float> ref_dq(out_dim, 0.0f);
    for (int r = 0; r < out_dim; ++r) {
        float acc = 0.0f;
        for (int k = 0; k < in_dim; ++k) acc += __half2float(hW_dq[r * in_dim + k]) * __half2float(hx[k]);
        ref_dq[r] = acc;
    }
    float gemv_err = max_abs_diff(hy_q4, ref_dq);
    bool ok = (w_cos > 0.99) && (gemv_err < 1e-2f);
    std::printf("[test_w4a16_qdq]     weight_cos=%.6f -> %s\n", w_cos, w_cos > 0.99 ? "PASS" : "FAIL");
    std::printf("[test_gemv_w4a16]    max_abs_err=%.6f -> %s\n", gemv_err, gemv_err < 1e-2f ? "PASS" : "FAIL");
    return ok;
}

static bool test_gqa_prefill() {
    const int n_tokens = 4, n_q = 4, n_kv = 2, hd = 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::mt19937 rng(55);
    std::normal_distribution<float> dist(0.0f, 0.25f);
    std::vector<half> hq(n_tokens * n_q * hd), hk(n_tokens * n_kv * hd), hv(n_tokens * n_kv * hd), ho(hq.size());
    for (auto& v : hq) v = __float2half_rn(dist(rng));
    for (auto& v : hk) v = __float2half_rn(dist(rng));
    for (auto& v : hv) v = __float2half_rn(dist(rng));
    std::vector<float> ref(hq.size(), 0.0f);
    int gqa = n_q / n_kv;
    for (int t = 0; t < n_tokens; ++t) {
        for (int qh = 0; qh < n_q; ++qh) {
            int kvh = qh / gqa;
            std::vector<float> scores(t + 1);
            float m = -1e30f;
            for (int s = 0; s <= t; ++s) {
                float dot = 0.0f;
                for (int d = 0; d < hd; ++d) dot += __half2float(hq[(t * n_q + qh) * hd + d]) * scale * __half2float(hk[(s * n_kv + kvh) * hd + d]);
                scores[s] = dot; m = std::fmax(m, dot);
            }
            float l = 0.0f;
            for (int s = 0; s <= t; ++s) { scores[s] = std::exp(scores[s] - m); l += scores[s]; }
            for (int d = 0; d < hd; ++d) {
                float acc = 0.0f;
                for (int s = 0; s <= t; ++s) acc += (scores[s] / l) * __half2float(hv[(s * n_kv + kvh) * hd + d]);
                ref[(t * n_q + qh) * hd + d] = acc;
            }
        }
    }
    half *dq, *dk, *dv, *dkc, *dvc, *dout;
    CUDA_CHECK(cudaMalloc(&dq, hq.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dk, hk.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dv, hv.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dkc, 8 * n_kv * hd * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dvc, 8 * n_kv * hd * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dout, hq.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dk, hk.data(), hk.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dv, hv.data(), hv.size() * sizeof(half), cudaMemcpyHostToDevice));
    launch_gqa_prefill_attention(dq, dk, dv, dkc, dvc, dout, n_tokens, n_q, n_kv, hd, 0, scale);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(ho.data(), dout, ho.size() * sizeof(half), cudaMemcpyDeviceToHost));
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dkc); cudaFree(dvc); cudaFree(dout);
    float err = max_abs_diff(ho, ref);
    std::printf("[test_gqa_prefill]    max_abs_err=%.6f -> %s\n", err, err < 1e-2f ? "PASS" : "FAIL");
    return err < 1e-2f;
}

static bool test_swiglu_and_argmax() {
    const int n = 4096;
    std::mt19937 rng(99);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<half> hg(n), hu(n), ho(n);
    std::vector<float> ref(n);
    int exp_argmax = 0;
    float exp_max = -1e30f;
    for (int i = 0; i < n; ++i) {
        hg[i] = __float2half_rn(dist(rng));
        hu[i] = __float2half_rn(dist(rng));
        float g = __half2float(hg[i]);
        ref[i] = (g / (1.0f + std::exp(-g))) * __half2float(hu[i]);
        float rv = __half2float(__float2half_rn(ref[i]));
        if (rv > exp_max) { exp_max = rv; exp_argmax = i; }
    }
    half *dg, *du, *dout;
    int* d_idx;
    CUDA_CHECK(cudaMalloc(&dg, n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&du, n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dout, n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_idx, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(dg, hg.data(), n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(du, hu.data(), n * sizeof(half), cudaMemcpyHostToDevice));
    launch_swiglu(dg, du, dout, n);
    launch_argmax_fp16(dout, d_idx, n);
    CUDA_CHECK(cudaDeviceSynchronize());
    int got_idx = -1;
    CUDA_CHECK(cudaMemcpy(ho.data(), dout, n * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&got_idx, d_idx, sizeof(int), cudaMemcpyDeviceToHost));
    cudaFree(dg); cudaFree(du); cudaFree(dout); cudaFree(d_idx);
    float err = max_abs_diff(ho, ref);
    bool ok = (err < 1e-2f) && (got_idx == exp_argmax);
    std::printf("[test_swiglu]         max_abs_err=%.6f -> %s\n", err, err < 1e-2f ? "PASS" : "FAIL");
    std::printf("[test_argmax]         got=%d exp=%d -> %s\n", got_idx, exp_argmax, got_idx == exp_argmax ? "PASS" : "FAIL");
    return ok;
}

int main() {
    bool all_ok = true;
    all_ok &= test_rmsnorm();
    all_ok &= test_qk_rmsnorm_rope();
    all_ok &= test_gemv_fp16();
    all_ok &= test_w4a16_roundtrip_and_gemv();
    all_ok &= test_gqa_prefill();
    all_ok &= test_swiglu_and_argmax();
    std::printf("\nSummary: %s\n", all_ok ? "ALL KERNEL TESTS PASSED" : "SOME TESTS FAILED");
    return all_ok ? 0 : 1;
}
