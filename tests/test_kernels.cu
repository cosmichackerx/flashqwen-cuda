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
    for (size_t i = 0; i < ref.size(); ++i) {
        md = std::fmax(md, std::fabs(__half2float(gpu_h[i]) - ref[i]));
    }
    return md;
}

static bool test_rmsnorm() {
    const int dim = 2048;
    const float eps = 1e-6f;
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> hx(dim), hw(dim), ref(dim);
    std::vector<half> hxh(dim), hwh(dim), ho(dim);
    float sum_sq = 0.0f;
    for (int i = 0; i < dim; ++i) {
        hx[i] = dist(rng); hw[i] = 0.5f + 0.5f * dist(rng);
        hxh[i] = __float2half_rn(hx[i]); hwh[i] = __float2half_rn(hw[i]);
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
    std::printf("[test_rmsnorm]       max_abs_err=%.6f -> %s\n", err, err < 1e-2f ? "PASS" : "FAIL");
    return err < 1e-2f;
}

static bool test_qk_rmsnorm_rope() {
    const int n_heads = 4, head_dim = 128, pos = 7;
    const float eps = 1e-6f, theta = 1000000.0f;
    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<half> hx(n_heads * head_dim), hw(head_dim), ho(n_heads * head_dim);
    std::vector<float> ref(n_heads * head_dim);
    for (auto& v : hx) v = __float2half_rn(dist(rng));
    for (auto& v : hw) v = __float2half_rn(0.8f + 0.2f * dist(rng));

    for (int h = 0; h < n_heads; ++h) {
        float ss = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            float x = __half2float(hx[h * head_dim + d]);
            ss += x * x;
        }
        float inv = 1.0f / std::sqrt(ss / head_dim + eps);
        std::vector<float> norm(head_dim);
        for (int d = 0; d < head_dim; ++d) {
            norm[d] = __half2float(hx[h * head_dim + d]) * inv * __half2float(hw[d]);
        }
        int hd = head_dim / 2;
        for (int d = 0; d < hd; ++d) {
            float ang = pos / std::pow(theta, static_cast<float>(2 * d) / head_dim);
            float cs = std::cos(ang), sn = std::sin(ang);
            ref[h * head_dim + d]      = norm[d] * cs - norm[d + hd] * sn;
            ref[h * head_dim + d + hd] = norm[d + hd] * cs + norm[d] * sn;
        }
    }

    half *dx, *dw;
    CUDA_CHECK(cudaMalloc(&dx, hx.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dw, hw.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size() * sizeof(half), cudaMemcpyHostToDevice));
    launch_qk_rmsnorm_rope_inplace(dx, dw, n_heads, head_dim, pos, eps, theta);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(ho.data(), dx, ho.size() * sizeof(half), cudaMemcpyDeviceToHost));
    cudaFree(dx); cudaFree(dw);

    float err = max_abs_diff(ho, ref);
    std::printf("[test_qk_norm_rope]  max_abs_err=%.6f -> %s\n", err, err < 1e-2f ? "PASS" : "FAIL");
    return err < 1e-2f;
}

static bool test_gemv_warp() {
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
    std::printf("[test_gemv_warp]     max_abs_err=%.6f -> %s\n", err, err < 1e-2f ? "PASS" : "FAIL");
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
    std::printf("[test_swiglu]        max_abs_err=%.6f -> %s\n", err, err < 1e-2f ? "PASS" : "FAIL");
    std::printf("[test_argmax]        got=%d exp=%d -> %s\n", got_idx, exp_argmax, got_idx == exp_argmax ? "PASS" : "FAIL");
    return ok;
}

int main() {
    bool all_ok = true;
    all_ok &= test_rmsnorm();
    all_ok &= test_qk_rmsnorm_rope();
    all_ok &= test_gemv_warp();
    all_ok &= test_swiglu_and_argmax();
    std::printf("\nSummary: %s\n", all_ok ? "ALL KERNEL TESTS PASSED" : "SOME TESTS FAILED");
    return all_ok ? 0 : 1;
}
