# Contributing to `flashqwen-cuda`

Thank you for your interest in contributing! This project targets clean, zero-dependency **C++20 + CUDA** inference for Qwen3-family models.

## Guidelines
1. **Zero Python at runtime:** Core library and CLI must compile cleanly with only CMake, a C++20 compiler, and CUDA Toolkit (`cudart` + `cublas`).
2. **Numerical parity first:** Every new or modified CUDA kernel must include a reference FP32 CPU check in `tests/test_kernels.cu` and pass `ctest --output-on-failure`.
3. **Measure, don't guess:** Performance PRs should include reproducible Tesla T4 (or target SM) numbers from `bench/run_cloud_bench.py` — reporting `tok/s`, `TTFT`, peak VRAM, achieved HBM `GB/s`, and logit cosine similarity vs PyTorch FP16.
4. **Target architectures:** Keep kernels compatible with `sm_75` (T4) through `sm_90` (H100). Avoid assuming native BF16 Tensor Cores on `sm_75`.
