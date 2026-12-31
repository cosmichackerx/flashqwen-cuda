---
license: mit
library_name: cuda
pipeline_tag: text-generation
tags:
  - cuda
  - cpp
  - c++20
  - inference-engine
  - gpu-kernels
  - qwen3
  - safetensors
  - zero-python
  - cublas
  - gemv
  - gqa
  - rope
  - swiglu
  - benchmark
  - nvidia-t4
  - systems-engineering
---

# FlashQwen-CUDA (`cosmichackerx/flashqwen-cuda`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CI](https://github.com/cosmichackerx/flashqwen-cuda/actions/workflows/ci.yml/badge.svg)](https://github.com/cosmichackerx/flashqwen-cuda/actions/workflows/ci.yml)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C.svg?logo=cplusplus&logoColor=white)](CMakeLists.txt)
[![CUDA](https://img.shields.io/badge/CUDA-sm__75%2B-76B900.svg?logo=nvidia&logoColor=white)](src/kernels.cu)
[![Zero Python Runtime](https://img.shields.io/badge/Runtime-Zero%20Python-black.svg)](#architecture)
[![GitHub](https://img.shields.io/badge/GitHub-flashqwen--cuda-181717.svg?logo=github)](https://github.com/cosmichackerx/flashqwen-cuda)

A minimal, **zero-Python, zero-PyTorch C++20 + custom CUDA inference engine** for **Qwen3** models (`safetensors` direct `mmap` loading, `BF16 -> FP16` GPU conversion, fused QK-RMSNorm + NeoX RoPE, fused SwiGLU, single-pass causal GQA KV-cache attention, vectorized `half2` warp-reduced GEMV, and on-device greedy argmax).

Built from first principles to run **bare-metal GPU inference** on NVIDIA **T4 (`sm_75`)** through **H100 (`sm_90`)** with full numerical parity tests against FP32 CPU references and live PyTorch `transformers`.

> **Tested directly on:** [`cosmichackerx/qwen3-1.7b-codereason`](https://huggingface.co/cosmichackerx/qwen3-1.7b-codereason) (28 layers, GQA 16Q/8KV, `head_dim=128`, QK-Norm, `vocab=151,936`).

## Architecture

```mermaid
flowchart LR
    A["HF model.safetensors (BF16/FP16)"] --> B["Zero-Copy POSIX mmap Loader (include/safetensors.hpp)"]
    B --> C["GPU BF16->FP16 Conversion (sm_75 native)"]
    C --> D["28x Qwen3 Transformer Layer"]
    D --> E["RMSNorm + Vectorized half2 Warp-GEMV / cuBLAS"]
    E --> F["Fused QK-RMSNorm + NeoX RoPE"]
    F --> G["Fused Single-Pass GQA Decode Attention (KV Cache)"]
    G --> H["Fused SwiGLU MLP + Residual Add"]
    H --> I["On-Device Greedy Argmax -> Next Token ID"]
```

## Custom CUDA Kernels (`src/kernels.cu`)

| Kernel | Purpose | Key Optimization |
|---|---|---|
| `bf16_to_fp16_kernel` | Convert HF `bfloat16` weights on GPU | Enables native `sm_75` FP16 math (T4 lacks native BF16 Tensor Cores) |
| `gemv_fp16_warp_kernel` | `M=1` autoregressive decode matvec | Vectorized `half2` loads, 4 warps/block, `__shfl_down_sync` reduction |
| `qk_rmsnorm_rope_kernel` | Qwen3 per-head QK-Norm + NeoX RoPE | Fuses norm & rotation in shared memory (cuts launches 2× per layer) |
| `gqa_decode_attention_kernel` | Single-pass causal GQA attention | Online FP32 softmax over KV cache, zero intermediate score HBM round-trip |
| `rmsnorm_kernel` | Input / post-attn / final RMSNorm | Block-wide warp-shuffle reduction in FP32 |
| `swiglu_kernel` | `silu(gate) * up` MLP activation | Fused single-pass memory-bound kernel |
| `argmax_fp16_kernel` | Greedy token selection | On-device reduction avoids copying `304 KB` logits to host each step |

## Measured Benchmarks (NVIDIA Tesla T4, `sm_75`)

<!-- BENCHMARKS_START -->
> Measured on **NVIDIA Tesla T4 (`sm_75`, 320 GB/s peak HBM)** running [`cosmichackerx/qwen3-1.7b-codereason`](https://huggingface.co/cosmichackerx/qwen3-1.7b-codereason) (`25` prompt tokens, `64` greedy output tokens, `max_seq_len=512`, raw JSON in [`benchmarks/t4_results.json`](benchmarks/t4_results.json)). Compiled with `nvcc 13.0`, `CMake 4.5.2`, `GCC 13.3` (**zero C++/CUDA source warnings**).

| Engine / Backend | **TTFT (`25` tok)** | **Decode (`tok/s`)** | Speedup vs PyTorch | Load (`ms`) | Effective HBM BW | Cos Sim | Parity | Size |
|---|---:|---:|---:|---:|---:|---:|:---:|---:|
| PyTorch + HF `transformers` (FP16) | `83.76 ms` | `21.66` | `1.00×` | `13,404.2` | — | ref | ref | multi-GB Python |
| `flashqwen v1.0` *(seq prefill + `half2` GEMV)* | `374.08 ms` | **`61.83`** | **`3.00×`** *(vs 20.60)* | `1,142.8` | **`212.8 GB/s` (`66.5%`)** | `0.999994` | `64 / 64` | **`322.8 KB`** |
| `flashqwen v1.1 --use-cublas` *(batched prefill)* | **`21.99 ms` (`3.81×`)** | `57.13` | `2.64×` | **`1,096.7` (`12.2×`)** | `196.6 GB/s` (`61.4%`) | **`0.999996`** | **`64 / 64`** | `345.1 KB` |
| **`flashqwen v1.1` *(batched prefill + `vec8`/`uint4`)*** | **`25.44 ms` (`3.29×`)** | **`60.36`** | **`2.79×`** | `4,114.5`\* | **`207.7 GB/s` (`64.9%`)** | **`0.999996`** | **`64 / 64`** | **`345.1 KB`** |

- **v1.1 Wins Every Latency & Throughput Column vs PyTorch FP16:**
  - **TTFT:** **`25.44 ms` (`3.29×` faster than PyTorch, `14.7×` faster than v1.0's `374.08 ms`!)** — and **`21.99 ms` (`3.81×` faster)** with `--use-cublas`!
  - **Decode:** Custom `vec8/uint4` warp-GEMV beats `cublasGemmEx` by **`+5.7%`** (`60.36` vs `57.13 tok/s`, **`207.7` vs `196.6 GB/s`**), achieving **`2.79×`** PyTorch FP16 in a **`345.1 KB` (`0.34 MB`)** zero-Python binary with **`0.999996` logit cosine similarity** and **`64/64` exact greedy token match**.
  - **Honest Engineering Note:** On Tesla T4 (`sm_75`), v1.0's 4-warp `half2` GEMV (`61.83 tok/s`, `66.5%` BW) was slightly faster than v1.1's 8-warp `uint4` kernel (`60.36 tok/s`, `64.9%` BW) due to register pressure / occupancy tradeoffs on Turing. \*First run `4,114.5 ms` includes initial OS cold `mmap` page-in; warm `mmap` load immediately afterward measured `1,096.7 ms` (**`12.2×` faster** than PyTorch's `13.4s`).

### CUDA Kernel Numerical Parity (`ctest`, `0.46s` — 6/6 PASS)

| Test | `max_abs_err` vs FP32 CPU Ref | Status |
|---|---:|:---:|
| `test_rmsnorm` | `0.001490` | PASS |
| `test_qk_norm_rope` *(batched)* | `0.000941` | PASS |
| `test_gemv_vec8` *(128-bit `uint4`)* | `0.000119` | PASS |
| `test_gqa_prefill` *(causal GQA)* | `0.000213` | PASS |
| `test_swiglu` | `0.003311` | PASS |
| `test_argmax` | exact (`got=1059, exp=1059`) | PASS |
<!-- BENCHMARKS_END -->

## Build & Run (Zero Python at Runtime)

```bash
git clone https://github.com/cosmichackerx/flashqwen-cuda.git
cd flashqwen-cuda
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j$(nproc)

# Run numerical parity CUDA kernel unit tests
ctest --test-dir build --output-on-failure

# Run standalone zero-Python inference on Qwen3 safetensors
./build/flashqwen --model-dir /path/to/qwen3-1.7b-codereason --max-new-tokens 64

# Compare custom half2 warp-GEMV against cuBLAS GemmEx FP16
./build/flashqwen --model-dir /path/to/qwen3-1.7b-codereason --max-new-tokens 64 --use-cublas
```

## Reproduce Cloud Benchmark & Parity Check (Colab T4)

```bash
python3 bench/run_cloud_bench.py
```

Outputs exact JSON metrics to `benchmarks/t4_results.json`.

## Repository Structure

```text
flashqwen-cuda/
├── CMakeLists.txt              # Target-based C++20/CUDA build (sm_75..sm_90) + CTest
├── .github/workflows/ci.yml    # Automated C++20 header & benchmark script CI
├── include/
│   ├── config.hpp              # CUDA/cuBLAS error macros & Qwen3Config
│   ├── safetensors.hpp         # Zero-copy POSIX mmap safetensors loader
│   └── kernels.cuh             # CUDA kernel launch declarations
├── src/
│   ├── kernels.cu              # Custom FP16 CUDA kernels (half2, warp shuffle, online softmax)
│   ├── model.cu                # 28-layer Qwen3 engine + KV cache + cuBLAS switch
│   └── main.cpp                # Zero-Python CLI & JSON telemetry reporter
├── tests/
│   └── test_kernels.cu         # FP32 CPU reference parity tests
├── bench/
│   └── run_cloud_bench.py      # Reproducible PyTorch vs flashqwen-cuda T4 harness
├── CONTRIBUTING.md
└── LICENSE                     # MIT
```

## Limitations & Roadmap

- Current release targets **single-stream FP16 greedy decode** (`M=1`) with exact `Qwen3` safetensors parity.
- **Planned:** `INT4` / `Q4_K` dequant-fused GEMV kernels (to cut HBM traffic ~3.5× toward `120+ tok/s` on T4), CUDA Graph capture for decode, multi-arch Linux release binaries, and restoring v1.0's 4-warp `half2` launch heuristic on `sm_75`.

## More Models & Projects by `cosmichackerx`

- **Coding & Reasoning (1.7B, tested target):** [qwen3-1.7b-codereason](https://huggingface.co/cosmichackerx/qwen3-1.7b-codereason)
- **Defensive CyberSec & AppSec (4B + GGUF):** [qwen3-4b-cybersec-defender](https://huggingface.co/cosmichackerx/qwen3-4b-cybersec-defender) · [Dataset](https://huggingface.co/datasets/cosmichackerx/cybersec-defender-instruct-5k)
- **RTL Speech Recognition (Whisper Turbo, v1 & v2):** [whisper-large-v3-turbo-rtl](https://huggingface.co/cosmichackerx/whisper-large-v3-turbo-rtl)
- **Roman Urdu / Hinglish (4B + GGUF):** [qwen3-4b-roman-urdu](https://huggingface.co/cosmichackerx/qwen3-4b-roman-urdu) · [Dataset](https://huggingface.co/datasets/cosmichackerx/roman-urdu-instruct-5k)
- **Comedy / Roast (3B + GGUF):** [llama3.2-3b-roastmaster](https://huggingface.co/cosmichackerx/llama3.2-3b-roastmaster)
- **Browser WebGPU LLM Chat:** [ChatForge WebGPU Space](https://huggingface.co/spaces/cosmichackerx/chatforge-webgpu)
