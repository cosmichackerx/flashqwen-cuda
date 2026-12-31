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

> **Multi-model tested on:** [`cosmichackerx/qwen3-1.7b-codereason`](https://huggingface.co/cosmichackerx/qwen3-1.7b-codereason) (1 shard, 28 layers, `127.8 tok/s` W4A16) **AND** [`cosmichackerx/qwen3-4b-cybersec-defender`](https://huggingface.co/cosmichackerx/qwen3-4b-cybersec-defender) (2 shards, 36 layers, `8.05 GB` FP16 → `2.16 GB` W4A16, `53.1 tok/s` in `3.51 GB` VRAM!).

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
| `quantize_fp16_to_w4a16_kernel` | On-GPU symmetric INT4 packing (`group_size=32`) | 8×4-bit nibbles per `uint32_t` + FP16 scale (`4.5 bpw`, `3.56×` smaller than FP16) |
| `gemv_w4a16_warp_kernel` | Fused `W4A16` INT4 dequant-GEMV (`M=1` decode) | Zero-branch register unpack + `128-bit uint4` activation load -> **`127.84 tok/s` (`6.08×` PyTorch)** |
| `dequantize_w4a16_to_fp16_kernel` | On-the-fly matrix unpack for batched prefill | Single reusable `24 MB` scratch buffer keeps VRAM under `1.93 GB` |
| `bf16_to_fp16_kernel` | Convert HF `bfloat16` weights on GPU | Enables native `sm_75` FP16 math (T4 lacks native BF16 Tensor Cores) |
| `gemv_fp16_warp_kernel` | `M=1` FP16 decode matvec | 4-warp `half2` loads, `__shfl_down_sync` -> **`209–213 GB/s` (`~66%` T4 peak)** |
| `qk_rmsnorm_rope_batched_kernel` | Qwen3 per-head QK-Norm + NeoX RoPE | Fuses norm & rotation in shared memory (decode + batched prefill) |
| `gqa_causal_attention_kernel` | Single-pass causal GQA attention | Online FP32 softmax over KV cache, zero intermediate score HBM round-trip |
| `rmsnorm_kernel` | Input / post-attn / final RMSNorm | Block-wide warp-shuffle reduction in FP32 |
| `swiglu_kernel` | `silu(gate) * up` MLP activation | Fused single-pass memory-bound kernel |
| `argmax_fp16_kernel` | Greedy token selection | On-device reduction avoids copying `304 KB` logits to host each step |

## Measured Benchmarks (NVIDIA Tesla T4, `sm_75`)

<!-- BENCHMARKS_START -->
> Measured on **NVIDIA Tesla T4 (`sm_75`, 320 GB/s peak HBM)** running [`cosmichackerx/qwen3-1.7b-codereason`](https://huggingface.co/cosmichackerx/qwen3-1.7b-codereason) (`25` prompt tokens, `64` greedy output tokens, `max_seq_len=512`, raw JSON in [`benchmarks/t4_results.json`](benchmarks/t4_results.json)). Compiled with `nvcc 13.0.88`, `CMake 4.5.2`, `GCC 13.3` (**zero C++/CUDA source warnings**).

| Engine / Backend | **Decode (`tok/s`)** | Speedup vs PyTorch | **TTFT (`25` tok)** | **VRAM (`MB`)** | **Load (`ms`)** | Effective BW | Cos Sim | Top-1 / Prefix |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| PyTorch + HF `transformers` (FP16) | `21.02` | `1.00×` | `67.87 ms` | `3,282.3` | `14,036.0` | — | ref | ref |
| `flashqwen v1.2 --quant fp16 --use-cublas` | `56.38` | `2.68×` | **`21.00 ms` (`3.23×`)** | `3,666.9` | **`1,014.2` (`13.8×`)** | `194.0 GB/s` (`60.6%`) | **`0.999996`** | **`64 / 64`** |
| `flashqwen v1.2 --quant fp16` *(4-warp `half2`)* | `60.74` | `2.89×` | `23.10 ms` (`2.94×`) | `3,666.9` | `3,331.0`\* | **`209.0 GB/s` (`65.3%`)** | **`0.999996`** | **`64 / 64`** |
| **`flashqwen v1.2 --quant w4a16` *(INT4 fused)*** | **`127.84`** | **`6.08×`** | **`49.56 ms` (`1.37×`)** | **`1,928.9` (`1.70×` less!)** | **`1,235.3` (`11.4×`)** | `123.7 GB/s` (`38.7%`) | `0.930411` | `top1=True` (`1/64`) |

- **`W4A16` INT4 Highlights (`4.5 bpw`, `group_size=32`, on-GPU quantization during load):**
  - **`127.84 tok/s` (`6.08×` PyTorch FP16)** with **`922.9 MB` weights/step** (down from **`3,281.5 MB` FP16 — `3.56×` smaller!**) inside a **`371.9 KB` (`0.36 MB`)** zero-Python binary.
  - **`1,928.9 MB` total VRAM** (`1.70×` less than PyTorch FP16), **`49.56 ms` TTFT** (`1.37×` faster than PyTorch), **`1,235.3 ms` load** (`11.4×` faster than PyTorch).
  - **Honest Engineering Note:** `W4A16` runs at `123.7 GB/s` (`38.7%` of T4 peak), leaving ~**`1.7×` extra headroom** for coalesced `uint4` packed-weight loads (`v1.3` Marlin-style kernel → **`~200+ tok/s`**!). Symmetric RTN INT4 retains `0.995331` weight cosine similarity and `top1_token_match=True` (`0.930411` logit cosine similarity vs FP16), producing coherent `<think>` reasoning (*"Okay, let's see. The user wants me to write an O(1) space Fibonacci function in Python..."*). \*First FP16 run `3,331.0 ms` includes OS cold `mmap` page-in; warm `mmap` load measured `1,014.2 ms` (`13.8×` faster than PyTorch).

### Multi-Model 2-Shard Proof (`v1.3.0`, `SafeTensorsSet` Auto-Sharding)

| Model | Shards | FP16 Size | W4A16 Weights/Step | Total VRAM | TTFT | Decode (`tok/s`) | Sample Output |
|---|---:|---:|---:|---:|---:|---:|---|
| [`qwen3-1.7b-codereason`](https://huggingface.co/cosmichackerx/qwen3-1.7b-codereason) | `1` | `3.44 GB` | **`922.9 MB`** | **`1,928.9 MB`** | `49.56 ms` | **`127.84`** (`6.08×` PyTorch) | `<think> Okay, let's see. The user wants me to write an O(1) space Fibonacci...` |
| [`qwen3-4b-cybersec-defender`](https://huggingface.co/cosmichackerx/qwen3-4b-cybersec-defender) | `2` | `8.05 GB` | **`2,157.7 MB`** | **`3,508.9 MB`** | `132.97 ms` *(45 tok)* | **`53.09`** (`120.1 GB/s`) | `cursor.execute("SELECT * FROM users WHERE email = %s", (email,))` |

### Turing `sm_75` Kernel A/B Ablation (`W4A16` Decode, `qwen3-1.7b`)

| Kernel Layout | Decode (`tok/s`) | Effective BW | Finding |
|---|---:|---:|---|
| **`uint32_t` (8 weights/lane, 4 warps/block) — default** | **`127.84`** | **`123.7 GB/s` (`38.7%`)** | **Winner (`+6.6%`):** lower register pressure keeps more active warps on `sm_75` |
| `uint4` (32 weights/lane, 4 warps/block) | `119.88` | `116.0 GB/s` (`36.3%`) | Fewer loads, but higher register pressure + serial loop hurt Turing occupancy |

### CUDA Kernel Numerical Parity (`ctest`, `0.45s` — 8/8 PASS)

| Test | Metric vs FP32 / CPU Ref | Status |
|---|---:|:---:|
| `test_rmsnorm` | `max_abs_err=0.001490` | PASS |
| `test_qk_norm_rope` *(batched)* | `max_abs_err=0.000941` | PASS |
| `test_gemv_half2` *(4-warp `half2`)* | `max_abs_err=0.000119` | PASS |
| `test_w4a16_qdq` *(group_size=32)* | `weight_cos=0.995331` | PASS |
| `test_gemv_w4a16` *(fused INT4)* | `max_abs_err=0.000115` | PASS |
| `test_gqa_prefill` *(causal GQA)* | `max_abs_err=0.000213` | PASS |
| `test_swiglu` | `max_abs_err=0.003311` | PASS |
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

# Run standalone zero-Python inference on Qwen3 safetensors (FP16: 60.7 tok/s, 64/64 parity)
./build/flashqwen --model-dir /path/to/qwen3-1.7b-codereason --quant fp16 --max-new-tokens 64

# Run fused W4A16 INT4 dequant-GEMV (127.8 tok/s = 6.08x PyTorch FP16, 1.93 GB VRAM!)
./build/flashqwen --model-dir /path/to/qwen3-1.7b-codereason --quant w4a16 --max-new-tokens 64

# Compare custom 4-warp half2 GEMV against cuBLAS GemmEx FP16
./build/flashqwen --model-dir /path/to/qwen3-1.7b-codereason --quant fp16 --use-cublas --max-new-tokens 64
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
- **Implemented in `v1.2.0`:** Fused `W4A16` INT4 dequant-GEMV (`group_size=32`, `4.5 bpw`, **`127.84 tok/s`**, **`1.93 GB` VRAM**, **`6.08×` PyTorch FP16**), batched `cublasGemmEx` prefill (`21–49 ms` TTFT), and 4-warp `half2` FP16 decode (`60.7 tok/s`, `64/64` exact parity).
- **Planned (`v1.3`):** Coalesced 128-bit `uint4` packed-weight Marlin-style `W4A16` GEMV (closing `123.7 GB/s` → `~220+ GB/s` for **`~200+ tok/s`** on T4!), `AWQ`/`GPTQ` pre-quantized scales, CUDA Graph capture for decode, pure C++ BPE tokenizer, and precompiled Linux release binaries.

## More Models & Projects by `cosmichackerx`

- **Coding & Reasoning (1.7B, tested target):** [qwen3-1.7b-codereason](https://huggingface.co/cosmichackerx/qwen3-1.7b-codereason)
- **Defensive CyberSec & AppSec (4B + GGUF):** [qwen3-4b-cybersec-defender](https://huggingface.co/cosmichackerx/qwen3-4b-cybersec-defender) · [Dataset](https://huggingface.co/datasets/cosmichackerx/cybersec-defender-instruct-5k)
- **RTL Speech Recognition (Whisper Turbo, v1 & v2):** [whisper-large-v3-turbo-rtl](https://huggingface.co/cosmichackerx/whisper-large-v3-turbo-rtl)
- **Roman Urdu / Hinglish (4B + GGUF):** [qwen3-4b-roman-urdu](https://huggingface.co/cosmichackerx/qwen3-4b-roman-urdu) · [Dataset](https://huggingface.co/datasets/cosmichackerx/roman-urdu-instruct-5k)
- **Comedy / Roast (3B + GGUF):** [llama3.2-3b-roastmaster](https://huggingface.co/cosmichackerx/llama3.2-3b-roastmaster)
- **Browser WebGPU LLM Chat:** [ChatForge WebGPU Space](https://huggingface.co/spaces/cosmichackerx/chatforge-webgpu)
