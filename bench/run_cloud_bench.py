"""
FlashQwen-CUDA — Reproducible Cloud Benchmark & Numerical Parity Harness (Colab T4).

Compares on identical GPU hardware & greedy prompt:
  1. PyTorch + Hugging Face `transformers` (FP16)
  2. `flashqwen` C++20/CUDA — Custom vectorized `half2` warp-reduced GEMV + fused kernels
  3. `flashqwen --use-cublas` C++20/CUDA — cuBLAS `cublasGemmEx` FP16 + fused kernels

Verifies logit cosine similarity & token-by-token greedy parity, measures cold load,
TTFT, decode tok/s, achieved HBM bandwidth (GB/s vs T4 320 GB/s peak), VRAM, and
stripped binary size — writes `benchmarks/t4_results.json`.
"""
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.environ.get("FQ_MODEL_ID", "cosmichackerx/qwen3-1.7b-codereason")
REPO_DIR = Path(os.environ.get("FQ_REPO_DIR", "/content/flashqwen-cuda"))
BUILD_DIR = REPO_DIR / "build"
MODEL_DIR = Path("/content/qwen3-1.7b-model")
MAX_NEW_TOKENS = int(os.environ.get("FQ_MAX_NEW_TOKENS", "64"))
PROMPT_TEXT = "Write an O(1) space Fibonacci function in Python and explain its time complexity."
T4_PEAK_BW_GB_S = 320.0

def run_cmd(cmd, cwd=None):
    print(f"$ {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    if res.stdout:
        print(res.stdout)
    if res.stderr:
        print(res.stderr)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {cmd}")
    return res.stdout

# 1. Configure, build & run CUDA kernel numerical parity unit tests
print("\n=== [1/4] Building flashqwen-cuda (C++20 + CUDA sm_75) & running CTest ===")
run_cmd(["cmake", "-B", str(BUILD_DIR), "-S", str(REPO_DIR), "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CUDA_ARCHITECTURES=75"])
run_cmd(["cmake", "--build", str(BUILD_DIR), "-j4"])
test_out = run_cmd(["ctest", "--test-dir", str(BUILD_DIR), "--output-on-failure"])

bin_path = BUILD_DIR / "flashqwen"
bin_size_kb = round(bin_path.stat().st_size / 1024.0, 1)
print(f"Compiled binary size: {bin_size_kb:.1f} KB ({bin_size_kb/1024.0:.2f} MB)")

# 2. Download target Qwen3 model (config.json + model.safetensors + tokenizer)
print(f"\n=== [2/4] Downloading {MODEL_ID} ===")
snapshot_download(
    repo_id=MODEL_ID,
    local_dir=str(MODEL_DIR),
    allow_patterns=["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt", "added_tokens.json", "chat_template.jinja"],
)

# 3. PyTorch / HF transformers FP16 baseline + reference logits
print("\n=== [3/4] Running PyTorch / HF transformers FP16 baseline ===")
tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
messages = [{"role": "user", "content": PROMPT_TEXT}]
prompt_enc = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
if isinstance(prompt_enc, dict) or hasattr(prompt_enc, "keys"):
    prompt_ids = list(prompt_enc["input_ids"])
else:
    prompt_ids = list(prompt_enc)
if prompt_ids and isinstance(prompt_ids[0], (list, tuple)):
    prompt_ids = list(prompt_ids[0])
prompt_ids = [int(x) for x in prompt_ids]
prompt_csv = ",".join(str(x) for x in prompt_ids)
print(f"Prompt tokens ({len(prompt_ids)}): {prompt_ids[:12]}...")

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
t_load0 = time.perf_counter()
pt_model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), torch_dtype=torch.float16, device_map="cuda")
pt_model.eval()
torch.cuda.synchronize()
pt_load_ms = (time.perf_counter() - t_load0) * 1000.0
pt_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)

inp = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
with torch.inference_mode():
    # Warmup
    _ = pt_model(inp)
    torch.cuda.synchronize()

    # Exact prompt reference logits
    t_pf0 = time.perf_counter()
    out_pf = pt_model(inp, use_cache=True)
    pt_logits = out_pf.logits[0, -1].float().cpu().numpy()
    past = out_pf.past_key_values
    next_id = int(out_pf.logits[0, -1].argmax().item())
    torch.cuda.synchronize()
    pt_ttft_ms = (time.perf_counter() - t_pf0) * 1000.0

    pt_gen = [next_id]
    t_dec0 = time.perf_counter()
    for _ in range(1, MAX_NEW_TOKENS):
        step_inp = torch.tensor([[next_id]], dtype=torch.long, device="cuda")
        out_s = pt_model(step_inp, past_key_values=past, use_cache=True)
        past = out_s.past_key_values
        next_id = int(out_s.logits[0, -1].argmax().item())
        pt_gen.append(next_id)
    torch.cuda.synchronize()
    pt_dec_ms = (time.perf_counter() - t_dec0) * 1000.0

pt_tok_s = (len(pt_gen) - 1) / (pt_dec_ms / 1000.0)
print(f"PyTorch FP16 | load={pt_load_ms:.1f} ms | VRAM={pt_vram_mb:.1f} MB | TTFT={pt_ttft_ms:.2f} ms | decode={pt_tok_s:.2f} tok/s")

del pt_model
torch.cuda.empty_cache()

# 4. Run flashqwen (custom half2 warp-GEMV + cuBLAS GemmEx)
print("\n=== [4/4] Running flashqwen-cuda (zero-Python binary) ===")
results = {}
for mode, extra in (("custom_warp_gemv", []), ("cublas_fp16", ["--use-cublas"])):
    jpath = Path(f"/content/fq_{mode}.json")
    lpath = Path(f"/content/fq_{mode}.logits.bin")
    run_cmd([
        str(bin_path),
        "--model-dir", str(MODEL_DIR),
        "--prompt-ids", prompt_csv,
        "--max-new-tokens", str(MAX_NEW_TOKENS),
        "--max-seq-len", "512",
        "--dump-logits", str(lpath),
        "--json-out", str(jpath),
        *extra,
    ])
    data = json.loads(jpath.read_text())
    fq_logits = np.fromfile(lpath, dtype=np.float32)
    cos_sim = float(np.dot(pt_logits, fq_logits) / (np.linalg.norm(pt_logits) * np.linalg.norm(fq_logits) + 1e-12))
    top1_match = bool(int(np.argmax(pt_logits)) == int(np.argmax(fq_logits)))
    exact_prefix = 0
    for a, b in zip(pt_gen, data["generated_ids"]):
        if a == b:
            exact_prefix += 1
        else:
            break
    data["logit_cosine_sim_vs_pytorch"] = round(cos_sim, 6)
    data["top1_token_match"] = top1_match
    data["exact_greedy_prefix_tokens"] = exact_prefix
    data["speedup_vs_pytorch"] = round(data["tok_per_s"] / pt_tok_s, 2) if pt_tok_s > 0 else 0.0
    data["t4_peak_bw_pct"] = round((data["effective_bw_gb_s"] / T4_PEAK_BW_GB_S) * 100.0, 1)
    results[mode] = data
    print(f"  {mode:18s} | tok/s={data['tok_per_s']:.2f} ({data['speedup_vs_pytorch']:.2f}x) | BW={data['effective_bw_gb_s']:.1f} GB/s ({data['t4_peak_bw_pct']}%) | cos={cos_sim:.6f} | top1={top1_match} | prefix={exact_prefix}/{MAX_NEW_TOKENS}")

# Print sample decoded output from flashqwen custom kernel
sample_text = tokenizer.decode(results["custom_warp_gemv"]["generated_ids"], skip_special_tokens=True)
print(f"\n=== Sample Decoded Output (flashqwen custom half2 warp-GEMV) ===\n{sample_text}")

summary = {
    "model_id": MODEL_ID,
    "prompt": PROMPT_TEXT,
    "prompt_tokens": len(prompt_ids),
    "max_new_tokens": MAX_NEW_TOKENS,
    "binary_size_kb": bin_size_kb,
    "gpu": results["custom_warp_gemv"]["gpu"],
    "sm": results["custom_warp_gemv"]["sm"],
    "t4_peak_bw_gb_s": T4_PEAK_BW_GB_S,
    "pytorch_fp16": {
        "load_ms": round(pt_load_ms, 1),
        "vram_used_mb": round(pt_vram_mb, 1),
        "ttft_ms": round(pt_ttft_ms, 2),
        "decode_ms": round(pt_dec_ms, 2),
        "tok_per_s": round(pt_tok_s, 2),
        "generated_ids": pt_gen,
    },
    "flashqwen_custom_warp_gemv": results["custom_warp_gemv"],
    "flashqwen_cublas_fp16": results["cublas_fp16"],
    "sample_output_decoded": sample_text,
}
out_path = REPO_DIR / "benchmarks" / "t4_results.json"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(f"\nSaved full benchmark results to {out_path}")

# Optional push to Hugging Face if HF_TOKEN is configured
hf_tok = None
try:
    from google.colab import userdata
    hf_tok = userdata.get("HF_TOKEN")
except Exception:
    hf_tok = os.environ.get("HF_TOKEN")
if hf_tok:
    api = HfApi(token=hf_tok)
    api.create_repo(repo_id="cosmichackerx/flashqwen-cuda", repo_type="model", exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(out_path),
        path_in_repo="benchmarks/t4_results.json",
        repo_id="cosmichackerx/flashqwen-cuda",
        repo_type="model",
        commit_message="Upload measured Colab T4 benchmark & PyTorch parity results",
    )
    print("Uploaded benchmarks/t4_results.json to https://huggingface.co/cosmichackerx/flashqwen-cuda")
