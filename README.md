# Qwen3.5-9B AppSec & Bug Bounty Specialist (`v2.1`)

Zero-cost (`$0` cloud spend), license-pure (`Apache-2.0` / `CC-BY-4.0`), zero-leakage local QLoRA fine-tuning, surgical CWE calibration, **`imatrix` GGUF pack (`4 GB–32+ GB` GPUs)**, and **One-Click Installers** built on a single **RTX 5060 Ti 16 GB** (WSL2 Ubuntu + Unsloth).

![4-Way Held-Out Benchmark Card](reports/v21_final_card.png)

## Release Highlights

- **Base Model:** [`unsloth/Qwen3.5-9B`](https://huggingface.co/unsloth/Qwen3.5-9B) (`Apache-2.0`)
- **Zero Eval Leakage:** Strict SHA-256 + 4-gram Jaccard filtering (`final_eval_overlap = 0`) across `241` pentest MCQs, `100` 2025–2026 CVEs, and `200` held-out vulnerable code snippets.
- **Complete 4-Way Held-Out Results:**

| Benchmark | Base `Qwen3.5-9B` | v1 (`r=16`) | v2 (`r=32`, rsLoRA) | **v2.1 (CWE Calibrated)** | Delta (v2.1 vs Base) |
|---|---:|---:|---:|---:|---:|
| `eval_pentest` (241 MCQs) | 212/241 (87.97%) | 212/241 (87.97%) | 213/241 (88.38%) | **214/241 (88.80%)** | **+0.83%** |
| `eval_cve_triage` fast (100 CVEs) | 7/100 (7.00%) | 13/100 (13.00%) | 55/100 (55.00%) | **53/100 (53.00%)** | **+46.00%** (7.6×) |
| `cve_triage_cot_eval` `<think>` (100 CVEs) | 3/100 (3.00%, 26 parsed) | — | 43/100 (43.00%, 95 parsed) | **41/100 (41.00%, 95 parsed)** | **+38.00%** (13.7×) |
| `code_audit_cwe_eval` (100 DPO_v2) | 44/100 (44.00%) | — | 12/100 (12.00%) | **25/100 (25.00%, 100 parsed)** | **-19.00%** (2.1× vs v2) |

> **Honest Ablation Note:** `v2` suffered a `CWE-134` label collapse (`44% → 12%`) because `5,041 / 5,042` rows in `CyberNative/Code_Vulnerability_Security_DPO` lacked canonical CWE IDs while 1 row contained `CWE-134`. Stage 2 (`v2.1`) calibrated across `44` class-balanced MITRE CWEs + replay rows, restoring `CWE-78`/`CWE-79` precision (`62.50%` on the first 40 classic web/OS CWEs) while items `41–100` hold rare/long-tail CWEs.

---

## `imatrix` GGUF Pack & Live RTX 5060 Ti Speeds

Quantized from a float32-accumulated lossless BF16 merge (preserving exact `rsLoRA` scaling `64 / sqrt(32)`) using a **120-chunk (`384.6 KB`) zero-leakage AppSec `imatrix.gguf`** (`Final PPL = 2.8995`):

| Quant | Size (GiB) | Target GPU VRAM | Prefill (tok/s) | Decode (tok/s) | Live CUDA Verification |
|---|---:|---|---:|---:|---|
| **`Q5_K_M`** | 6.21 | 10–32 GB+ | 498.57 | 50.80 | Passed (`CWE-22` TR + `CWE-78`) |
| **`Q4_K_M`** | 5.43 | 8 GB | 512.43 | 59.73 | Passed (`CWE-22` TR + `CWE-78` + `CVE CRITICAL`) |
| **`IQ4_XS`** | 5.02 | 6–8 GB | 554.64 | **65.10** | Passed (`CWE-22` TR + `CWE-78`) |
| **`IQ3_M`** | 4.26 | 4–6 GB / partial offload | **604.08** | 59.57 | Passed (`CWE-22` TR + `CWE-78`) |

---

## One-Click Local Installers (`4 GB – 32+ GB` GPUs)

Auto-detects your GPU VRAM via `nvidia-smi`, recommends the best `imatrix` quantization (`Q5_K_M`, `Q4_K_M`, `IQ4_XS`, or `IQ3_M`), downloads `llama-server` + the model (resumable), configures quantized KV cache (`-ctk q8_0 -ctv q8_0 --jinja`), and prints ready-to-use Web UI + OpenAI API (`http://127.0.0.1:8080/v1`) + Hermes Agent endpoints:

- **Windows (Double-click or PowerShell):**
  ```powershell
  .\installers\install_windows.bat
  # or non-interactive custom call:
  .\installers\install_windows.ps1 -HfRepo "posewalker/Qwen3.5-9B-AppSec-v2.1" -Quant auto
  ```
- **Linux:**
  ```bash
  chmod +x installers/install_linux.sh
  ./installers/install_linux.sh --hf-repo posewalker/Qwen3.5-9B-AppSec-v2.1
  ```

---

## Repository Structure

```text
qwen35-appsec/
├── installers/
│   ├── install_windows.ps1       # GPU VRAM auto-detect + CUDA/Vulkan llama-server setup
│   ├── install_windows.bat       # Double-click Windows launcher
│   └── install_linux.sh          # Linux/WSL CUDA + CPU fallback installer
├── scripts/
│   ├── setup_wsl_env.sh          # WSL2 uv + Unsloth + PyTorch setup
│   ├── build_dataset.py          # v1 dataset & frozen zero-leakage eval splits
│   ├── build_dataset_v2.py       # v2 15.9k multi-domain license-pure builder
│   ├── build_dataset_v21.py      # v2.1 44-CWE surgical calibration + replay builder
│   ├── train_qlora.py            # Unsloth 4-bit QLoRA trainer (rsLoRA, responses-only, resume)
│   ├── eval_model.py             # Deterministic held-out MCQ + CVE + qualitative harness
│   ├── eval_extended.py          # Code audit CWE + <think> CVE CoT evaluation harness
│   ├── merge_lora_bf16.py        # Low-RAM shard-by-shard BF16 rsLoRA merger
│   ├── build_imatrix_calib.py    # Zero-leakage multi-domain imatrix corpus builder
│   ├── plot_final_card.py        # 4-way dark-mode benchmark card generator
│   └── upload_hf_lora.py         # Safe HF Hub staging & upload helper (--dry-run supported)
├── reports/
│   ├── v21_final_card.png        # 4-way benchmark release graphic
│   ├── v21_comparison.md         # Base vs v1 vs v2 vs v2.1 summary report
│   ├── v21_gguf_smoke.json       # Live CUDA verification & tok/s metrics for all 4 quants
│   └── ...                       # Full JSON/MD evals and dataset stats
├── MODEL_CARD.md                 # Hugging Face Hub README (YAML + metrics + usage)
├── LICENSE                       # Apache-2.0
└── .gitignore
```

---

## End-to-End Reproduction

```bash
# 1. Build datasets (zero eval overlap guaranteed)
python scripts/build_dataset_v2.py
python scripts/build_dataset_v21.py

# 2. Train Stage 1 (v2) & Stage 2 (v2.1)
python scripts/train_qlora.py --data-dir ~/qwen35-sec-work/data_v2 --output-dir ~/qwen35-sec-work/outputs/qwen35-9b-appsec-v2 --lora-r 32 --lora-alpha 64 --rslora --responses-only --neftune-alpha 5.0 --warmup-steps 50
python scripts/train_qlora.py --data-dir ~/qwen35-sec-work/data_v21 --init-adapter ~/qwen35-sec-work/outputs/qwen35-9b-appsec-v2/final_lora --output-dir ~/qwen35-sec-work/outputs/qwen35-9b-appsec-v21 --lr 4e-5 --warmup-steps 15 --responses-only --neftune-alpha 5.0

# 3. Deterministic held-out evals & benchmark card
python scripts/eval_model.py --model ~/qwen35-sec-work/outputs/qwen35-9b-appsec-v21/final_lora
python scripts/eval_extended.py --model ~/qwen35-sec-work/outputs/qwen35-9b-appsec-v21/final_lora
uv run --with matplotlib python scripts/plot_final_card.py

# 4. Merge BF16, calibrate imatrix, quantize & upload to Hugging Face
python scripts/merge_lora_bf16.py
python scripts/build_imatrix_calib.py
hf auth login
python scripts/upload_hf_lora.py --repo-id posewalker/Qwen3.5-9B-AppSec-v2.1 --gguf-dir exports
```

---

## Links

- **Hugging Face Model & GGUFs (`9B v2.1`):** [posewalker/Qwen3.5-9B-AppSec-v2.1](https://huggingface.co/posewalker/Qwen3.5-9B-AppSec-v2.1)
- **Follow-up MoE Release (`35B-A3B v3.1`):** [posewalker/Qwen4-35B-A3B-AppSec-v3.1](https://huggingface.co/posewalker/Qwen4-35B-A3B-AppSec-v3.1)
- **GitHub Repository:** [bulasmam/qwen35-appsec](https://github.com/bulasmam/qwen35-appsec)
- **Base Model:** [`unsloth/Qwen3.5-9B`](https://huggingface.co/unsloth/Qwen3.5-9B)
- **License:** [Apache-2.0](LICENSE)
