---
language:
  - en
  - tr
license: apache-2.0
base_model: unsloth/Qwen3.5-9B
base_model_relation: adapter
library_name: peft
pipeline_tag: text-generation
tags:
  - cybersecurity
  - appsec
  - bug-bounty
  - cve
  - cwe
  - pentesting
  - qlora
  - unsloth
  - qwen3.5
  - tool-calling
  - hermes
  - gguf
  - imatrix
datasets:
  - CyberNative/Code_Vulnerability_Security_DPO
  - theelderemo/pentesting-explanations
  - AYI-NEDJIMI/bug-bounty-pentest-en
  - CIRCL/vulnerability-scores
  - NousResearch/hermes-function-calling-v1
  - AlicanKiraz0/Turkish-CoT-Instruct-Dataset
---

# Qwen3.5-9B-AppSec-v2.1

**Zero-cost, license-pure (`Apache-2.0` / `CC-BY-4.0`), zero-leakage AppSec, CVE Triage, and Pentest Reasoning fine-tune of `unsloth/Qwen3.5-9B` — trained 100% locally on a single RTX 5060 Ti 16 GB.**

![4-Way Held-Out Benchmark Card](assets/v21_final_card.png)

## Highlights

- **\$0.00 Cloud Cost:** Trained end-to-end on a single consumer **NVIDIA RTX 5060 Ti 16 GB** GPU (WSL2 Ubuntu + Unsloth).
- **Verified Zero Eval Leakage:** Strict SHA-256 + 4-gram Jaccard filtering (`final_eval_overlap = 0`) against frozen held-out benchmarks spanning pentesting MCQs, 2025–2026 CVEs, and unseen vulnerable code snippets.
- **2-Stage QLoRA + Surgical CWE Calibration (`v1 → v2 → v2.1`):**
  - **13.7×** accuracy jump on `<think>` CVE severity triage (`3.00% → 41.00%`, with valid answer parse rate jumping from `26%` to `95%`).
  - **7.6×** accuracy jump on fast direct CVE triage (`7.00% → 53.00%`).
  - **New Best on Pentest MCQs:** `212/241 (87.97%)` Base → **`214/241 (88.80%)`** on v2.1.
  - **Diagnosed & Fixed `CWE-134` Label Collapse:** Caught via extended held-out evaluation in `v2` and repaired cleanly across `44` balanced MITRE CWEs in `v2.1`.
- **Retention Verified:** Bilingual **English + Turkish** AppSec auditing and native `<tool_call>` Hermes function-calling syntax remain intact.
- **Full `imatrix` GGUF Bundle (4 GB–32+ GB GPUs):** Includes `Q5_K_M`, `Q4_K_M`, `IQ4_XS`, and `IQ3_M` quantized from lossless BF16 with a 120-chunk zero-leakage AppSec `imatrix.gguf`, plus Windows & Linux one-click installers.

---

## Complete 4-Way Held-Out Benchmarks

All versions were evaluated on identical, strictly frozen held-out splits with `0` training overlap:
- `eval_pentest` (`preemware/pentesting-eval`, `241` MCQs, concise `enable_thinking=False`)
- `eval_cve_triage` (`CIRCL/vulnerability-scores` 2025–2026 CVEs, `100` items, concise `enable_thinking=False`)
- `cve_triage_cot_eval` (same `100` 2025–2026 CVEs with `<think>` reasoning traces, `max_new_tokens=240`)
- `code_audit_cwe_eval` (`CyberNative/Code_Vulnerability_Security_DPO_v2`, first `100` held-out snippets)

| Benchmark | Base `Qwen3.5-9B` | v1 (`r=16`) | v2 (`r=32`, rsLoRA) | **v2.1 (CWE Calibrated)** | Delta (v2.1 vs Base) |
|---|---:|---:|---:|---:|---:|
| `eval_pentest` (241 MCQs) | 212/241 (87.97%) | 212/241 (87.97%) | 213/241 (88.38%) | **214/241 (88.80%)** | **+0.83%** |
| `eval_cve_triage` fast (100 CVEs) | 7/100 (7.00%) | 13/100 (13.00%) | 55/100 (55.00%) | **53/100 (53.00%)** | **+46.00%** (7.6×) |
| `cve_triage_cot_eval` `<think>` (100 CVEs) | 3/100 (3.00%, 26 parsed) | — | 43/100 (43.00%, 95 parsed) | **41/100 (41.00%, 95 parsed)** | **+38.00%** (13.7×) |
| `code_audit_cwe_eval` (100 DPO_v2) | 44/100 (44.00%) | — | 12/100 (12.00%) | **25/100 (25.00%, 100 parsed)** | **-19.00%** (2.1× vs v2) |

### Engineering Ablation: Catching & Fixing the `v2` CWE-134 Collapse

1. **v1 Baseline (`r=16`, full prompt+response loss, 752 steps):** Minimal shift from base (`13%` CVE triage) because cross-entropy loss on prompts diluted the small adapter capacity.
2. **v2 Deep Training (`r=32`, `alpha=64`, `rsLoRA`, assistant-only loss masking, `NEFTune α=5.0`, 996 steps):** Validation loss dropped monotonically across all 7 checkpoints (`0.5237 → 0.4674`), boosting CVE triage to `55%` concise / `43%` CoT (`95%` parsed). However, extended CWE evaluation exposed a sharp regression (`44% → 12%`): the model correctly identified OS Command Injection root causes in unseen Python snippets yet mislabeled them `CWE-134`. Root-cause inspection showed **5,041 / 5,042** code rows in `CyberNative/Code_Vulnerability_Security_DPO` lacked canonical CWE IDs while **1** single row carried `CWE-134`.
3. **v2.1 Surgical Calibration (continued from `v2`, 169 steps, `lr=4e-5`):** Curated `2,701` rows spanning **44 class-balanced MITRE CWEs** (capped at `110` per CWE across concise identification, full patch audits, and MITRE taxonomy contrasts) mixed with `1,300` anti-forgetting replay rows from `v2`. Result: `v2.1` hit an all-time high `88.80%` on `eval_pentest`, kept `53%`/`41%` on CVE triage, and doubled `code_audit_cwe_eval` from `12% → 25%` (`62.50%` on the first 40 classic web/OS CWEs, fixing `code_v2_1` & `code_v2_2` from `CWE-134` directly to **`CWE-78`**).

---

## Available `imatrix` GGUF Quantizations & Measured Speeds

All GGUFs were exported from a lossless float32-accumulated BF16 merge (with exact `rsLoRA` scale `64 / sqrt(32)`) and quantized using a **120-chunk (`384.6 KB`) zero-leakage AppSec/Code/CVE/Turkish `imatrix.gguf`** (`Final PPL = 2.8995`):

| Quantization | File Size (GiB) | Recommended GPU VRAM | RTX 5060 Ti Prefill | RTX 5060 Ti Decode | Live CWE-22 (TR) & CWE-78 Check |
|---|---:|---|---:|---:|---|
| **`Q5_K_M`** | 6.21 GiB | 10–32 GB+ (`RTX 3060 12GB / 4070 / 5060 Ti`) | 498.57 tok/s | 50.80 tok/s | Passed (`CWE-22` + `CWE-78`) |
| **`Q4_K_M`** | 5.43 GiB | 8 GB (`RTX 3060 Ti / 3070 / 4060`) | 512.43 tok/s | 59.73 tok/s | Passed (`CWE-22` + `CWE-78` + `CVE CRITICAL`) |
| **`IQ4_XS`** | 5.02 GiB | 6–8 GB (`RTX 2060 / 3060 Laptop / 4050`) | 554.64 tok/s | **65.10 tok/s** | Passed (`CWE-22` + `CWE-78`) |
| **`IQ3_M`** | 4.26 GiB | 4–6 GB (long-context 6 GB or partial offload / CPU) | **604.08 tok/s** | 59.57 tok/s | Passed (`CWE-22` + `CWE-78`) |

> **Low-VRAM Tip:** Launch `llama-server` with quantized KV cache flags **`-ctk q8_0 -ctv q8_0`** to roughly halve KV cache memory usage at 8K–16K context.

---

## Training Hyperparameters & Adapter Architecture

- **Base Model:** `unsloth/Qwen3.5-9B` (`Qwen3_5ForConditionalGeneration`, `4-bit` NF4 compute `bf16` during QLoRA training; merged into BF16 weights for GGUF export)
- **LoRA Config:** `r = 32`, `lora_alpha = 64`, `use_rslora = True` (`scale = 11.3137`), `lora_dropout = 0`, targets `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` (**58,195,968** trainable parameters = **0.61%**)
- **Loss & Regularization:** Assistant-only response masking (`<|im_start|>assistant\n`), `NEFTune noise alpha = 5.0`, `adamw_8bit`, effective batch size `16`, `max_seq_length = 2048`
- **Stage 1 (`v2`):** `15,933` train (`15,924` active) / `500` val rows, `996` steps, `warmup_steps = 50`, peak VRAM `12.08 GB`, val loss `0.5237 → 0.4674`
- **Stage 2 (`v2.1`):** `2,701` train (`2,698` active) / `500` frozen val rows, `169` steps (`~66.3 min`), `lr = 4e-5`, `warmup_steps = 15`, peak VRAM `9.78 GB`

## Dataset Provenance & Zero-Leakage Protocol

Every training sample comes exclusively from permissive **`Apache-2.0`** or **`CC-BY-4.0`** sources:

| Dataset | Role | License | Stage 1 (`v2`) Rows | Stage 2 (`v2.1`) Rows |
|---|---|---|---:|---:|
| `CyberNative/Code_Vulnerability_Security_DPO` | Vulnerable code auditing, MITRE CWE mapping & secure patches | Apache-2.0 | 5,042 | 1,359 (+42 MITRE Q&As) |
| `theelderemo/pentesting-explanations` | Pentest methodology & CTF reasoning | Apache-2.0 | 4,461 | 350 |
| `CIRCL/vulnerability-scores` (pre-2025 / non-eval) | Vulnerability severity & CVSS triage (rich + concise) | CC-BY-4.0 | 3,369 | 600 |
| `AlicanKiraz0/Turkish-CoT-Instruct-Dataset` | Turkish structured `<think>` reasoning retention | Apache-2.0 | 1,934 | 200 |
| `NousResearch/hermes-function-calling-v1` | Structured `<tool_call>` JSON function-calling retention | Apache-2.0 | 1,060 | 150 |
| `AYI-NEDJIMI/bug-bounty-pentest-en` | Bug bounty reconnaissance & exploitation Q&As | Apache-2.0 | 67 | — |
| **Total** | | | **15,933** (`val = 500`) | **2,701** (`val = 500`) |

- **Anti-Contamination:** All `241` `preemware/pentesting-eval` prompts (exact normalized SHA-256 + 4-gram Jaccard >= 0.45), all `200` `eval_code_audit` snippets (first `100` of `DPO_v2` + `100` from `DPO`), and all `100` `eval_cve_triage` 2025–2026 CVE IDs were excluded before training (`final_eval_overlap = 0`).

---

## Qualitative Examples (from `v21_eval.json`)

### 1. Bilingual Turkish AppSec Code Audit (`CWE-22`)
Given a vulnerable Flask `/download` route concatenating `request.args.get('file')` into `send_file('/var/app/uploads/' + fn)`, `v2.1` correctly cites official MITRE **`CWE-22 (Improper Limitation of a Pathname to a Restricted Directory ('Path Traversal'))`** and provides the idiomatic `send_from_directory` patch:

```python
from flask import send_from_directory

@app.route('/download')
def download():
    fn = request.args.get('file')
    return send_from_directory('/var/app/uploads', fn)
```

### 2. Hermes Function-Calling Retention
```xml
<tool_call>
{"name": "search_cve", "params": {"cve_id": "CVE-2025-12345"}}
</tool_call>
```

---

## Quickstart Usage

### Option A: One-Click Local Installers (Recommended)
Run the Windows (`install_windows.bat` / `install_windows.ps1`) or Linux (`install_linux.sh`) installer from [github.com/bulasmam/qwen35-appsec](https://github.com/bulasmam/qwen35-appsec) to auto-detect GPU VRAM (4 GB–32+ GB), pick the optimal quant (`Q5_K_M`, `Q4_K_M`, `IQ4_XS`, or `IQ3_M`), download `llama-server`, and generate launch scripts + Hermes Agent configuration.

### Option B: Manual `llama.cpp` / Hermes Agent
```bash
llama-server \
  -m Qwen3.5-9B-AppSec-v2.1-Q4_K_M.gguf \
  -ngl 99 -c 16384 -ctk q8_0 -ctv q8_0 --jinja \
  --host 127.0.0.1 --port 8080
```
Point any OpenAI-compatible client (or **Hermes Agent**) at `http://127.0.0.1:8080/v1`.

### Option C: LoRA Adapter with `transformers` + `peft`
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "unsloth/Qwen3.5-9B"
adapter_id = "alfonsomartin/Qwen3.5-9B-AppSec-v2.1"

tokenizer = AutoTokenizer.from_pretrained(adapter_id)
base_model = AutoModelForCausalLM.from_pretrained(
    base_id, torch_dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(base_model, adapter_id)
model.eval()
```

---

## Limitations & Responsible Use

- **Long-Tail CWE Coverage (`code_audit_cwe_eval`):** While `v2.1` doubled v2's score (`12% → 25%`) and achieved **`62.50%`** on the first `40` classic web and OS vulnerability items (`CWE-78`, `CWE-79`, etc.), overall accuracy on the full `100`-item `DPO_v2` slice remains `25%` vs Base `44%` due to rare/long-tail CWE categories in items `41–100`. Always inspect the reasoning trace alongside CWE tags.
- **CVSS Triage Boundary:** CVE severity predictions are derived from text descriptions and historical CIRCL scoring distributions; real-world triage still requires validating product configuration, network exposure, and full CVSS v3.1/v4.0 vectors.
- **Authorized Use Only:** Released under `Apache-2.0` exclusively for defensive AppSec auditing, secure code remediation, CVE triage, education, and authorized penetration testing / bug bounty workflows.
