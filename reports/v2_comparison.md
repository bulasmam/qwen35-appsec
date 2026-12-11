# Qwen3.5-9B AppSec v2 Deep Training & Benchmark Report

- **v2 Steps:** 996 | **Avg Train Loss:** 0.0584 | **Last Loss:** 0.5700 | **Peak VRAM:** 12.077 GB | **Train Hours:** 0.47h
- **v2 Config:** `r=32`, `alpha=64`, `rslora=True`, `responses_only=True`, `neftune=5.0`
- **v2 Validation Loss Trajectory:** step 150: 0.5237, step 300: 0.5116, step 450: 0.4958, step 600: 0.4816, step 750: 0.4724, step 900: 0.4679, step 996: 0.4674

## Standard Held-Out Benchmarks (Base vs v1 vs v2)

| Benchmark | Base `Qwen3.5-9B` | v1 (`r=16`, full loss) | v2 (`r=32`, rsLoRA, responses-only) | Delta (v2 vs Base) |
|---|---:|---:|---:|---:|
| `eval_pentest` (241 MCQs) | 212/241 (87.97%) | 212/241 (87.97%) | 213/241 (88.38%) | +0.41% |
| `eval_cve_triage` concise (100 CVEs) | 7/100 (7.00%) | 13/100 (13.00%) | 55/100 (55.00%) | +48.00% |

## Extended Held-Out Benchmarks (Base vs v2)

| Benchmark | Base `Qwen3.5-9B` | v2 (`final_lora`) | Delta |
|---|---:|---:|---:|
| `code_audit_cwe_eval` (100 snippets) | 44/100 (44.00%, parsed 100) | 12/100 (12.00%, parsed 100) | -32.00% |
| `cve_triage_cot_eval` `<think>` (100 CVEs) | 3/100 (3.00%, parsed 26) | 43/100 (43.00%, parsed 95) | +40.00% |
