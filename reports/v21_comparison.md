# Qwen3.5-9B AppSec v2.1 CWE Calibration & 4-Way Benchmark Report

- **v2.1 Continuation:** From `v2/final_lora` (`lr=4e-5`, `warmup=15`, `steps=169`, `train_mins=66.3m`, `peak_vram=9.779 GB`)
- **v2.1 Avg / Last Loss:** 0.4020 / 0.4051
- **v2.1 Validation Loss Trajectory:** step 50: 0.4960, step 100: 0.4986, step 150: 0.4972, step 169: 0.4972

## Complete 4-Way Held-Out Benchmarks (Zero Eval Leakage)

| Benchmark | Base `Qwen3.5-9B` | v1 (`r=16`) | v2 (`r=32`, rsLoRA) | **v2.1 (CWE Calibrated)** | Delta (v2.1 vs Base) |
|---|---:|---:|---:|---:|---:|
| `eval_pentest` (241 MCQs) | 212/241 (87.97%) | 212/241 (87.97%) | 213/241 (88.38%) | **214/241 (88.80%)** | **+0.83%** |
| `eval_cve_triage` concise (100 CVEs) | 7/100 (7.00%) | 13/100 (13.00%) | 55/100 (55.00%) | **53/100 (53.00%)** | **+46.00%** |
| `cve_triage_cot_eval` `<think>` (100 CVEs) | 3/100 (3.00%, 26 parsed) | — | 43/100 (43.00%, 95 parsed) | **41/100 (41.00%, 95 parsed)** | **+38.00%** |
| `code_audit_cwe_eval` (100 snippets) | 44/100 (44.00%) | — | 12/100 (12.00%) | **25/100 (25.00%, 100 parsed)** | **-19.00%** |
