# Qwen3.5-9B AppSec Evaluation Comparison

- **Steps:** 752 | **Avg Train Loss:** 0.4904 | **Peak VRAM:** 12.32 GB | **Train Hours:** 2.42h

| Benchmark | Base `unsloth/Qwen3.5-9B` | Fine-Tuned (`final_lora`) | Delta |
|---|---:|---:|---:|
| `eval_pentest` (241 MCQs) | 212/241 (87.97%) | 212/241 (87.97%) | +0.00% |
| `eval_cve_triage` (100 CVEs) | 7/100 (7.00%) | 13/100 (13.00%) | +6.00% |
