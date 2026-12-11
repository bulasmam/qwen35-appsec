#!/usr/bin/env python3
"""Extended held-out evaluation harness:
1) code_audit_cwe_eval: CWE identification on held-out Code_Vulnerability_Security_DPO_v2 snippets (100 rows).
2) cve_triage_cot_eval: Native full-prompt + <think> CVSS triage on held-out CIRCL 2025-2026 CVEs (100 rows).
"""

import argparse
import json
import os
import re
import shutil
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", os.path.expanduser("~/qwen35-sec-work/hf_cache"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from unsloth import FastModel


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def generate_reply(
    model,
    tokenizer,
    messages: list[dict],
    max_new_tokens: int,
    enable_thinking: bool,
) -> str:
    try:
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    inputs = tokenizer(text=[prompt], return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
    gen_ids = out[0][inputs["input_ids"].shape[1] :]
    inner_tok = getattr(tokenizer, "tokenizer", tokenizer)
    return inner_tok.decode(gen_ids, skip_special_tokens=True).strip()


def extract_cwes(text: str) -> list[str]:
    found = re.findall(r"CWE-\d+", text or "", flags=re.IGNORECASE)
    seen = []
    for c in found:
        cu = c.upper()
        if cu not in seen:
            seen.append(cu)
    return seen


def extract_severity(text: str) -> str | None:
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()
    target = cleaned if cleaned else (text or "")
    m = re.findall(r"Severity\s*[:\-]\s*\**(CRITICAL|HIGH|MEDIUM|LOW)\b", target, flags=re.IGNORECASE)
    if m:
        return m[-1].upper()
    m2 = re.findall(r"\b(CRITICAL|HIGH|MEDIUM|LOW)\b", target[-200:], flags=re.IGNORECASE)
    return m2[-1].upper() if m2 else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default="unsloth/Qwen3.5-9B")
    p.add_argument("--data-dir", default=os.path.expanduser("~/qwen35-sec-work/data_v2"))
    p.add_argument("--out-json", default=os.path.expanduser("~/qwen35-sec-work/results/extended_eval.json"))
    p.add_argument("--copy-report-to", default="")
    p.add_argument("--cwe-limit", type=int, default=100)
    p.add_argument("--cve-limit", type=int, default=100)
    p.add_argument("--max-seq-len", type=int, default=2048)
    args = p.parse_args()

    t_start = time.time()
    print(f"Loading model for extended eval: {args.model_path}", flush=True)
    model, tokenizer = FastModel.from_pretrained(
        model_name=args.model_path,
        max_seq_length=args.max_seq_len,
        dtype=None,
        load_in_4bit=True,
    )
    FastModel.for_inference(model)

    data_dir = Path(args.data_dir)
    code_all = load_jsonl(data_dir / "eval_code_audit.jsonl")
    cwe_rows = [r for r in code_all if str(r.get("cwe", "")).strip()][: args.cwe_limit]
    cve_rows = load_jsonl(data_dir / "eval_cve_triage.jsonl")[: args.cve_limit]

    cwe_correct = 0
    cwe_parsed = 0
    cwe_samples = []
    t0 = time.time()
    for i, r in enumerate(cwe_rows):
        lang = str(r.get("lang") or "code").strip()
        expected_list = extract_cwes(str(r.get("cwe", "")))
        expected = expected_list[0] if expected_list else str(r["cwe"]).strip().upper()
        msgs = [
            r["messages"][0],
            {
                "role": "user",
                "content": (
                    f"Identify the primary CWE ID (e.g., CWE-79) and root cause in 1-2 sentences "
                    f"for this vulnerable {lang} code:\n\n{r['rejected']}"
                ),
            },
        ]
        out = generate_reply(model, tokenizer, msgs, max_new_tokens=64, enable_thinking=False)
        found = extract_cwes(out)
        if found:
            cwe_parsed += 1
        if expected in found:
            cwe_correct += 1
        if len(cwe_samples) < 3:
            cwe_samples.append({
                "id": r.get("id"),
                "expected": expected,
                "found": found,
                "raw": out,
            })
        if (i + 1) % 20 == 0 or (i + 1) == len(cwe_rows):
            el = time.time() - t0
            print(
                f"[cwe_eval] {i+1}/{len(cwe_rows)} acc={cwe_correct/(i+1):.4f} "
                f"parsed={cwe_parsed}/{i+1} elapsed={el:.1f}s",
                flush=True,
            )

    cot_correct = 0
    cot_parsed = 0
    cot_samples = []
    t1 = time.time()
    for i, r in enumerate(cve_rows):
        out = generate_reply(model, tokenizer, r["messages"], max_new_tokens=240, enable_thinking=True)
        pred = extract_severity(out)
        if pred is not None:
            cot_parsed += 1
        if pred == r["severity"]:
            cot_correct += 1
        if len(cot_samples) < 3:
            cot_samples.append({
                "id": r.get("id"),
                "expected": r["severity"],
                "pred": pred,
                "raw": out[-260:],
            })
        if (i + 1) % 20 == 0 or (i + 1) == len(cve_rows):
            el = time.time() - t1
            print(
                f"[cve_cot_eval] {i+1}/{len(cve_rows)} acc={cot_correct/(i+1):.4f} "
                f"parsed={cot_parsed}/{i+1} elapsed={el:.1f}s",
                flush=True,
            )

    report = {
        "model_path": args.model_path,
        "total_eval_seconds": round(time.time() - t_start, 2),
        "code_audit_cwe_eval": {
            "total": len(cwe_rows),
            "parsed": cwe_parsed,
            "correct": cwe_correct,
            "accuracy": round(cwe_correct / max(1, len(cwe_rows)), 4),
        },
        "cve_triage_cot_eval": {
            "total": len(cve_rows),
            "parsed": cot_parsed,
            "correct": cot_correct,
            "accuracy": round(cot_correct / max(1, len(cve_rows)), 4),
        },
        "sample_predictions": {
            "code_audit_cwe": cwe_samples,
            "cve_triage_cot": cot_samples,
        },
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    if args.copy_report_to:
        copy_path = Path(args.copy_report_to)
        copy_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_path, copy_path)

    print("EXTENDED_EVAL_COMPLETE:")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
