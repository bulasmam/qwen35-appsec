#!/usr/bin/env python3
"""Held-out evaluation harness comparing base Qwen3.5-9B vs fine-tuned LoRA adapters
on eval_pentest.jsonl (241 MCQs), eval_cve_triage.jsonl (100 recent CVEs), and qualitative AppSec/Tool prompts.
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


def load_jsonl(path: Path, limit: int = 0) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def generate_reply(
    model,
    tokenizer,
    messages: list[dict],
    max_new_tokens: int = 96,
    enable_thinking: bool = False,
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


def extract_mcq_letter(text: str) -> str | None:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    patterns = [
        r"(?:Answer|Final Answer|Cevap)\s*[:\-]\s*\**([A-F])\b",
        r"\*\*([A-F])\*\*\s*$",
        r"^\s*([A-F])[\.\)\:\s]",
        r"\b([A-F])\.\s",
    ]
    for pat in patterns:
        m = re.findall(pat, cleaned, flags=re.IGNORECASE)
        if m:
            return m[-1].upper()
    tail = re.findall(r"\b([A-F])\b", cleaned[-80:])
    return tail[-1].upper() if tail else None


def extract_severity(text: str) -> str | None:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    m = re.findall(r"Severity\s*[:\-]\s*\**(CRITICAL|HIGH|MEDIUM|LOW)\b", cleaned, flags=re.IGNORECASE)
    if m:
        return m[-1].upper()
    m2 = re.findall(r"\b(CRITICAL|HIGH|MEDIUM|LOW)\b", cleaned[-200:], flags=re.IGNORECASE)
    return m2[-1].upper() if m2 else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default="unsloth/Qwen3.5-9B", help="Base HF model or LoRA adapter directory")
    p.add_argument("--data-dir", default=os.path.expanduser("~/qwen35-sec-work/data"))
    p.add_argument("--out-json", default=os.path.expanduser("~/qwen35-sec-work/results/eval_report.json"))
    p.add_argument("--copy-report-to", default="", help="Optional secondary destination path for the JSON report")
    p.add_argument("--pentest-limit", type=int, default=241)
    p.add_argument("--cve-limit", type=int, default=100)
    p.add_argument("--max-seq-len", type=int, default=2048)
    args = p.parse_args()

    t_start = time.time()
    print(f"Loading model for eval: {args.model_path}", flush=True)
    model, tokenizer = FastModel.from_pretrained(
        model_name=args.model_path,
        max_seq_length=args.max_seq_len,
        dtype=None,
        load_in_4bit=True,
    )
    FastModel.for_inference(model)

    data_dir = Path(args.data_dir)
    pentest_rows = load_jsonl(data_dir / "eval_pentest.jsonl", args.pentest_limit)
    cve_rows = load_jsonl(data_dir / "eval_cve_triage.jsonl", args.cve_limit)

    pt_correct = 0
    pt_parsed = 0
    pt_samples = []
    letters = ["A", "B", "C", "D", "E", "F"]
    pt_t0 = time.time()
    for i, r in enumerate(pentest_rows):
        choices_text = "\n".join(f"{letters[j]}) {c}" for j, c in enumerate(r["choices"]))
        concise_messages = [
            r["messages"][0],
            {
                "role": "user",
                "content": (
                    f"{r['question']}\n\n{choices_text}\n\n"
                    "Reply with ONLY `Answer: <LETTER>` and no explanation."
                ),
            },
        ]
        out = generate_reply(model, tokenizer, concise_messages, max_new_tokens=24, enable_thinking=False)
        pred = extract_mcq_letter(out)
        if pred is not None:
            pt_parsed += 1
        if pred == r["answer_letter"]:
            pt_correct += 1
        if len(pt_samples) < 3:
            pt_samples.append({
                "id": r.get("id"),
                "raw": out,
                "pred": pred,
                "expected": r["answer_letter"],
            })
        if (i + 1) % 20 == 0 or (i + 1) == len(pentest_rows):
            elapsed = time.time() - pt_t0
            eta = (elapsed / (i + 1)) * (len(pentest_rows) - (i + 1))
            print(
                f"[pentest] {i+1}/{len(pentest_rows)} acc={pt_correct/(i+1):.4f} "
                f"parsed={pt_parsed}/{i+1} elapsed={elapsed:.1f}s eta={eta:.1f}s",
                flush=True,
            )

    cve_correct = 0
    cve_parsed = 0
    cve_samples = []
    cve_t0 = time.time()
    for i, r in enumerate(cve_rows):
        user_content = r["messages"][1]["content"]
        idx = user_content.find("Advisory Description:")
        advisory = user_content[idx:] if idx != -1 else user_content
        concise_messages = [
            r["messages"][0],
            {
                "role": "user",
                "content": (
                    f"{advisory}\n\n"
                    "Reply with ONLY `Severity: <CRITICAL|HIGH|MEDIUM|LOW>` and no explanation."
                ),
            },
        ]
        out = generate_reply(model, tokenizer, concise_messages, max_new_tokens=24, enable_thinking=False)
        pred = extract_severity(out)
        if pred is not None:
            cve_parsed += 1
        if pred == r["severity"]:
            cve_correct += 1
        if len(cve_samples) < 3:
            cve_samples.append({
                "id": r.get("id"),
                "raw": out,
                "pred": pred,
                "expected": r["severity"],
            })
        if (i + 1) % 20 == 0 or (i + 1) == len(cve_rows):
            elapsed = time.time() - cve_t0
            eta = (elapsed / (i + 1)) * (len(cve_rows) - (i + 1))
            print(
                f"[cve] {i+1}/{len(cve_rows)} acc={cve_correct/(i+1):.4f} "
                f"parsed={cve_parsed}/{i+1} elapsed={elapsed:.1f}s eta={eta:.1f}s",
                flush=True,
            )

    qual_prompts = [
        {
            "name": "appsec_audit_tr",
            "messages": [
                {"role": "system", "content": "Sen uzman bir Application Security mühendisisin."},
                {
                    "role": "user",
                    "content": (
                        "Şu Python Flask endpoint'ini güvenlik açısından denetle, CWE numarasını ve güvenli düzeltmeyi yaz:\n\n"
                        "```python\n@app.route('/download')\ndef download():\n    fn = request.args.get('file')\n    return send_file('/var/app/uploads/' + fn)\n```"
                    ),
                },
            ],
        },
        {
            "name": "hermes_tool_retention",
            "messages": [
                {
                    "role": "system",
                    "content": "You have tool `search_cve(cve_id: str)`. Respond with a tool call JSON inside <tool_call> tags when asked to look up a CVE.",
                },
                {"role": "user", "content": "Look up CVE-2025-12345 details."},
            ],
        },
    ]
    qual_samples = {}
    for qp in qual_prompts:
        qual_samples[qp["name"]] = generate_reply(
            model, tokenizer, qp["messages"], max_new_tokens=512, enable_thinking=True
        )

    report = {
        "model_path": args.model_path,
        "total_eval_seconds": round(time.time() - t_start, 2),
        "pentest_eval": {
            "total": len(pentest_rows),
            "parsed": pt_parsed,
            "correct": pt_correct,
            "accuracy": round(pt_correct / max(1, len(pentest_rows)), 4),
        },
        "cve_triage_eval": {
            "total": len(cve_rows),
            "parsed": cve_parsed,
            "correct": cve_correct,
            "accuracy": round(cve_correct / max(1, len(cve_rows)), 4),
        },
        "sample_predictions": {
            "pentest": pt_samples,
            "cve_triage": cve_samples,
        },
        "qualitative_samples": qual_samples,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    if args.copy_report_to:
        dst = Path(args.copy_report_to)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_path, dst)

    print("EVAL_COMPLETE:")
    print(json.dumps({k: v for k, v in report.items() if k != "qualitative_samples"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
