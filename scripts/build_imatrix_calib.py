#!/usr/bin/env python3
"""Build a balanced, zero-leakage multi-domain imatrix calibration corpus
strictly from train.jsonl splits (never val.jsonl or eval_*.jsonl).
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

SEED = 42
V21_TRAIN = "/home/pose/qwen35-sec-work/data_v21/train.jsonl"
V2_TRAIN = "/home/pose/qwen35-sec-work/data_v2/train.jsonl"
DEFAULT_OUT = str(Path(__file__).resolve().parent.parent / "exports" / "imatrix_calib.txt")


def format_conversation(messages: list[dict]) -> str:
    parts = []
    for m in messages:
        role = str(m.get("role", "user")).strip()
        content = str(m.get("content", "")).strip()
        if not content:
            continue
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    return "\n".join(parts)


def load_by_source(path: Path) -> dict[str, list[dict]]:
    buckets: dict[str, list[dict]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            buckets[obj.get("source", "unknown")].append(obj)
    return buckets


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--v21-train", default=V21_TRAIN)
    p.add_argument("--v2-train", default=V2_TRAIN)
    p.add_argument("--out", default=DEFAULT_OUT)
    args = p.parse_args()

    rng = random.Random(SEED)
    b21 = load_by_source(Path(args.v21_train))
    b2 = load_by_source(Path(args.v2_train))

    def sample_pool(pool: list[dict], k: int) -> list[dict]:
        if len(pool) <= k:
            return list(pool)
        return rng.sample(pool, k)

    selected: list[tuple[str, dict]] = []

    # 35 CWE code audit & patch rows from data_v21/train.jsonl
    cwe_pool = b21.get("code_cwe_patch", []) + b21.get("code_cwe_concise", [])
    for item in sample_pool(cwe_pool, 35):
        selected.append(("v21_cwe", item))

    # 30 code secure implementation / audit patch rows from data_v2/train.jsonl
    code_pool = b2.get("code_secure_impl", []) + b2.get("code_audit_patch", [])
    for item in sample_pool(code_pool, 30):
        selected.append(("v2_code", item))

    # 30 CVE triage rows (rich + concise) from data_v2/train.jsonl
    cve_pool = b2.get("circl_cve_triage_rich", []) + b2.get("circl_cve_triage_concise", [])
    for item in sample_pool(cve_pool, 30):
        selected.append(("v2_cve", item))

    # 25 Pentest & Bug Bounty explanation rows from data_v2/train.jsonl
    pt_pool = b2.get("pentesting_explanations", []) + b2.get("bugbounty_pentest_en", [])
    for item in sample_pool(pt_pool, 25):
        selected.append(("v2_pentest", item))

    # 20 Turkish CoT rows from data_v2/train.jsonl
    for item in sample_pool(b2.get("turkish_cot", []), 20):
        selected.append(("v2_turkish_cot", item))

    # 20 Hermes tool-calling rows from data_v2/train.jsonl
    for item in sample_pool(b2.get("hermes_tool_calling", []), 20):
        selected.append(("v2_hermes", item))

    rng.shuffle(selected)

    blocks = []
    for _, obj in selected:
        txt = format_conversation(obj["messages"])
        if txt:
            blocks.append(txt)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n\n".join(blocks) + "\n"
    out_path.write_text(payload, encoding="utf-8")
    kb = out_path.stat().st_size / 1024.0
    print(f"CALIB_SAVED: records={len(blocks)}, size_kb={kb:.1f}, out={out_path}")


if __name__ == "__main__":
    main()
