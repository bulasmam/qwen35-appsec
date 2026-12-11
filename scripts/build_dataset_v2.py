#!/usr/bin/env python3
"""Curated, license-pure (Apache-2.0 / CC-BY-4.0), zero-leakage v2 dataset builder
for Qwen3.5-9B AppSec, Bug Bounty Triage, CVE Auditing, and Hermes Tool-Calling.

Freezes the exact held-out evaluation sets from ~/qwen35-sec-work/data/ so Base, v1,
and v2 are compared strictly apples-to-apples with verified 0 overlap.
"""

import ast
import hashlib
import json
import os
import random
import re
import shutil
from collections import Counter
from pathlib import Path

from datasets import load_dataset

SEED = 42
MAX_TOTAL_CHARS = 7500
MIN_ASSISTANT_CHARS = 40
VAL_SIZE = 500

SYSTEM_APPSEC = (
    "You are an expert Application Security Engineer and Bug Bounty Triage Specialist. "
    "Analyze vulnerabilities rigorously from first principles, identify root causes and CWEs, "
    "assess real-world impact and CVSS severity accurately, and provide minimal, production-safe remediations."
)

SYSTEM_PENTEST = (
    "You are a senior security researcher specializing in authorized penetration testing, "
    "CTF problem solving, and defensive AppSec architecture. Reason step-by-step clearly before concluding."
)


def norm_text(s: str) -> str:
    s = (s or "").lower().strip()
    s = re.sub(r"[^a-z0-9çğıöşü\s]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def sha256_norm(s: str) -> str:
    return hashlib.sha256(norm_text(s).encode("utf-8")).hexdigest()


def word_ngrams(s: str, n: int = 4) -> set[tuple[str, ...]]:
    words = norm_text(s).split()
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a | b))


def has_html_junk(text: str) -> bool:
    low = text.lower()
    return any(
        tok in low
        for tok in (
            "googletagmanager",
            "<!doctype html",
            "<script type=",
            "cloudflare-static",
            "cookie policy",
        )
    )


def total_chars(messages: list[dict]) -> int:
    return sum(len(str(m.get("content", ""))) for m in messages)


def valid_chat_record(messages: list[dict], min_asst_chars: int = MIN_ASSISTANT_CHARS) -> bool:
    if not messages or len(messages) < 2:
        return False
    user_txt = ""
    asst_txt = ""
    for m in messages:
        role = m.get("role")
        content = str(m.get("content", "")).strip()
        if role not in ("system", "user", "assistant", "tool"):
            return False
        if not content and role in ("user", "assistant"):
            return False
        if has_html_junk(content):
            return False
        if role == "user":
            user_txt += content
        elif role == "assistant":
            asst_txt += content
    if len(user_txt.strip()) < 10 or len(asst_txt.strip()) < min_asst_chars:
        return False
    if total_chars(messages) > MAX_TOTAL_CHARS:
        return False
    return True


def parse_maybe_obj(val):
    if isinstance(val, (dict, list)):
        return val
    if isinstance(val, str):
        s = val.strip()
        if not s or s == "None":
            return None
        for loader in (json.loads, ast.literal_eval):
            try:
                return loader(s)
            except Exception:
                pass
    return val


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_frozen_evals(frozen_dir: Path, out_dir: Path):
    print(f"[1/6] Freezing held-out eval sets from {frozen_dir} -> {out_dir}...")
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("eval_pentest.jsonl", "eval_code_audit.jsonl", "eval_cve_triage.jsonl"):
        src = frozen_dir / fn
        if not src.exists():
            raise FileNotFoundError(f"Missing frozen eval file: {src}")
        shutil.copy2(src, out_dir / fn)

    eval_pentest = load_jsonl(out_dir / "eval_pentest.jsonl")
    eval_code = load_jsonl(out_dir / "eval_code_audit.jsonl")
    eval_cve = load_jsonl(out_dir / "eval_cve_triage.jsonl")

    exact_q = set()
    ngram_sets = []
    for r in eval_pentest:
        nq = norm_text(r.get("question", ""))
        if nq:
            exact_q.add(nq)
            ngram_sets.append(word_ngrams(nq, 4))

    code_holdout_hashes = set()
    for r in eval_code:
        for field in ("rejected", "chosen"):
            txt = str(r.get(field, "")).strip()
            if txt:
                code_holdout_hashes.add(sha256_norm(txt))

    eval_cve_ids = {str(r.get("id", "")).strip() for r in eval_cve if r.get("id")}
    print(
        f"  -> Frozen evals: pentest={len(eval_pentest)}, "
        f"code_audit={len(eval_code)}, cve_triage={len(eval_cve)}"
    )
    return eval_pentest, eval_code, eval_cve, exact_q, ngram_sets, code_holdout_hashes, eval_cve_ids


def is_contaminated_with_pentest(question: str, exact_q: set[str], ngram_sets: list[set]) -> bool:
    nq = norm_text(question)
    if not nq:
        return True
    if nq in exact_q:
        return True
    q_ng = word_ngrams(nq, 4)
    if not q_ng:
        return False
    for ev_ng in ngram_sets:
        if jaccard(q_ng, ev_ng) >= 0.50:
            return True
    return False


def build_code_audit_train(code_holdout_hashes: set[str]) -> tuple[list[dict], int]:
    print("[2/6] Loading CyberNative/Code_Vulnerability_Security_DPO (v2 kept strictly held-out)...")
    ds_v1 = load_dataset("CyberNative/Code_Vulnerability_Security_DPO", split="train")
    train_code = []
    holdout_skipped = 0

    for row in ds_v1:
        lang = str(row.get("lang", "")).strip() or "code"
        vuln = str(row.get("vulnerability", "")).strip()
        q = str(row.get("question", "")).strip()
        chs = str(row.get("chosen", "")).strip()
        rej = str(row.get("rejected", "")).strip()
        if not chs or not vuln:
            continue
        if (rej and sha256_norm(rej) in code_holdout_hashes) or (
            sha256_norm(chs) in code_holdout_hashes
        ):
            holdout_skipped += 1
            continue

        if rej and rej != chs:
            rec_a = {
                "source": "code_audit_patch",
                "code_hashes": [sha256_norm(rej), sha256_norm(chs)],
                "messages": [
                    {"role": "system", "content": SYSTEM_APPSEC},
                    {
                        "role": "user",
                        "content": (
                            f"Review the following {lang} implementation for security flaws. "
                            f"Explain the vulnerability and provide the hardened code.\n\n{rej}"
                        ),
                    },
                    {
                        "role": "assistant",
                        "content": (
                            f"### Vulnerability Analysis\n"
                            f"- **Language:** {lang}\n"
                            f"- **Finding:** {vuln}\n\n"
                            f"### Secure Remediation\n{chs}"
                        ),
                    },
                ],
            }
            if valid_chat_record(rec_a["messages"]):
                train_code.append(rec_a)

        if q:
            rec_b = {
                "source": "code_secure_impl",
                "code_hashes": [sha256_norm(chs)],
                "messages": [
                    {"role": "system", "content": SYSTEM_APPSEC},
                    {"role": "user", "content": q},
                    {
                        "role": "assistant",
                        "content": (
                            f"{chs}\n\n**Security Note:** Avoid `{vuln}` by enforcing the safe pattern shown above."
                        ),
                    },
                ],
            }
            if valid_chat_record(rec_b["messages"]):
                train_code.append(rec_b)

    rng = random.Random(SEED)
    rng.shuffle(train_code)
    train_code = train_code[:5800]
    print(f"  -> train_code={len(train_code)}, holdout_skipped={holdout_skipped}")
    return train_code, holdout_skipped


def build_pentest_reasoning(exact_q: set[str], ngram_sets: list[set]) -> tuple[list[dict], int]:
    print("[3/6] Loading theelderemo/pentesting-explanations (cap 4600) & bug-bounty-pentest-en...")
    rows = []
    contaminated_dropped = 0
    letters = ["A", "B", "C", "D", "E", "F"]

    ds_exp = load_dataset("theelderemo/pentesting-explanations", split="train")
    for row in ds_exp:
        q = str(row.get("question", "")).strip()
        if is_contaminated_with_pentest(q, exact_q, ngram_sets):
            contaminated_dropped += 1
            continue
        choices = parse_maybe_obj(row.get("choices")) or []
        expl = str(row.get("explanation", "")).strip()
        think = str(row.get("think", "")).strip()
        ans_letter = str(row.get("correct_letter", "")).strip()
        ans_choice = str(row.get("correct_choice", "")).strip()
        if not expl or len(expl) < 40:
            continue
        opts_txt = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(choices) if i < len(letters))
        user_msg = f"{q}\n\n{opts_txt}" if opts_txt else q
        if think and len(think) >= 20:
            asst_msg = f"<think>\n{think}\n</think>\n\n{expl}"
        else:
            asst_msg = expl
        if ans_letter and ans_choice:
            asst_msg += f"\n\n**Answer:** {ans_letter}. {ans_choice}"
        rec = {
            "source": "pentesting_explanations",
            "messages": [
                {"role": "system", "content": SYSTEM_PENTEST},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": asst_msg},
            ],
        }
        if valid_chat_record(rec["messages"]):
            rows.append(rec)

    rng = random.Random(SEED)
    rng.shuffle(rows)
    rows = rows[:4600]

    bb_rows = []
    try:
        ds_bb = load_dataset("AYI-NEDJIMI/bug-bounty-pentest-en", split="train")
        for row in ds_bb:
            q_text = str(row.get("question") or "").strip()
            a_text = str(row.get("answer") or "").strip()
            tech = str(row.get("technique_name") or "").strip()
            vtype = str(row.get("vulnerability_type") or "").strip()
            if q_text and a_text and not is_contaminated_with_pentest(q_text, exact_q, ngram_sets):
                rec = {
                    "source": "bugbounty_pentest_en",
                    "messages": [
                        {"role": "system", "content": SYSTEM_APPSEC},
                        {"role": "user", "content": q_text},
                        {"role": "assistant", "content": a_text},
                    ],
                }
                if valid_chat_record(rec["messages"]):
                    bb_rows.append(rec)
            elif tech:
                impact = str(row.get("impact") or "").strip()
                steps = str(row.get("exploitation_steps") or "").strip()
                rem = str(row.get("remediation") or "").strip()
                if steps and rem:
                    rec = {
                        "source": "bugbounty_pentest_en",
                        "messages": [
                            {"role": "system", "content": SYSTEM_APPSEC},
                            {
                                "role": "user",
                                "content": f"Outline authorized testing verification, impact, and remediation for `{tech}`.",
                            },
                            {
                                "role": "assistant",
                                "content": (
                                    f"### {tech}\n"
                                    f"**Impact:** {impact}\n\n"
                                    f"**Verification Steps:**\n{steps}\n\n"
                                    f"**Remediation:**\n{rem}"
                                ),
                            },
                        ],
                    }
                    if valid_chat_record(rec["messages"]):
                        bb_rows.append(rec)
            elif vtype and str(row.get("steps_to_reproduce") or "").strip():
                rec = {
                    "source": "bugbounty_pentest_en",
                    "messages": [
                        {"role": "system", "content": SYSTEM_APPSEC},
                        {
                            "role": "user",
                            "content": f"Provide a clear bug bounty triage report template for {vtype}.",
                        },
                        {
                            "role": "assistant",
                            "content": (
                                f"**Title:** {row.get('title_template')}\n\n"
                                f"**Description:** {row.get('description_template')}\n\n"
                                f"**Steps to Reproduce:** {row.get('steps_to_reproduce')}\n\n"
                                f"**Impact:** {row.get('impact_description')}\n\n"
                                f"**Remediation:** {row.get('remediation_suggestion')}"
                            ),
                        },
                    ],
                }
                if valid_chat_record(rec["messages"]):
                    bb_rows.append(rec)
    except Exception as e:
        print(f"  [warn] bug-bounty-pentest-en skipped: {e}")

    owasp_rows = []
    try:
        ds_owasp = load_dataset("Humanlearning/CyberSecurity_OWASP-sft-dataset", split="train")
        for row in ds_owasp:
            msgs = parse_maybe_obj(row.get("messages"))
            if isinstance(msgs, list):
                norm_msgs = [
                    {"role": m.get("role", "user"), "content": str(m.get("content", ""))}
                    for m in msgs
                    if isinstance(m, dict)
                ]
                if valid_chat_record(norm_msgs):
                    owasp_rows.append({"source": "owasp_sft", "messages": norm_msgs})
            if len(owasp_rows) >= 300:
                break
    except Exception as e:
        print(f"  [info] owasp-sft skipped/empty: {e}")

    combined = rows + bb_rows + owasp_rows
    print(
        f"  -> pentesting_explanations={len(rows)}, contaminated_dropped={contaminated_dropped}, "
        f"bugbounty={len(bb_rows)}, owasp={len(owasp_rows)}"
    )
    return combined, contaminated_dropped


def severity_from_score(score: float) -> str:
    if score >= 9.0:
        return "CRITICAL"
    if score >= 7.0:
        return "HIGH"
    if score >= 4.0:
        return "MEDIUM"
    if score > 0.0:
        return "LOW"
    return "NONE"


def extract_cvss(row: dict):
    for key, label in (("cvss_v4_0", "CVSS:4.0"), ("cvss_v3_1", "CVSS:3.1"), ("cvss_v3_0", "CVSS:3.0")):
        raw = row.get(key)
        if raw is None:
            continue
        if isinstance(raw, (int, float)):
            fscore = float(raw)
            if 0.0 < fscore <= 10.0:
                sev_norm = severity_from_score(fscore)
                if sev_norm in ("CRITICAL", "HIGH", "MEDIUM", "LOW"):
                    return label, fscore, sev_norm, ""
        obj = parse_maybe_obj(raw)
        if isinstance(obj, (int, float)):
            fscore = float(obj)
            if 0.0 < fscore <= 10.0:
                sev_norm = severity_from_score(fscore)
                if sev_norm in ("CRITICAL", "HIGH", "MEDIUM", "LOW"):
                    return label, fscore, sev_norm, ""
        elif isinstance(obj, dict):
            score = obj.get("baseScore") or obj.get("base_score") or obj.get("score")
            vec = obj.get("vectorString") or obj.get("vector") or ""
            sev = obj.get("baseSeverity") or obj.get("severity") or ""
            try:
                if score is not None:
                    fscore = float(score)
                    sev_norm = str(sev).upper().strip() or severity_from_score(fscore)
                    if sev_norm in ("CRITICAL", "HIGH", "MEDIUM", "LOW"):
                        return label, fscore, sev_norm, str(vec)
            except Exception:
                pass
    return None


def build_cve_triage_train(eval_cve_ids: set[str]) -> list[dict]:
    print("[4/6] Loading CIRCL/vulnerability-scores (2500 rich + 1000 concise direct-triage, disjoint from eval)...")
    ds = load_dataset("CIRCL/vulnerability-scores", split="train")
    train_cves = []
    seen = 0
    rich_count = 0
    concise_count = 0

    for row in ds:
        seen += 1
        cid = str(row.get("id", "")).strip()
        if not (cid.startswith("CVE-2024-") or cid.startswith("CVE-2025-") or cid.startswith("CVE-2026-")):
            continue
        if cid in eval_cve_ids:
            continue
        desc = str(row.get("description", "")).strip()
        if len(desc) < 100 or desc.lower().startswith("** rejected") or desc.lower().startswith("rejected reason"):
            continue
        cvss = extract_cvss(row)
        if not cvss:
            continue
        ver, score, sev, vec = cvss
        title = str(row.get("title", "")).strip()
        cpes = parse_maybe_obj(row.get("cpes"))
        cpe_hint = f"\nAffected CPEs (sample): {', '.join(map(str, cpes[:3]))}" if isinstance(cpes, list) and cpes else ""

        if rich_count < 2500:
            user_prompt = (
                f"Perform a vulnerability triage assessment for {cid}"
                + (f" ({title})" if title and title != "None" else "")
                + f". Predict the severity tier (CRITICAL/HIGH/MEDIUM/LOW), estimate the {ver} base score range & rationale, "
                f"and summarize key impact and defensive mitigation.\n\nAdvisory Description:\n{desc}{cpe_hint}"
            )
            vec_line = f"\n- **Vector:** `{vec}`" if vec else ""
            asst_resp = (
                f"<think>\n"
                f"Evaluating {cid} under {ver} based on the reported attack preconditions, privileges/interaction, and CIA impact in the advisory: "
                f"this maps to {ver} base score {score:.1f} ({sev}).\n"
                f"</think>\n\n"
                f"### Vulnerability Triage: {cid}\n"
                f"- **Severity:** {sev} ({ver} Base Score: {score:.1f}){vec_line}\n"
                f"- **Summary:** {desc[:400]}{'...' if len(desc) > 400 else ''}\n"
                f"- **Recommended Mitigation:** Upgrade affected components to the vendor-patched release, restrict network/auth exposure to the vulnerable surface, and monitor logs for exploitation attempts.\n\n"
                f"Severity: {sev}"
            )
            rec = {
                "source": "circl_cve_triage_rich",
                "cve_id": cid,
                "messages": [
                    {"role": "system", "content": SYSTEM_APPSEC},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": asst_resp},
                ],
            }
            if valid_chat_record(rec["messages"]):
                train_cves.append(rec)
                rich_count += 1
        elif concise_count < 1000:
            user_prompt = (
                f"Advisory Description:\n{desc}{cpe_hint}\n\n"
                "Reply with ONLY `Severity: <CRITICAL|HIGH|MEDIUM|LOW>` and no explanation."
            )
            rec = {
                "source": "circl_cve_triage_concise",
                "cve_id": cid,
                "messages": [
                    {"role": "system", "content": SYSTEM_APPSEC},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": f"Severity: {sev}"},
                ],
            }
            if valid_chat_record(rec["messages"], min_asst_chars=10):
                train_cves.append(rec)
                concise_count += 1
        else:
            break

    print(f"  -> scanned={seen}, rich={rich_count}, concise={concise_count}, total={len(train_cves)}")
    return train_cves


def build_hermes_tool_calling() -> list[dict]:
    print("[5/6] Loading NousResearch/hermes-function-calling-v1 (cap 1200) & Turkish-CoT (cap 2000)...")
    ds = load_dataset("NousResearch/hermes-function-calling-v1", split="train")
    role_map = {"system": "system", "human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "tool": "tool"}
    out = []
    for row in ds:
        conv = parse_maybe_obj(row.get("conversations"))
        if not isinstance(conv, list):
            continue
        msgs = []
        ok = True
        for turn in conv:
            if not isinstance(turn, dict):
                ok = False
                break
            r = role_map.get(str(turn.get("from", turn.get("role", ""))).lower())
            val = str(turn.get("value", turn.get("content", ""))).strip()
            if not r or not val:
                ok = False
                break
            if r == "tool":
                msgs.append({"role": "user", "content": f"<tool_response>\n{val}\n</tool_response>"})
            else:
                msgs.append({"role": r, "content": val})
        if not ok:
            continue
        while msgs and msgs[-1]["role"] != "assistant":
            msgs.pop()
        rec = {"source": "hermes_tool_calling", "messages": msgs}
        if valid_chat_record(msgs):
            out.append(rec)
    rng = random.Random(SEED)
    rng.shuffle(out)
    out = out[:1200]
    print(f"  -> hermes_tool_calling kept: {len(out)}")
    return out


def build_turkish_cot() -> list[dict]:
    ds = load_dataset("AlicanKiraz0/Turkish-CoT-Instruct-Dataset", split="train")
    out = []
    for row in ds:
        msgs = parse_maybe_obj(row.get("messages"))
        if not isinstance(msgs, list):
            continue
        clean = []
        for m in msgs:
            if isinstance(m, dict) and m.get("role") in ("system", "user", "assistant"):
                clean.append({"role": m["role"], "content": str(m.get("content", "")).strip()})
        if valid_chat_record(clean):
            out.append({"source": "turkish_cot", "messages": clean})
    rng = random.Random(SEED)
    rng.shuffle(out)
    out = out[:2000]
    print(f"  -> turkish_cot kept: {len(out)}")
    return out


def write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    frozen_dir = Path(os.environ.get("FROZEN_DATA_DIR", os.path.expanduser("~/qwen35-sec-work/data")))
    out_dir = Path(os.environ.get("DATA_V2_DIR", os.path.expanduser("~/qwen35-sec-work/data_v2")))
    win_reports = Path(os.environ.get("REPORTS_DIR", str(Path(__file__).resolve().parent.parent / "reports")))
    win_reports.mkdir(parents=True, exist_ok=True)

    eval_pentest, eval_code, eval_cve, exact_q, ngram_sets, code_holdout_hashes, eval_cve_ids = load_frozen_evals(
        frozen_dir, out_dir
    )
    train_code, code_holdout_skipped = build_code_audit_train(code_holdout_hashes)
    train_pentest, pentest_contam_dropped = build_pentest_reasoning(exact_q, ngram_sets)
    train_cve = build_cve_triage_train(eval_cve_ids)
    train_hermes = build_hermes_tool_calling()
    train_tr = build_turkish_cot()

    all_raw = train_code + train_pentest + train_cve + train_hermes + train_tr

    print("[6/6] Deduplicating & final zero-leakage verification...")
    seen_prompts = set()
    deduped = []
    dups_dropped = 0
    post_contam_overlap = 0

    for rec in all_raw:
        msgs = rec["messages"]
        first_user = next((m["content"] for m in msgs if m["role"] == "user"), "")
        key = sha256_norm(first_user)
        if key in seen_prompts:
            dups_dropped += 1
            continue
        if rec.get("cve_id") in eval_cve_ids:
            post_contam_overlap += 1
            continue
        if norm_text(first_user.split("\n\n")[0]) in exact_q:
            post_contam_overlap += 1
            continue
        if any(h in code_holdout_hashes for h in rec.get("code_hashes", [])):
            post_contam_overlap += 1
            continue
        seen_prompts.add(key)
        deduped.append({"source": rec["source"], "messages": msgs})

    assert post_contam_overlap == 0, f"Leakage detected: {post_contam_overlap}"

    rng = random.Random(SEED)
    rng.shuffle(deduped)
    val_rows = deduped[:VAL_SIZE]
    train_rows = deduped[VAL_SIZE:]

    write_jsonl(out_dir / "train.jsonl", train_rows)
    write_jsonl(out_dir / "val.jsonl", val_rows)

    src_counts = Counter(r["source"] for r in train_rows)
    val_counts = Counter(r["source"] for r in val_rows)
    lengths = sorted(total_chars(r["messages"]) for r in train_rows)
    stats = {
        "dataset_version": "v2",
        "train_total": len(train_rows),
        "val_total": len(val_rows),
        "eval_pentest_total": len(eval_pentest),
        "eval_code_audit_total": len(eval_code),
        "eval_cve_triage_total": len(eval_cve),
        "train_by_source": dict(src_counts),
        "val_by_source": dict(val_counts),
        "duplicates_dropped": dups_dropped,
        "code_holdout_skipped": code_holdout_skipped,
        "pentest_contamination_dropped": pentest_contam_dropped,
        "final_eval_overlap": post_contam_overlap,
        "char_len_p50": lengths[len(lengths) // 2] if lengths else 0,
        "char_len_p95": lengths[int(len(lengths) * 0.95)] if lengths else 0,
        "char_len_max": lengths[-1] if lengths else 0,
        "licenses": ["Apache-2.0", "CC-BY-4.0"],
    }

    for p in (out_dir / "dataset_v2_stats.json", win_reports / "dataset_v2_stats.json"):
        with open(p, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)

    print("DATASET_V2_BUILD_DONE:")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
