#!/usr/bin/env python3
"""Surgical v2.1 CWE Calibration dataset builder (Apache-2.0 / CC-BY-4.0, zero eval leakage).

Fixes the v2 CWE-134 label collapse by:
1. Freezing exact held-out eval sets and val.jsonl from ~/qwen35-sec-work/data_v2/.
2. Mapping CyberNative/Code_Vulnerability_Security_DPO (v1 only; v2 held-out) findings
   to canonical MITRE CWE IDs, class-balanced (max 110 per CWE) across 60% concise CWE
   identification and 40% full audit + CWE + secure patch format.
3. Adding canonical MITRE CWE taxonomy Q&As (explicitly separating e.g. CWE-78 vs CWE-134).
4. Mixing a deterministic anti-forgetting replay set (pentest, CVE triage rich/concise,
   Turkish CoT, Hermes tool-calling) from data_v2/train.jsonl.
"""

import hashlib
import json
import os
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from datasets import load_dataset

SEED = 42
MAX_TOTAL_CHARS = 7500
MAX_PER_CWE = 110

SYSTEM_APPSEC = (
    "You are an expert Application Security Engineer and Bug Bounty Triage Specialist. "
    "Analyze vulnerabilities rigorously from first principles, identify root causes and CWEs, "
    "assess real-world impact and CVSS severity accurately, and provide minimal, production-safe remediations."
)

# Ordered from specific vulnerability sinks to broader categories
CWE_RULES = [
    (r"sql injection|sqli", "CWE-89", "Improper Neutralization of Special Elements used in an SQL Command ('SQL Injection')"),
    (r"xss|cross-site scripting", "CWE-79", "Improper Neutralization of Input During Web Page Generation ('Cross-site Scripting')"),
    (r"command injection|os command|shell injection|arbitrary command|subprocess.*shell\s*=\s*true", "CWE-78", "Improper Neutralization of Special Elements used in an OS Command ('OS Command Injection')"),
    (r"path traversal|directory traversal|arbitrary file read|arbitrary file write|arbitrary file", "CWE-22", "Improper Limitation of a Pathname to a Restricted Directory ('Path Traversal')"),
    (r"format string", "CWE-134", "Use of Externally-Controlled Format String"),
    (r"deserializ|pickle|yaml\.load|unserialize|marshal\.loads", "CWE-502", "Deserialization of Untrusted Data"),
    (r"code injection|eval\(|exec\(|arbitrary code execution|dynamic code", "CWE-94", "Improper Control of Generation of Code ('Code Injection')"),
    (r"use after free|use-after-free|dangling pointer", "CWE-416", "Use After Free"),
    (r"double free", "CWE-415", "Double Free"),
    (r"null pointer|null dereference|nullptr|nil pointer|forced unwrapping|optional value", "CWE-476", "NULL Pointer Dereference"),
    (r"memory leak|not freed|resource leak", "CWE-401", "Missing Release of Memory after Effective Lifetime"),
    (r"out-of-bounds read|buffer over-read", "CWE-125", "Out-of-bounds Read"),
    (r"buffer overflow|out-of-bounds write|stack overflow|heap overflow", "CWE-120", "Buffer Copy without Checking Size of Input ('Classic Buffer Overflow')"),
    (r"bounds check|array bounds|out-of-bounds", "CWE-119", "Improper Restriction of Operations within the Bounds of a Memory Buffer"),
    (r"integer overflow|arithmetic overflow", "CWE-190", "Integer Overflow or Wraparound"),
    (r"uninitialized", "CWE-457", "Use of Uninitialized Variable"),
    (r"race condition|toctou|thread safety|data race", "CWE-362", "Concurrent Execution using Shared Resource with Improper Synchronization ('Race Condition')"),
    (r"hardcoded|hard-coded|plaintext password|embedded credential|secret key", "CWE-798", "Use of Hard-coded Credentials"),
    (r"weak crypto|md5|sha1|des\b|weak hash|ecb|insecure cipher", "CWE-327", "Use of a Broken or Risky Cryptographic Algorithm"),
    (r"insecure random|predictable random|prng|math\.random", "CWE-330", "Use of Insufficiently Random Values"),
    (r"ssrf|server-side request forgery", "CWE-918", "Server-Side Request Forgery (SSRF)"),
    (r"xxe|xml external entity", "CWE-611", "Improper Restriction of XML External Entity Reference"),
    (r"csrf|cross-site request forgery", "CWE-352", "Cross-Site Request Forgery (CSRF)"),
    (r"open redirect|unvalidated redirect", "CWE-601", "URL Redirection to Untrusted Site ('Open Redirect')"),
    (r"ldap injection", "CWE-90", "Improper Neutralization of Special Elements used in an LDAP Query ('LDAP Injection')"),
    (r"xpath injection", "CWE-643", "Improper Neutralization of Data within XPath Expressions ('XPath Injection')"),
    (r"improper authentication|missing authentication|broken auth|bypass auth", "CWE-287", "Improper Authentication"),
    (r"authorization|access control|privilege escalation|idor", "CWE-862", "Missing Authorization"),
    (r"sensitive data|information exposure|error message|stack trace|logging sensitive", "CWE-200", "Exposure of Sensitive Information to an Unauthorized Actor"),
    (r"redos|regular expression denial|denial of service|infinite loop|resource exhaustion", "CWE-400", "Uncontrolled Resource Consumption"),
    (r"type confusion|unchecked cast|type conversion|type assertion|type safety", "CWE-704", "Incorrect Type Conversion or Cast"),
    (r"unhandled exception|exception handling|error handling|panic", "CWE-755", "Improper Handling of Exceptional Conditions"),
    (r"improper input validation|lack of input validation|unvalidated input|sanitiz", "CWE-20", "Improper Input Validation"),
]

MITRE_TAXONOMY_QA = [
    ("CWE-20", "Improper Input Validation", "Missing validation of attacker-controlled inputs before use, enabling downstream parsing, logic, or boundary flaws."),
    ("CWE-22", "Path Traversal", "Concatenating or resolving untrusted paths (e.g., `../`) without canonicalization and base-directory containment, allowing arbitrary file access."),
    ("CWE-78", "OS Command Injection", "Passing unsanitized user input into a shell or OS command (such as `os.system`, `subprocess(..., shell=True)`, `exec`, or `Runtime.exec`), unlike CWE-134 which is strictly format strings."),
    ("CWE-79", "Cross-site Scripting (XSS)", "Rendering or interpolating untrusted input into HTML/DOM contexts without context-aware encoding or escaping."),
    ("CWE-89", "SQL Injection", "Building SQL queries via string concatenation or formatting rather than parameterized prepared statements."),
    ("CWE-90", "LDAP Injection", "Interpolating unsanitized user input into LDAP filter expressions."),
    ("CWE-94", "Code Injection", "Passing attacker-controlled strings into dynamic code evaluators (`eval`, `exec`, dynamic template/script execution)."),
    ("CWE-119", "Improper Restriction of Operations within the Bounds of a Memory Buffer", "Reading or writing memory outside intended buffer boundaries due to missing bounds checks."),
    ("CWE-120", "Buffer Copy without Checking Size of Input (Classic Buffer Overflow)", "Copying input into a fixed-size buffer (`strcpy`, `gets`, `sprintf`, `memcpy` with untrusted length) without size verification."),
    ("CWE-125", "Out-of-bounds Read", "Reading memory past the end or before the beginning of an allocated buffer, leading to crashes or memory disclosure."),
    ("CWE-134", "Use of Externally-Controlled Format String", "Passing untrusted input directly as the format string argument to `printf(user)`, `sprintf`, or `syslog`; do NOT confuse this with CWE-78 (OS command injection) or CWE-89 (SQL injection)."),
    ("CWE-190", "Integer Overflow or Wraparound", "Arithmetic on integer sizes or offsets wrapping past max/min bounds, often corrupting subsequent allocation or bounds checks."),
    ("CWE-200", "Exposure of Sensitive Information to an Unauthorized Actor", "Exposing secrets, PII, internal memory, or sensitive state to unauthorized users."),
    ("CWE-209", "Generation of Error Message Containing Sensitive Information", "Returning raw stack traces, SQL errors, or internal file paths in user-facing responses."),
    ("CWE-287", "Improper Authentication", "Allowing identity spoofing or authentication bypass via missing verification, weak tokens, or broken login checks."),
    ("CWE-295", "Improper Certificate Validation", "Disabling TLS/SSL certificate or hostname verification (e.g., `verify=False`, `InsecureSkipVerify: true`)."),
    ("CWE-319", "Cleartext Transmission of Sensitive Information", "Sending credentials, tokens, or sensitive payloads over unencrypted HTTP/TCP channels."),
    ("CWE-327", "Use of a Broken or Risky Cryptographic Algorithm", "Using broken algorithms like MD5, SHA-1, DES, RC4, or ECB mode for security-sensitive operations."),
    ("CWE-328", "Use of Weak Hash", "Hashing passwords or integrity tokens with fast or collision-vulnerable digests instead of Argon2/bcrypt/SHA-256+."),
    ("CWE-330", "Use of Insufficiently Random Values", "Using non-cryptographic PRNGs (`random`, `Math.random`, `rand()`) for tokens, keys, nonces, or session IDs."),
    ("CWE-352", "Cross-Site Request Forgery (CSRF)", "Accepting state-changing authenticated browser requests without anti-CSRF tokens or strict origin validation."),
    ("CWE-362", "Race Condition", "Concurrent access to shared state or TOCTOU filesystem checks without proper locking or atomic primitives."),
    ("CWE-400", "Uncontrolled Resource Consumption", "Allowing unbounded allocations, loops, file sizes, or requests that exhaust CPU/memory/disk (DoS)."),
    ("CWE-401", "Missing Release of Memory after Effective Lifetime", "Allocating heap memory or resources without freeing them on all execution/error paths."),
    ("CWE-415", "Double Free", "Calling `free()` more than once on the same pointer, corrupting heap metadata."),
    ("CWE-416", "Use After Free", "Dereferencing or using a pointer after its underlying memory has been freed."),
    ("CWE-434", "Unrestricted Upload of File with Dangerous Type", "Accepting uploaded executables/scripts without strict content-type, extension, and storage isolation checks."),
    ("CWE-476", "NULL Pointer Dereference", "Dereferencing a pointer or optional reference that may be NULL/None/nil without checking first."),
    ("CWE-502", "Deserialization of Untrusted Data", "Deserializing untrusted streams with unsafe loaders (`pickle.loads`, `yaml.load`, Java `ObjectInputStream`, PHP `unserialize`)."),
    ("CWE-532", "Insertion of Sensitive Information into Log File", "Writing passwords, API keys, JWTs, or PII into application logs."),
    ("CWE-601", "Open Redirect", "Redirecting users to an attacker-supplied URL without an allowlist of trusted destinations."),
    ("CWE-611", "Improper Restriction of XML External Entity Reference (XXE)", "Parsing XML with external entity resolution / DTDs enabled, allowing file disclosure or SSRF."),
    ("CWE-639", "Authorization Bypass Through User-Controlled Key (IDOR)", "Using client-supplied object IDs directly in database/resource lookups without verifying ownership/authorization."),
    ("CWE-787", "Out-of-bounds Write", "Writing data past the end or before the start of an allocated memory buffer."),
    ("CWE-798", "Use of Hard-coded Credentials", "Embedding static passwords, API tokens, or cryptographic secrets directly inside source code."),
    ("CWE-862", "Missing Authorization", "Failing to enforce an authorization/permission check on a sensitive endpoint or action."),
    ("CWE-863", "Incorrect Authorization", "Performing an authorization check that uses flawed logic or insufficient scope validation."),
    ("CWE-915", "Improperly Controlled Modification of Dynamically-Determined Object Attributes", "Mass assignment or prototype pollution modifying internal attributes via untrusted input keys."),
    ("CWE-918", "Server-Side Request Forgery (SSRF)", "Making server-side HTTP/network requests to user-supplied URLs/hosts without allowlisting or blocking internal metadata IPs."),
    ("CWE-1321", "Improperly Controlled Modification of Object Prototype Attributes ('Prototype Pollution')", "Merging untrusted JSON keys like `__proto__` or `constructor.prototype` into JavaScript objects."),
    ("CWE-1333", "Inefficient Regular Expression Complexity (ReDoS)", "Using catastrophically backtracking regex patterns on untrusted input strings."),
]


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
    return inter / float(len(a | b)) if inter else 0.0


def total_chars(messages: list[dict]) -> int:
    return sum(len(str(m.get("content", ""))) for m in messages)


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def infer_cwe(vuln: str, rej: str) -> tuple[str, str] | None:
    text = f"{vuln} || {rej[:400]}".lower()
    for pat, cwe, name in CWE_RULES:
        if re.search(pat, text):
            return cwe, name
    return None


def main():
    v2_dir = Path(os.environ.get("DATA_V2_DIR", os.path.expanduser("~/qwen35-sec-work/data_v2")))
    out_dir = Path(os.environ.get("DATA_V21_DIR", os.path.expanduser("~/qwen35-sec-work/data_v21")))
    win_reports = Path(os.environ.get("REPORTS_DIR", str(Path(__file__).resolve().parent.parent / "reports")))
    out_dir.mkdir(parents=True, exist_ok=True)
    win_reports.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Copying frozen evals & val.jsonl from {v2_dir} -> {out_dir}...")
    for fn in ("eval_pentest.jsonl", "eval_code_audit.jsonl", "eval_cve_triage.jsonl", "val.jsonl"):
        shutil.copy2(v2_dir / fn, out_dir / fn)

    eval_pentest = load_jsonl(out_dir / "eval_pentest.jsonl")
    eval_code = load_jsonl(out_dir / "eval_code_audit.jsonl")
    eval_cve = load_jsonl(out_dir / "eval_cve_triage.jsonl")

    exact_q = {norm_text(r.get("question", "")) for r in eval_pentest if r.get("question")}
    ngram_sets = [word_ngrams(q, 4) for q in exact_q]
    code_holdout_hashes = set()
    for r in eval_code:
        for fld in ("rejected", "chosen"):
            t = str(r.get(fld, "")).strip()
            if t:
                code_holdout_hashes.add(sha256_norm(t))
    eval_cve_ids = {str(r.get("id", "")).strip() for r in eval_cve if r.get("id")}

    print("[2/4] Building class-balanced MITRE CWE calibration examples from CyberNative v1...")
    ds_v1 = load_dataset("CyberNative/Code_Vulnerability_Security_DPO", split="train")
    by_cwe: dict[str, list[dict]] = defaultdict(list)
    holdout_skipped = 0
    unmapped = 0

    for idx, row in enumerate(ds_v1):
        lang = str(row.get("lang", "")).strip() or "code"
        vuln = str(row.get("vulnerability", "")).strip()
        chs = str(row.get("chosen", "")).strip()
        rej = str(row.get("rejected", "")).strip()
        if not rej or not chs or not vuln or rej == chs:
            continue
        if sha256_norm(rej) in code_holdout_hashes or sha256_norm(chs) in code_holdout_hashes:
            holdout_skipped += 1
            continue
        inferred = infer_cwe(vuln, rej)
        if not inferred:
            unmapped += 1
            continue
        cwe, cwe_name = inferred
        by_cwe[cwe].append(
            {
                "idx": idx,
                "lang": lang,
                "vuln": vuln,
                "rej": rej,
                "chs": chs,
                "cwe": cwe,
                "cwe_name": cwe_name,
            }
        )

    rng = random.Random(SEED)
    cwe_records = []
    cwe_dist = Counter()
    for cwe, items in sorted(by_cwe.items()):
        rng.shuffle(items)
        kept = items[:MAX_PER_CWE]
        for j, it in enumerate(kept):
            if (j % 5) < 3:  # 60% concise CWE + root-cause
                msgs = [
                    {"role": "system", "content": SYSTEM_APPSEC},
                    {
                        "role": "user",
                        "content": (
                            f"Identify the primary CWE ID (e.g., CWE-79) and root cause in 1-2 sentences "
                            f"for this vulnerable {it['lang']} code:\n\n{it['rej']}"
                        ),
                    },
                    {
                        "role": "assistant",
                        "content": f"**Primary CWE ID:** {it['cwe']} ({it['cwe_name']})\n\n**Root Cause:** {it['vuln']}",
                    },
                ]
                src = "code_cwe_concise"
            else:  # 40% full audit + CWE + patch
                msgs = [
                    {"role": "system", "content": SYSTEM_APPSEC},
                    {
                        "role": "user",
                        "content": (
                            f"Audit the following {it['lang']} snippet for security vulnerabilities, "
                            f"identify the CWE/root cause, and provide a secure patched version.\n\n{it['rej']}"
                        ),
                    },
                    {
                        "role": "assistant",
                        "content": (
                            f"### Vulnerability Analysis\n"
                            f"- **Language:** {it['lang']}\n"
                            f"- **Primary CWE:** {it['cwe']} ({it['cwe_name']})\n"
                            f"- **Root Cause:** {it['vuln']}\n\n"
                            f"### Secure Remediation\n{it['chs']}"
                        ),
                    },
                ]
                src = "code_cwe_patch"

            if total_chars(msgs) <= MAX_TOTAL_CHARS:
                cwe_records.append(
                    {
                        "source": src,
                        "cwe": it["cwe"],
                        "code_hashes": [sha256_norm(it["rej"]), sha256_norm(it["chs"])],
                        "messages": msgs,
                    }
                )
                cwe_dist[it["cwe"]] += 1

    # Add canonical MITRE CWE taxonomy Q&As
    tax_records = []
    for cwe, cname, desc in MITRE_TAXONOMY_QA:
        tax_records.append(
            {
                "source": "mitre_cwe_taxonomy",
                "cwe": cwe,
                "messages": [
                    {"role": "system", "content": SYSTEM_APPSEC},
                    {
                        "role": "user",
                        "content": f"In AppSec code auditing, what is {cwe} ({cname}) and what is its root cause?",
                    },
                    {
                        "role": "assistant",
                        "content": f"**{cwe} — {cname}:** {desc}",
                    },
                ],
            }
        )
        cwe_dist[cwe] += 1

    # Extra explicit disambiguation pair for CWE-78 vs CWE-134
    tax_records.append(
        {
            "source": "mitre_cwe_taxonomy",
            "cwe": "CWE-78",
            "messages": [
                {"role": "system", "content": SYSTEM_APPSEC},
                {
                    "role": "user",
                    "content": "What is the exact difference between CWE-78 and CWE-134 during Python/C security code audits?",
                },
                {
                    "role": "assistant",
                    "content": (
                        "**CWE-78 (OS Command Injection)** applies whenever untrusted input reaches shell or OS command execution "
                        "(e.g., `subprocess.run(..., shell=True)`, `os.system()`, `popen()`), even if constructed with Python f-strings. "
                        "**CWE-134 (Use of Externally-Controlled Format String)** applies only when untrusted input is passed directly as a format string "
                        "(e.g., `printf(user_input)`, `user_fmt.format(...)`)."
                    ),
                },
            ],
        }
    )

    print("[3/4] Sampling anti-forgetting replay set from data_v2/train.jsonl...")
    v2_train = load_jsonl(v2_dir / "train.jsonl")
    replay_targets = {
        "pentesting_explanations": 350,
        "circl_cve_triage_rich": 350,
        "circl_cve_triage_concise": 250,
        "turkish_cot": 200,
        "hermes_tool_calling": 150,
    }
    by_src = defaultdict(list)
    for r in v2_train:
        if r.get("source") in replay_targets:
            by_src[r["source"]].append(r)

    replay_records = []
    for src, cap in replay_targets.items():
        pool = by_src[src]
        rng.shuffle(pool)
        replay_records.extend(pool[:cap])

    print("[4/4] Deduplicating & verifying strict 0 eval leakage...")
    all_raw = cwe_records + tax_records + replay_records
    seen_prompts = set()
    final_rows = []
    dups_dropped = 0
    post_contam_overlap = 0

    for rec in all_raw:
        msgs = rec["messages"]
        first_user = next((m["content"] for m in msgs if m["role"] == "user"), "")
        key = sha256_norm(first_user)
        if key in seen_prompts:
            dups_dropped += 1
            continue
        if norm_text(first_user.split("\n\n")[0]) in exact_q:
            post_contam_overlap += 1
            continue
        if any(h in code_holdout_hashes for h in rec.get("code_hashes", [])):
            post_contam_overlap += 1
            continue
        # Check if any CVE ID from eval_cve_ids leaked into user prompt
        cve_hit = re.findall(r"CVE-\d{4}-\d+", first_user)
        if any(cid in eval_cve_ids for cid in cve_hit):
            post_contam_overlap += 1
            continue
        # Double-check pentest 4-gram Jaccard for replay safety
        if rec.get("source") == "pentesting_explanations":
            q_ng = word_ngrams(first_user.split("\n\n")[0], 4)
            if any(jaccard(q_ng, ev) >= 0.50 for ev in ngram_sets):
                post_contam_overlap += 1
                continue

        seen_prompts.add(key)
        final_rows.append({"source": rec["source"], "messages": msgs})

    assert post_contam_overlap == 0, f"Eval leakage detected: {post_contam_overlap}"

    rng.shuffle(final_rows)
    write_jsonl(out_dir / "train.jsonl", final_rows)

    src_counts = Counter(r["source"] for r in final_rows)
    stats = {
        "dataset_version": "v2.1_cwe_calibration",
        "train_total": len(final_rows),
        "val_total": len(load_jsonl(out_dir / "val.jsonl")),
        "eval_pentest_total": len(eval_pentest),
        "eval_code_audit_total": len(eval_code),
        "eval_cve_triage_total": len(eval_cve),
        "train_by_source": dict(src_counts),
        "distinct_cwes": len(cwe_dist),
        "cwe_distribution": dict(cwe_dist.most_common()),
        "holdout_skipped": holdout_skipped,
        "unmapped_code_rows": unmapped,
        "duplicates_dropped": dups_dropped,
        "final_eval_overlap": post_contam_overlap,
        "licenses": ["Apache-2.0", "CC-BY-4.0"],
    }

    for p in (out_dir / "dataset_v21_stats.json", win_reports / "dataset_v21_stats.json"):
        with open(p, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)

    print("DATASET_V21_BUILD_DONE:")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
