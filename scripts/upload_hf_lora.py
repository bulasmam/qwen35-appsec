#!/usr/bin/env python3
"""Upload Qwen3.5-9B-AppSec-v2.1 LoRA adapter (+ optional GGUF files) to Hugging Face Hub.

Validates local files and Hugging Face authentication cleanly before uploading,
stages only required release artifacts (never raw logs or training caches),
and supports --dry-run to inspect the upload manifest without network writes.
"""

import argparse
import sys
from pathlib import Path

from huggingface_hub import HfApi


ADAPTER_FILES = [
    "adapter_config.json",
    "adapter_model.safetensors",
    "chat_template.jinja",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
]

DEFAULT_ADAPTER_DIR = "/home/pose/qwen35-sec-work/outputs/qwen35-9b-appsec-v21/final_lora"
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def collect_upload_plan(
    adapter_dir: Path,
    model_card: Path,
    card_image: Path,
    gguf_dir: Path | None,
) -> list[tuple[Path, str]]:
    plan: list[tuple[Path, str]] = []

    if adapter_dir.exists():
        for fname in ADAPTER_FILES:
            fpath = adapter_dir / fname
            if not fpath.is_file():
                raise FileNotFoundError(f"Missing required adapter file: {fpath}")
            plan.append((fpath, fname))
    elif gguf_dir is None:
        raise FileNotFoundError(f"Adapter directory does not exist: {adapter_dir}")

    if not model_card.is_file():
        raise FileNotFoundError(f"Missing model card: {model_card}")
    plan.append((model_card, "README.md"))

    if card_image.is_file():
        plan.append((card_image, f"assets/{card_image.name}"))

    if gguf_dir is not None:
        if not gguf_dir.is_dir():
            raise FileNotFoundError(f"GGUF directory does not exist: {gguf_dir}")
        gguf_files = sorted(
            f for f in gguf_dir.iterdir()
            if f.is_file()
            and f.suffix == ".gguf"
            and "BF16" not in f.name
            and "Q8_0" not in f.name
        )
        if not gguf_files:
            raise FileNotFoundError(f"No release .gguf files found in {gguf_dir}")
        for gf in gguf_files:
            plan.append((gf, gf.name))

    return plan


def main():
    p = argparse.ArgumentParser(
        description="Upload Qwen3.5-9B-AppSec-v2.1 release artifacts to Hugging Face Hub."
    )
    p.add_argument("--repo-id", required=True, help="Target HF repo ID, e.g. username/Qwen3.5-9B-AppSec-v2.1")
    p.add_argument("--adapter-dir", default=DEFAULT_ADAPTER_DIR, help="Path to final_lora directory")
    p.add_argument("--gguf-dir", default=None, help="Optional directory containing Q4_K_M / Q5_K_M .gguf files")
    p.add_argument("--model-card", default=str(PROJECT_ROOT / "MODEL_CARD.md"), help="Path to MODEL_CARD.md")
    p.add_argument("--card-image", default=str(PROJECT_ROOT / "reports" / "v21_final_card.png"), help="Path to benchmark PNG")
    p.add_argument("--private", action="store_true", help="Create repo as private")
    p.add_argument("--dry-run", action="store_true", help="Verify files and print upload manifest without uploading")
    args = p.parse_args()

    plan = collect_upload_plan(
        Path(args.adapter_dir),
        Path(args.model_card),
        Path(args.card_image),
        Path(args.gguf_dir) if args.gguf_dir else None,
    )

    total_mb = sum(src.stat().st_size for src, _ in plan) / (1024 * 1024)
    print(f"Target Repo: {args.repo_id} (private={args.private})")
    print(f"Planned Files ({len(plan)}, total {total_mb:.2f} MB):")
    for src, dst in plan:
        sz_mb = src.stat().st_size / (1024 * 1024)
        print(f"  - {src.name} ({sz_mb:.2f} MB) -> {dst}")

    if args.dry_run:
        print("DRY_RUN_OK: No files uploaded.")
        return

    api = HfApi()
    try:
        who = api.whoami()
        username = who.get("name", "unknown")
        print(f"Authenticated on Hugging Face as: {username}")
    except Exception:
        print(
            "ERROR: Not authenticated with Hugging Face Hub.\n"
            "Run:\n"
            "  hf auth login\n"
            "or:\n"
            "  /home/pose/qwen35-sec-env/bin/huggingface-cli login\n"
            "and re-run this script.",
            file=sys.stderr,
        )
        sys.exit(1)

    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    for src, dst in plan:
        print(f"Uploading {dst} ...")
        api.upload_file(
            path_or_fileobj=str(src),
            path_in_repo=dst,
            repo_id=args.repo_id,
            repo_type="model",
            commit_message=f"Upload {dst} for Qwen3.5-9B-AppSec-v2.1",
        )

    print(f"UPLOAD_COMPLETE: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
