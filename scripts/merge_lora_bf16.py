#!/usr/bin/env python3
"""Lossless shard-by-shard BF16 LoRA merge for Qwen3.5-9B AppSec v2.1.

Designed for 11 GiB WSL2 RAM: loads one safetensors shard (~5 GiB) at a time,
applies exact rsLoRA scaling (alpha / sqrt(r)) in float32, verifies finiteness
and non-zero delta, casts back to original BF16 dtype, and saves cleanly.
"""

import argparse
import gc
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


DEFAULT_BASE_DIR = (
    "/home/pose/qwen35-sec-work/hf_cache/hub/models--unsloth--Qwen3.5-9B/"
    "snapshots/005429cee5cb648998cf2b70eebdd83175989c9a"
)
DEFAULT_ADAPTER_DIR = "/home/pose/qwen35-sec-work/outputs/qwen35-9b-appsec-v21/final_lora"
DEFAULT_OUT_DIR = "/home/pose/qwen35-sec-work/exports/qwen35-9b-appsec-v21-merged"


def build_lora_pairs(adapter_dir: Path) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], float]:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    use_rslora = bool(cfg.get("use_rslora", False))
    scale = (alpha / math.sqrt(r)) if use_rslora else (alpha / r)
    print(f"MERGE_SCALE={scale:.15f} (r={r}, lora_alpha={alpha}, use_rslora={use_rslora})")

    ad_weights = load_file(str(adapter_dir / "adapter_model.safetensors"), device="cpu")
    a_map: dict[str, torch.Tensor] = {}
    b_map: dict[str, torch.Tensor] = {}
    for k, v in ad_weights.items():
        stem = k
        if stem.startswith("base_model.model."):
            stem = stem[len("base_model.model."):]
        if stem.endswith(".lora_A.weight"):
            base_key = stem[: -len(".lora_A.weight")] + ".weight"
            a_map[base_key] = v
        elif stem.endswith(".lora_B.weight"):
            base_key = stem[: -len(".lora_B.weight")] + ".weight"
            b_map[base_key] = v
        else:
            raise ValueError(f"Unexpected adapter tensor key: {k}")

    if set(a_map.keys()) != set(b_map.keys()):
        raise RuntimeError("Mismatch between lora_A and lora_B keys")

    pairs = {k: (a_map[k], b_map[k]) for k in sorted(a_map.keys())}
    print(f"LOADED_LORA_PAIRS={len(pairs)}")
    return pairs, scale


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-dir", default=DEFAULT_BASE_DIR)
    p.add_argument("--adapter-dir", default=DEFAULT_ADAPTER_DIR)
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    args = p.parse_args()

    base_dir = Path(args.base_dir)
    adapter_dir = Path(args.adapter_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs, scale = build_lora_pairs(adapter_dir)

    idx_path = base_dir / "model.safetensors.index.json"
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx_data["weight_map"]

    missing_keys = [k for k in pairs if k not in weight_map]
    if missing_keys:
        raise RuntimeError(f"Adapter keys missing in base weight_map: {missing_keys[:5]}")

    shard_to_keys: dict[str, list[str]] = defaultdict(list)
    for k, shard in weight_map.items():
        shard_to_keys[shard].append(k)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"MERGE_DEVICE={dev}")

    applied_count = 0
    for shard_name in sorted(shard_to_keys.keys()):
        shard_path = base_dir / shard_name
        out_shard_path = out_dir / shard_name
        print(f"Loading shard {shard_name} ...")
        tensors = load_file(str(shard_path), device="cpu")

        shard_applied = 0
        for k in shard_to_keys[shard_name]:
            if k not in pairs:
                continue
            w = tensors[k]
            orig_dtype = w.dtype
            a, b = pairs[k]
            with torch.no_grad():
                delta = (b.to(dev, dtype=torch.float32) @ a.to(dev, dtype=torch.float32)) * scale
                delta_norm = float(delta.norm().item())
                if not math.isfinite(delta_norm) or delta_norm <= 0.0:
                    raise RuntimeError(f"Invalid LoRA delta for {k}: norm={delta_norm}")
                merged = w.to(dev, dtype=torch.float32) + delta
                if not torch.isfinite(merged).all():
                    raise RuntimeError(f"Non-finite merged weight detected in {k}")
                tensors[k] = merged.to(dtype=orig_dtype).cpu().contiguous()
                del delta, merged
            shard_applied += 1
            applied_count += 1

        save_file(tensors, str(out_shard_path), metadata={"format": "pt"})
        print(f"  Saved {out_shard_path.name} (merged_tensors={shard_applied})")
        del tensors
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if applied_count != len(pairs):
        raise RuntimeError(f"Applied {applied_count} != expected {len(pairs)}")

    # Copy all non-safetensors metadata/tokenizer files (resolving HF cache symlinks)
    copied = []
    for item in sorted(base_dir.iterdir()):
        if item.name.endswith(".safetensors"):
            continue
        if item.is_file() or item.is_symlink():
            shutil.copy2(item.resolve(), out_dir / item.name, follow_symlinks=True)
            copied.append(item.name)

    print(f"COPIED_META_FILES={len(copied)}: {copied}")
    print(f"MERGE_COMPLETE: applied={applied_count}/{len(pairs)}, out_dir={out_dir}")


if __name__ == "__main__":
    main()
