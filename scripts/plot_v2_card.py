#!/usr/bin/env python3
"""Render a 1600x900 dark-mode X/Twitter progress card from live v2_train.log,
dataset_v2_stats.json, and nvidia-smi telemetry.
"""

import argparse
import ast
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def ema(vals: list[float], alpha: float = 0.18) -> list[float]:
    if not vals:
        return []
    out = [vals[0]]
    for v in vals[1:]:
        out.append(alpha * v + (1.0 - alpha) * out[-1])
    return out


def parse_log(log_path: Path):
    raw = log_path.read_text(encoding="utf-8", errors="ignore")
    text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", raw)
    train_steps, train_losses = [], []
    eval_steps, eval_losses = [], []

    for m in re.findall(r"\{[^{}]*'loss'[^{}]*'epoch'[^{}]*\}", text):
        try:
            d = ast.literal_eval(m)
            step = max(1, round(float(d["epoch"]) * 996))
            loss = float(d["loss"])
            train_steps.append(step)
            train_losses.append(loss)
        except Exception:
            pass

    for m in re.findall(r"\{[^{}]*'eval_loss'[^{}]*'epoch'[^{}]*\}", text):
        try:
            d = ast.literal_eval(m)
            step = max(1, round(float(d["epoch"]) * 996))
            ev = float(d["eval_loss"])
            eval_steps.append(step)
            eval_losses.append(ev)
        except Exception:
            pass

    bars = re.findall(
        r"(\d+)%\|[^|]*\|\s*(\d+)/996\s*\[([^\]<]+)<([^,\]]+),\s*([^\]]+)\]",
        text,
    )
    if bars:
        pct, cur_step, elapsed, eta, speed = bars[-1]
        progress = {
            "pct": int(pct),
            "step": int(cur_step),
            "elapsed": elapsed.strip(),
            "eta": eta.strip(),
            "speed": speed.strip(),
        }
    else:
        last_step = train_steps[-1] if train_steps else 0
        progress = {
            "pct": round(100 * last_step / 996),
            "step": last_step,
            "elapsed": "--",
            "eta": "--",
            "speed": "--",
        }

    return train_steps, train_losses, eval_steps, eval_losses, progress


def draw_card(fig, x, y, w, h, fc="#111827", ec="#1F2937", lw=1.2, pad=0.0, r=0.014, zorder=0):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        transform=fig.transFigure,
        zorder=zorder,
    )
    fig.add_artist(patch)
    return patch


def main():
    rep_dir = Path(__file__).resolve().parent.parent / "reports"
    p = argparse.ArgumentParser()
    p.add_argument("--log", default=str(rep_dir / "v2_train.log"))
    p.add_argument("--stats", default=str(rep_dir / "dataset_v2_stats.json"))
    p.add_argument("--out", default=str(rep_dir / "v2_twitter_card.png"))
    p.add_argument("--gpu-util", default="99")
    p.add_argument("--vram-used", default="13861")
    p.add_argument("--vram-total", default="16311")
    p.add_argument("--gpu-temp", default="61")
    p.add_argument("--gpu-power", default="128")
    args = p.parse_args()

    train_steps, train_losses, eval_steps, eval_losses, prog = parse_log(Path(args.log))
    stats = json.loads(Path(args.stats).read_text(encoding="utf-8"))
    by_src = stats["train_by_source"]

    code_cnt = by_src.get("code_audit_patch", 0) + by_src.get("code_secure_impl", 0)
    pentest_cnt = by_src.get("pentesting_explanations", 0) + by_src.get("bugbounty_pentest_en", 0)
    cve_cnt = by_src.get("circl_cve_triage_rich", 0) + by_src.get("circl_cve_triage_concise", 0)
    tr_cnt = by_src.get("turkish_cot", 0)
    hermes_cnt = by_src.get("hermes_tool_calling", 0)

    vram_used_gb = float(args.vram_used) / 1024.0
    vram_tot_gb = float(args.vram_total) / 1024.0
    temp_c = round(float(args.gpu_temp))
    pwr_w = round(float(args.gpu_power))

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Liberation Sans", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor="#0B0F19")

    # Header text
    fig.text(
        0.035, 0.935,
        "Qwen3.5-9B AppSec v2  —  Local QLoRA Training",
        color="#F8FAFC", fontsize=23, fontweight="bold", va="top",
    )
    fig.text(
        0.035, 0.890,
        "Single RTX 5060 Ti 16GB   •   $0 Cloud Cost   •   WSL2 + Unsloth   •   Apache-2.0 / CC-BY-4.0",
        color="#94A3B8", fontsize=12.5, va="top",
    )

    # Top-right LIVE badge
    is_done = prog["step"] >= 996
    badge_bg = "#064E3B" if not is_done else "#1E3A8A"
    badge_ec = "#10B981" if not is_done else "#38BDF8"
    badge_tc = "#6EE7B7" if not is_done else "#93C5FD"
    badge_txt = (
        f"● LIVE   Step {prog['step']}/996 ({prog['pct']}%)"
        if not is_done
        else "✓ COMPLETE   996/996 (100%)"
    )
    draw_card(fig, 0.725, 0.885, 0.240, 0.056, fc=badge_bg, ec=badge_ec, lw=1.4, r=0.012)
    fig.text(
        0.845, 0.913, badge_txt,
        color=badge_tc, fontsize=12.5, fontweight="bold", ha="center", va="center", zorder=3,
    )

    # Left chart card background
    draw_card(fig, 0.035, 0.085, 0.610, 0.770, fc="#111827", ec="#1F2937", lw=1.3, r=0.016, zorder=0)

    ax = fig.add_axes([0.088, 0.155, 0.532, 0.630], zorder=2)
    ax.set_facecolor("#0F172A")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#334155")
        ax.spines[spine].set_linewidth(1.0)
    ax.tick_params(colors="#94A3B8", labelsize=10.5)
    ax.grid(color="#1E293B", linestyle="--", linewidth=0.8, alpha=0.9)

    ax.set_title(
        "Training & Held-Out Validation Loss (Assistant-Only Masking)",
        color="#E2E8F0", fontsize=14, fontweight="bold", loc="left", pad=14,
    )
    ax.set_xlabel("Optimizer Step (Batch Size 16  •  1 Epoch = 996 Steps)", color="#94A3B8", fontsize=11, labelpad=10)
    ax.set_ylabel("Cross-Entropy Loss", color="#94A3B8", fontsize=11, labelpad=8)

    if train_steps:
        smooth = ema(train_losses, alpha=0.18)
        ax.plot(train_steps, train_losses, color="#38BDF8", alpha=0.26, lw=1.2, label="Train Loss (raw)")
        ax.plot(train_steps, smooth, color="#38BDF8", lw=2.6, label="Train Loss (EMA smoothed)")
        ax.scatter(
            [train_steps[-1]], [smooth[-1]],
            color="#38BDF8", s=45, zorder=5,
        )

    if eval_steps:
        ax.plot(
            eval_steps, eval_losses,
            color="#34D399", lw=2.5, marker="o", markersize=8.5,
            markeredgecolor="#0B0F19", markeredgewidth=1.4,
            label="Val Loss (500 held-out)", zorder=6,
        )
        for sx, sy in zip(eval_steps, eval_losses):
            ax.annotate(
                f"{sy:.4f}\n(step {sx})",
                xy=(sx, sy),
                xytext=(0, -28),
                textcoords="offset points",
                ha="center", va="top",
                color="#6EE7B7", fontsize=9.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="#064E3B", ec="#10B981", lw=0.8, alpha=0.92),
                zorder=7,
            )

    all_vals = train_losses + eval_losses
    if all_vals:
        ymin = max(0.25, min(all_vals) - 0.14)
        ymax = max(all_vals) + 0.10
        ax.set_ylim(ymin, ymax)
    ax.set_xlim(0, max(360, (max(train_steps) + 35) if train_steps else 360))

    leg = ax.legend(
        loc="upper right", frameon=True, facecolor="#111827",
        edgecolor="#334155", fontsize=10.5, labelcolor="#E2E8F0",
    )
    leg.set_zorder(8)

    # Right column: 3 info cards
    rx, rw = 0.665, 0.300

    # Card 1: Live GPU Telemetry
    draw_card(fig, rx, 0.615, rw, 0.240, fc="#111827", ec="#1F2937", lw=1.3, r=0.015)
    fig.text(rx + 0.016, 0.835, "LIVE GPU TELEMETRY", color="#38BDF8", fontsize=11, fontweight="bold", va="top", zorder=3)
    tel_rows = [
        ("GPU", "RTX 5060 Ti 16GB"),
        ("GPU Load", f"{args.gpu_util}%   ({pwr_w} W  •  {temp_c}°C)"),
        ("VRAM Used", f"{vram_used_gb:.2f} / {vram_tot_gb:.2f} GB"),
        ("Progress", f"Step {prog['step']}/996  ({prog['pct']}%)"),
        ("Elapsed / ETA", f"{prog['elapsed']}  /  ~{prog['eta']}"),
    ]
    y_cur = 0.795
    for k, v in tel_rows:
        fig.text(rx + 0.016, y_cur, k, color="#94A3B8", fontsize=10.5, va="top", zorder=3)
        fig.text(rx + rw - 0.016, y_cur, v, color="#F1F5F9", fontsize=10.5, fontweight="bold", ha="right", va="top", zorder=3)
        y_cur -= 0.034

    # Card 2: v2 QLoRA Architecture
    draw_card(fig, rx, 0.355, rw, 0.240, fc="#111827", ec="#1F2937", lw=1.3, r=0.015)
    fig.text(rx + 0.016, 0.575, "V2 QLORA ARCHITECTURE", color="#A78BFA", fontsize=11, fontweight="bold", va="top", zorder=3)
    arch_rows = [
        ("Adapter", "r=32  •  alpha=64  •  rsLoRA"),
        ("Trainable Params", "58.2M / 9.47B (0.61%)"),
        ("Loss Masking", "Assistant-Only (0 prompt loss)"),
        ("Regularization", "NEFTune α=5.0  •  Warmup 50"),
        ("Precision / Seq", "4-bit NF4 + bf16  •  Seq 2048"),
    ]
    y_cur = 0.535
    for k, v in arch_rows:
        fig.text(rx + 0.016, y_cur, k, color="#94A3B8", fontsize=10.5, va="top", zorder=3)
        fig.text(rx + rw - 0.016, y_cur, v, color="#F1F5F9", fontsize=10.5, fontweight="bold", ha="right", va="top", zorder=3)
        y_cur -= 0.034

    # Card 3: Zero-Leakage Dataset Breakdown
    draw_card(fig, rx, 0.085, rw, 0.250, fc="#111827", ec="#1F2937", lw=1.3, r=0.015)
    fig.text(rx + 0.016, 0.315, "ZERO-LEAKAGE DATA (15,924 ACTIVE)", color="#34D399", fontsize=10.8, fontweight="bold", va="top", zorder=3)
    domains = [
        ("Code Audit & Patch", code_cnt, "#38BDF8"),
        ("Pentest & Bug Bounty", pentest_cnt, "#818CF8"),
        ("CVE Triage (2024–26)", cve_cnt, "#34D399"),
        ("Turkish CoT", tr_cnt, "#FBBF24"),
        ("Hermes Tool Calls", hermes_cnt, "#F472B6"),
    ]
    max_cnt = max(d[1] for d in domains) or 1
    y_cur = 0.275
    bar_x = rx + 0.145
    bar_max_w = 0.092
    for label, cnt, col in domains:
        fig.text(rx + 0.016, y_cur, label, color="#CBD5E1", fontsize=9.8, va="center", zorder=3)
        bar_w = bar_max_w * (cnt / max_cnt)
        draw_card(fig, bar_x, y_cur - 0.008, bar_max_w, 0.016, fc="#1E293B", ec="none", lw=0, r=0.004, zorder=2)
        draw_card(fig, bar_x, y_cur - 0.008, max(0.006, bar_w), 0.016, fc=col, ec="none", lw=0, r=0.004, zorder=2)
        fig.text(rx + rw - 0.016, y_cur, f"{cnt:,}", color="#F1F5F9", fontsize=9.8, fontweight="bold", ha="right", va="center", zorder=3)
        y_cur -= 0.035

    fig.text(
        rx + 0.016, 0.103,
        "Eval Overlap: 0   •   Frozen: 241 PT / 200 Code / 100 CVE",
        color="#6EE7B7", fontsize=8.8, fontweight="bold", va="bottom", zorder=3,
    )

    # Footer
    fig.text(
        0.035, 0.038,
        "Open-source LoRA + GGUF + full Base vs v1 vs v2 held-out benchmarks dropping on Hugging Face",
        color="#64748B", fontsize=11, va="center",
    )
    fig.text(
        0.965, 0.038,
        "Qwen3.5-9B-AppSec-v2",
        color="#94A3B8", fontsize=11, fontweight="bold", ha="right", va="center",
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=100, facecolor="#0B0F19")
    plt.close(fig)
    print(f"CARD_SAVED: {out_path} (train_pts={len(train_steps)}, eval_pts={len(eval_steps)}, step={prog['step']})")


if __name__ == "__main__":
    main()
