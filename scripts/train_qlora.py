#!/usr/bin/env python3
"""Unsloth 4-bit QLoRA trainer for Qwen3.5-9B on 16 GB VRAM (WSL2 RTX 5060 Ti)."""

import argparse
import inspect
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", os.path.expanduser("~/qwen35-sec-work/hf_cache"))
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from unsloth import FastModel
from unsloth.chat_templates import train_on_responses_only
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-name", default="unsloth/Qwen3.5-9B")
    p.add_argument("--data-dir", default=os.path.expanduser("~/qwen35-sec-work/data"))
    p.add_argument("--output-dir", default=os.path.expanduser("~/qwen35-sec-work/outputs/run1"))
    p.add_argument("--metrics-out", default="")
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=0)
    p.add_argument("--rslora", action="store_true")
    p.add_argument("--responses-only", action="store_true")
    p.add_argument("--neftune-alpha", type=float, default=0.0)
    p.add_argument("--warmup-steps", type=int, default=38)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--save-steps", type=int, default=200)
    p.add_argument("--eval-steps", type=int, default=200)
    p.add_argument("--resume-from-checkpoint", default=None)
    p.add_argument("--init-adapter", default="", help="Optional existing LoRA adapter directory to continue fine-tuning from")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    lora_alpha = args.lora_alpha if args.lora_alpha > 0 else args.lora_r * 2
    if args.init_adapter:
        print(f"Continuing fine-tuning from adapter: {args.init_adapter} (4-bit, max_seq_len={args.max_seq_len})...")
        model, tokenizer = FastModel.from_pretrained(
            model_name=args.init_adapter,
            max_seq_length=args.max_seq_len,
            dtype=None,
            load_in_4bit=True,
        )
        FastModel.for_training(model, use_gradient_checkpointing=True)
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"INIT_ADAPTER_OK: trainable={n_trainable}", flush=True)
        assert n_trainable > 0, "Loaded adapter has 0 trainable parameters!"
    else:
        print(f"Loading base model: {args.model_name} (4-bit, max_seq_len={args.max_seq_len})...")
        model, tokenizer = FastModel.from_pretrained(
            model_name=args.model_name,
            max_seq_length=args.max_seq_len,
            dtype=None,
            load_in_4bit=True,
        )

        model = FastModel.get_peft_model(
            model,
            r=args.lora_r,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            lora_alpha=lora_alpha,
            lora_dropout=0,
            bias="none",
            use_gradient_checkpointing="unsloth",
            use_rslora=args.rslora,
            random_state=42,
        )

    train_path = str(Path(args.data_dir) / "train.jsonl")
    val_path = str(Path(args.data_dir) / "val.jsonl")
    ds_train = load_dataset("json", data_files=train_path, split="train")
    ds_val = load_dataset("json", data_files=val_path, split="train")

    def format_batch(batch):
        texts = []
        for msgs in batch["messages"]:
            txt = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )
            texts.append(txt)
        return {"text": texts}

    ds_train = ds_train.map(format_batch, batched=True, remove_columns=ds_train.column_names)
    ds_val = ds_val.map(format_batch, batched=True, remove_columns=ds_val.column_names)

    is_smoke = args.max_steps > 0
    sft_kwargs = dict(
        output_dir=str(out_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        warmup_steps=2 if is_smoke else args.warmup_steps,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        logging_steps=1 if is_smoke else 5,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=42,
        save_strategy="no" if is_smoke else "steps",
        save_steps=args.save_steps,
        eval_strategy="no" if is_smoke else "steps",
        eval_steps=args.eval_steps,
        prediction_loss_only=True,
        save_total_limit=3,
        report_to="none",
        dataset_text_field="text",
        packing=False,
    )
    if args.neftune_alpha > 0:
        sft_kwargs["neftune_noise_alpha"] = args.neftune_alpha

    # Support both max_length (newer trl) and max_seq_length (older trl) cleanly
    sft_sig = inspect.signature(SFTConfig.__init__).parameters
    if "max_length" in sft_sig:
        sft_kwargs["max_length"] = args.max_seq_len
    elif "max_seq_length" in sft_sig:
        sft_kwargs["max_seq_length"] = args.max_seq_len

    filtered_sft_kwargs = {k: v for k, v in sft_kwargs.items() if k in sft_sig}
    sft_config = SFTConfig(**filtered_sft_kwargs)

    trainer_sig = inspect.signature(SFTTrainer.__init__).parameters
    trainer_kwargs = dict(
        model=model,
        train_dataset=ds_train,
        eval_dataset=ds_val,
        args=sft_config,
    )
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
    if "dataset_text_field" not in filtered_sft_kwargs and "dataset_text_field" in trainer_sig:
        trainer_kwargs["dataset_text_field"] = "text"
    if "max_seq_length" not in filtered_sft_kwargs and "max_seq_length" in trainer_sig:
        trainer_kwargs["max_seq_length"] = args.max_seq_len

    trainer = SFTTrainer(**trainer_kwargs)
    if args.responses_only:
        trainer = train_on_responses_only(
            trainer,
            instruction_part="<|im_start|>user\n",
            response_part="<|im_start|>assistant\n",
        )
        sample_labels = trainer.train_dataset[0]["labels"]
        n_masked = sum(1 for x in sample_labels if x == -100)
        n_active = sum(1 for x in sample_labels if x != -100)
        print(
            f"MASK_CHECK_OK: sample0 total={len(sample_labels)} masked={n_masked} active={n_active}",
            flush=True,
        )
        assert n_masked > 0 and n_active > 0, (
            f"Invalid response masking: masked={n_masked}, active={n_active}"
        )

    train_start = time.time()
    result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    train_elapsed = time.time() - train_start

    peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9
    log_hist = [h for h in trainer.state.log_history if "loss" in h]
    eval_hist = [h for h in trainer.state.log_history if "eval_loss" in h]
    first_loss = log_hist[0]["loss"] if log_hist else None
    last_loss = log_hist[-1]["loss"] if log_hist else None
    steps_done = max(1, int(trainer.state.global_step))
    sec_per_step = train_elapsed / steps_done
    eff_bs = args.batch_size * args.grad_accum
    est_steps_1ep = len(ds_train) / eff_bs
    est_hours_1ep = (est_steps_1ep * sec_per_step) / 3600.0

    if not is_smoke:
        final_dir = out_dir / "final_lora"
        model.save_pretrained(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))

    metrics = {
        "model_name": args.model_name,
        "init_adapter": args.init_adapter,
        "train_rows": len(ds_train),
        "val_rows": len(ds_val),
        "max_seq_len": args.max_seq_len,
        "lora_r": args.lora_r,
        "lora_alpha": lora_alpha,
        "rslora": args.rslora,
        "responses_only": args.responses_only,
        "neftune_alpha": args.neftune_alpha,
        "effective_batch_size": eff_bs,
        "steps_done": steps_done,
        "train_loss_avg": float(result.training_loss),
        "first_logged_loss": first_loss,
        "last_logged_loss": last_loss,
        "loss_history": [{"step": h.get("step"), "loss": h.get("loss")} for h in log_hist],
        "eval_history": [{"step": h.get("step"), "eval_loss": h.get("eval_loss")} for h in eval_hist],
        "peak_vram_gb": round(peak_vram_gb, 3),
        "load_seconds": round(train_start - t0, 2),
        "train_seconds": round(train_elapsed, 2),
        "sec_per_step": round(sec_per_step, 3),
        "est_steps_1_epoch": round(est_steps_1ep),
        "est_hours_1_epoch": round(est_hours_1ep, 2),
    }

    metrics_path = Path(args.metrics_out) if args.metrics_out else (out_dir / "metrics.json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("TRAIN_METRICS:")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
