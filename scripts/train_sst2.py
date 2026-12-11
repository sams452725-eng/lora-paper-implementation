"""Fine-tune DistilBERT on GLUE SST-2: from-scratch LoRA vs full fine-tuning.

Examples:
    python scripts/train_sst2.py --mode full --lr 2e-5
    python scripts/train_sst2.py --mode lora --r 8 --alpha 16 --lr 5e-4
    python scripts/train_sst2.py --mode lora --r 4 --targets q_lin k_lin v_lin out_lin

Every run writes results/<run_name>.json (accuracy, trainable params, time, memory)
which `scripts/summarize_results.py` turns into the README table.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).resolve().parents[1]))

from lora import (  # noqa: E402
    LoRAConfig,
    count_parameters,
    inject_lora,
    mark_only_lora_trainable,
    merge_lora,
    save_lora,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["lora", "full"], default="lora")
    p.add_argument("--model", default="distilbert-base-uncased")
    p.add_argument("--r", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16.0)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--targets", nargs="+", default=["q_lin", "v_lin"])
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.06)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--max-train-samples", type=int, default=None, help="subsample for quick runs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", default="results")
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_loaders(args: argparse.Namespace, tokenizer: Any) -> tuple[DataLoader, DataLoader]:
    from datasets import load_dataset
    from transformers import DataCollatorWithPadding

    ds = load_dataset("glue", "sst2")
    train = ds["train"].shuffle(seed=args.seed)
    if args.max_train_samples:
        train = train.select(range(min(args.max_train_samples, len(train))))

    def tok(batch: dict[str, list[Any]]) -> dict[str, Any]:
        return tokenizer(batch["sentence"], truncation=True, max_length=args.max_length)

    cols = ["sentence", "idx"]
    train = train.map(tok, batched=True, remove_columns=cols).rename_column("label", "labels")
    val = ds["validation"].map(tok, batched=True, remove_columns=cols).rename_column("label", "labels")
    collator = DataCollatorWithPadding(tokenizer)
    return (
        DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=collator),
        DataLoader(val, batch_size=args.batch_size * 2, collate_fn=collator),
    )


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    """Return (accuracy, seconds)."""
    model.eval()
    correct = total = 0
    start = time.perf_counter()
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**{k: v for k, v in batch.items() if k != "labels"}).logits
        correct += (logits.argmax(-1) == batch["labels"]).sum().item()
        total += batch["labels"].numel()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return correct / total, time.perf_counter() - start


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2)

    config: LoRAConfig | None = None
    if args.mode == "lora":
        # the classification head is newly initialised -> it must be trained fully
        config = LoRAConfig(
            r=args.r,
            alpha=args.alpha,
            dropout=args.dropout,
            target_modules=args.targets,
            modules_to_save=["pre_classifier", "classifier"],
        )
        replaced = inject_lora(model, config)
        mark_only_lora_trainable(model, bias=config.bias, modules_to_save=config.modules_to_save)
        print(f"injected LoRA into {len(replaced)} modules, e.g. {replaced[:2]}")
    params = count_parameters(model)
    print(params)

    model.to(device)
    train_loader, val_loader = build_loaders(args, tokenizer)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay
    )
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * args.warmup_ratio), total_steps)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    history: list[dict[str, float]] = []
    train_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = model(**batch).loss
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item()
            if step % 200 == 0:
                print(f"epoch {epoch} step {step}/{len(train_loader)} loss {running / step:.4f}")
        acc, _ = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": running / len(train_loader), "val_acc": acc})
        print(f"[epoch {epoch}] train_loss={running / len(train_loader):.4f} val_acc={acc:.4f}")
    train_time = time.perf_counter() - train_start

    run_name = f"{args.mode}" + (f"_r{args.r}_a{int(args.alpha)}_{'-'.join(args.targets)}" if config else "")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {
        "run": run_name,
        "args": vars(args),
        "trainable_params": params.trainable,
        "total_params": params.total,
        "trainable_ratio": params.ratio,
        "best_val_acc": max(h["val_acc"] for h in history),
        "final_val_acc": history[-1]["val_acc"],
        "history": history,
        "train_time_sec": train_time,
        "peak_gpu_mem_mb": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None,
        "device": str(device),
    }

    if config is not None:
        # merged weights must give the same predictions with no extra inference latency
        unmerged_acc, unmerged_t = evaluate(model, val_loader, device)
        merge_lora(model)
        merged_acc, merged_t = evaluate(model, val_loader, device)
        result.update(
            unmerged_eval_sec=unmerged_t,
            merged_eval_sec=merged_t,
            merged_acc_equal=abs(unmerged_acc - merged_acc) < 1e-6,
        )
        adapter_dir = save_lora(model, out_dir / f"{run_name}_adapter", config)
        result["adapter_size_mb"] = sum(f.stat().st_size for f in adapter_dir.iterdir()) / 2**20

    (out_dir / f"{run_name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in {"args", "history"}}, indent=2))


if __name__ == "__main__":
    main()
