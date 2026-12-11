"""Collect results/*.json into a markdown table (paste into README)."""

from __future__ import annotations

import json
from pathlib import Path

HEADER = ["run", "trainable params", "ratio", "best val acc", "train time (s)", "peak mem (MB)", "adapter MB"]


def fmt(v: object, spec: str) -> str:
    return "-" if v is None else format(v, spec)


def main(results_dir: str = "results") -> None:
    rows = [json.loads(p.read_text()) for p in sorted(Path(results_dir).glob("*.json"))]
    if not rows:
        print("no results yet - run scripts/train_sst2.py first")
        return
    print("| " + " | ".join(HEADER) + " |")
    print("|" + "---|" * len(HEADER))
    for r in sorted(rows, key=lambda x: x["trainable_params"]):
        cells = [
            r["run"],
            f"{r['trainable_params']:,}",
            f"{r['trainable_ratio']:.3%}",
            f"{r['best_val_acc']:.4f}",
            f"{r['train_time_sec']:.0f}",
            fmt(r.get("peak_gpu_mem_mb"), ".0f"),
            fmt(r.get("adapter_size_mb"), ".2f"),
        ]
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
