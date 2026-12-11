#!/usr/bin/env bash
# Rank ablation (paper §7.2: very small r already works well)
set -euo pipefail
python scripts/train_sst2.py --mode full --lr 2e-5 "$@"
for r in 1 2 4 8 16 64; do
  python scripts/train_sst2.py --mode lora --r "$r" --alpha $((r * 2)) --lr 5e-4 "$@"
done
python scripts/train_sst2.py --mode lora --r 8 --alpha 16 --targets q_lin k_lin v_lin out_lin --lr 5e-4 "$@"
python scripts/summarize_results.py
