"""Sanity-check the from-scratch LoRA against HuggingFace PEFT (+ optional QLoRA).

    python scripts/compare_peft.py                       # param-count parity check
    python scripts/compare_peft.py --qlora --model gpt2  # 4-bit QLoRA (CUDA + bitsandbytes)

The trainable-parameter count of `lora.inject_lora` must equal PEFT's LoRA for the
same (r, target_modules). QLoRA (Dettmers et al., 2023) additionally quantises the
frozen base weights to 4-bit NF4 and keeps LoRA adapters in bf16.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))

from lora import LoRAConfig, count_parameters, inject_lora, mark_only_lora_trainable  # noqa: E402

DEFAULT_TARGETS = {"distilbert-base-uncased": ["q_lin", "v_lin"], "gpt2": ["c_attn"]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="distilbert-base-uncased")
    p.add_argument("--r", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16)
    p.add_argument("--qlora", action="store_true")
    args = p.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel

    targets = DEFAULT_TARGETS.get(args.model, ["q_proj", "v_proj"])

    ours = AutoModel.from_pretrained(args.model)
    inject_lora(ours, LoRAConfig(r=args.r, alpha=args.alpha, target_modules=targets))
    mark_only_lora_trainable(ours)
    ours_count = count_parameters(ours)

    ref = get_peft_model(
        AutoModel.from_pretrained(args.model),
        LoraConfig(r=args.r, lora_alpha=args.alpha, target_modules=targets, bias="none"),
    )
    ref_count = count_parameters(ref)
    print(f"ours: {ours_count}\npeft: {ref_count}")
    assert ours_count.trainable == ref_count.trainable, "trainable parameter count mismatch"
    print("✓ trainable parameter count matches PEFT")

    if args.qlora:
        if not torch.cuda.is_available():
            raise SystemExit("QLoRA requires CUDA + bitsandbytes")
        from peft import prepare_model_for_kbit_training
        from transformers import BitsAndBytesConfig

        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        q_model = AutoModel.from_pretrained(args.model, quantization_config=bnb, device_map="auto")
        q_model = prepare_model_for_kbit_training(q_model)
        q_model = get_peft_model(
            q_model, LoraConfig(r=args.r, lora_alpha=args.alpha, target_modules=targets, bias="none")
        )
        q_model.print_trainable_parameters()
        print(f"4-bit model memory footprint: {q_model.get_memory_footprint() / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
