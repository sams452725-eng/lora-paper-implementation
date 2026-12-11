"""Save / load only the LoRA weights (a few MB instead of the whole model)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor, nn

from lora.config import LoRAConfig


def lora_state_dict(model: nn.Module, modules_to_save: Sequence[str] = ()) -> dict[str, Tensor]:
    state = model.state_dict()
    keep = {k: v for k, v in state.items() if "lora_" in k}
    for prefix in modules_to_save:
        keep.update({k: v for k, v in state.items() if k.startswith(f"{prefix}.") or f".{prefix}." in k})
    return {k: v.detach().cpu().clone() for k, v in keep.items()}


def save_lora(model: nn.Module, out_dir: str | Path, config: LoRAConfig) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(lora_state_dict(model, config.modules_to_save), out / "adapter_model.pt")
    (out / "adapter_config.json").write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")
    return out


def load_lora(model: nn.Module, adapter_dir: str | Path, strict: bool = True) -> LoRAConfig:
    """Load adapter weights into a model that already has LoRA injected."""
    adapter_dir = Path(adapter_dir)
    config = LoRAConfig.from_dict(
        json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    )
    weights = torch.load(adapter_dir / "adapter_model.pt", map_location="cpu", weights_only=True)
    result = model.load_state_dict(weights, strict=False)
    if strict:
        missing_lora = [k for k in result.missing_keys if "lora_" in k]
        if missing_lora or result.unexpected_keys:
            raise RuntimeError(f"missing={missing_lora} unexpected={result.unexpected_keys}")
    return config
