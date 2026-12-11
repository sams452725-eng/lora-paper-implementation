"""Model-level utilities: inject LoRA into target layers, freeze, merge, count params."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass

from torch import nn

from lora.config import LoRAConfig
from lora.layers import LoRALinear, _is_conv1d


@dataclass(frozen=True)
class ParamCount:
    trainable: int
    total: int

    @property
    def ratio(self) -> float:
        return self.trainable / self.total if self.total else 0.0

    def __str__(self) -> str:
        return f"trainable={self.trainable:,} / total={self.total:,} ({self.ratio:.4%})"


def _matches(name: str, targets: Iterable[str]) -> bool:
    return any(name == t or name.endswith(f".{t}") for t in targets)


def _get_parent(model: nn.Module, name: str) -> tuple[nn.Module, str]:
    if "." not in name:
        return model, name
    parent_name, child = name.rsplit(".", 1)
    return model.get_submodule(parent_name), child


def inject_lora(model: nn.Module, config: LoRAConfig) -> list[str]:
    """Replace every target nn.Linear / Conv1D with a LoRALinear wrapper (in place).

    Returns the list of replaced module names. Raises if nothing matched, which
    usually means the target names are wrong for this architecture.
    """
    targets = [
        name
        for name, module in model.named_modules()
        if _matches(name, config.target_modules)
        and (isinstance(module, nn.Linear) or _is_conv1d(module))
        and not isinstance(module, LoRALinear)
    ]
    if not targets:
        raise ValueError(f"no modules matched target_modules={config.target_modules}")
    for name in targets:
        parent, child = _get_parent(model, name)
        base = getattr(parent, child)
        setattr(parent, child, LoRALinear(base, r=config.r, alpha=config.alpha, dropout=config.dropout))
    return targets


def lora_modules(model: nn.Module) -> Iterator[tuple[str, LoRALinear]]:
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            yield name, module


def mark_only_lora_trainable(
    model: nn.Module,
    bias: str = "none",
    modules_to_save: Sequence[str] = (),
) -> None:
    """Freeze everything except LoRA A/B (+ optional biases and fully-trained heads)."""
    for name, param in model.named_parameters():
        param.requires_grad = "lora_" in name

    if bias == "all":
        for name, param in model.named_parameters():
            if name.endswith("bias"):
                param.requires_grad = True
    elif bias == "lora_only":
        for _, module in lora_modules(model):
            if module.base.bias is not None:
                module.base.bias.requires_grad = True
    elif bias != "none":
        raise ValueError(f"unknown bias mode: {bias}")

    for name, module in model.named_modules():
        if modules_to_save and _matches(name, modules_to_save):
            for p in module.parameters():
                p.requires_grad = True


def merge_lora(model: nn.Module) -> int:
    count = 0
    for _, m in lora_modules(model):
        m.merge()
        count += 1
    return count


def unmerge_lora(model: nn.Module) -> int:
    count = 0
    for _, m in lora_modules(model):
        m.unmerge()
        count += 1
    return count


def count_parameters(model: nn.Module) -> ParamCount:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return ParamCount(trainable=trainable, total=total)
