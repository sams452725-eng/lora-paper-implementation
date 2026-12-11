"""LoRA-adapted linear layer.

    h = W0·x + ΔW·x = W0·x + (alpha / r) · B·A·x

* W0 (the pretrained weight) is frozen.
* A is initialised with Kaiming-uniform, B with zeros -> ΔW = 0 at step 0, so the
  adapted model starts *exactly* at the pretrained function (paper §4.1).
* After training, ΔW can be merged into W0, giving **zero extra inference latency**.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def _is_conv1d(module: nn.Module) -> bool:
    # transformers.pytorch_utils.Conv1D (GPT-2) stores weight as (in_features, out_features)
    return type(module).__name__ == "Conv1D"


class LoRALinear(nn.Module):
    def __init__(
        self,
        base: nn.Module,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError("r must be positive")
        if not (isinstance(base, nn.Linear) or _is_conv1d(base)):
            raise TypeError(f"LoRALinear supports nn.Linear / Conv1D, got {type(base).__name__}")

        self.base = base
        self.fan_in_fan_out = _is_conv1d(base)
        weight: Tensor = base.weight
        if self.fan_in_fan_out:
            self.in_features, self.out_features = weight.shape
        else:
            self.out_features, self.in_features = weight.shape

        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        for p in self.base.parameters():
            p.requires_grad = False

        factory = {"device": weight.device, "dtype": weight.dtype}
        self.lora_A = nn.Parameter(torch.empty(r, self.in_features, **factory))
        self.lora_B = nn.Parameter(torch.empty(self.out_features, r, **factory))
        self.lora_dropout: nn.Module = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.merged = False
        self.reset_lora_parameters()

    def reset_lora_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    # Some HF code paths access `.weight` / `.bias` of attention projections directly.
    @property
    def weight(self) -> Tensor:
        return self.base.weight

    @property
    def bias(self) -> Tensor | None:
        return self.base.bias

    def delta_weight(self) -> Tensor:
        """ΔW in the (out_features, in_features) layout."""
        return (self.lora_B @ self.lora_A) * self.scaling

    def _delta_for_base(self) -> Tensor:
        delta = self.delta_weight()
        return delta.T if self.fan_in_fan_out else delta

    @torch.no_grad()
    def merge(self) -> None:
        """W0 <- W0 + ΔW. Inference then costs exactly one matmul (no extra latency)."""
        if self.merged:
            return
        self.base.weight.data += self._delta_for_base().to(self.base.weight.dtype)
        self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if not self.merged:
            return
        self.base.weight.data -= self._delta_for_base().to(self.base.weight.dtype)
        self.merged = False

    def forward(self, x: Tensor) -> Tensor:
        result = self.base(x)
        if self.merged:
            return result
        # (..., in) @ (in, r) @ (r, out): O(r·(in+out)) extra FLOPs instead of O(in·out)
        lora_out = (self.lora_dropout(x) @ self.lora_A.T) @ self.lora_B.T
        return result + lora_out * self.scaling

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, r={self.r}, "
            f"alpha={self.alpha}, merged={self.merged}"
        )
