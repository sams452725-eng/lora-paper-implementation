from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


@dataclass
class LoRAConfig:
    """Hyper-parameters of LoRA.

    r:      rank of the update ΔW = B·A (B ∈ R^{d×r}, A ∈ R^{r×k})
    alpha:  scaling numerator; the update is multiplied by alpha / r so that changing r
            does not require re-tuning the learning rate (paper §4.1)
    target_modules: names (suffixes) of nn.Linear / Conv1D layers to adapt,
            e.g. ["q_lin", "v_lin"] for DistilBERT, ["c_attn"] for GPT-2
    modules_to_save: extra modules trained fully (e.g. a newly initialised classifier head)
    """

    r: int = 8
    alpha: float = 16.0
    dropout: float = 0.0
    target_modules: list[str] = field(default_factory=lambda: ["q_lin", "v_lin"])
    modules_to_save: list[str] = field(default_factory=list)
    bias: Literal["none", "lora_only", "all"] = "none"

    def __post_init__(self) -> None:
        if self.r <= 0:
            raise ValueError("r must be a positive integer")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    @property
    def scaling(self) -> float:
        return self.alpha / self.r

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LoRAConfig:
        return cls(**data)
