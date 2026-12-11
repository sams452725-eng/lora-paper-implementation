import pytest
import torch
from torch import nn

from lora import (
    LoRAConfig,
    LoRALinear,
    count_parameters,
    inject_lora,
    load_lora,
    mark_only_lora_trainable,
    merge_lora,
    save_lora,
    unmerge_lora,
)


class Conv1D(nn.Module):
    """Minimal clone of transformers' GPT-2 Conv1D (weight stored as in x out)."""

    def __init__(self, nf: int, nx: int) -> None:
        super().__init__()
        self.nf = nf
        self.weight = nn.Parameter(torch.randn(nx, nf) * 0.02)
        self.bias = nn.Parameter(torch.zeros(nf))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight + self.bias


class TinyAttention(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.q_lin = nn.Linear(d, d)
        self.k_lin = nn.Linear(d, d)
        self.v_lin = nn.Linear(d, d)
        self.out_lin = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.q_lin(x), self.k_lin(x), self.v_lin(x)
        attn = torch.softmax(q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5, dim=-1)
        return self.out_lin(attn @ v)


class TinyModel(nn.Module):
    def __init__(self, d: int = 16, n_cls: int = 2) -> None:
        super().__init__()
        self.layers = nn.ModuleList([TinyAttention(d) for _ in range(2)])
        self.classifier = nn.Linear(d, n_cls)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = x + layer(x)
        return self.classifier(x.mean(1))


@pytest.fixture(autouse=True)
def seed() -> None:
    torch.manual_seed(0)


def randomize_b(model: nn.Module) -> None:
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0, 0.1)


def test_zero_init_b_gives_identical_output():
    base = nn.Linear(8, 4)
    x = torch.randn(3, 8)
    expected = base(x)
    lora = LoRALinear(base, r=2, alpha=4)
    torch.testing.assert_close(lora(x), expected)
    assert torch.count_nonzero(lora.lora_B) == 0
    assert torch.count_nonzero(lora.lora_A) > 0


def test_forward_matches_closed_form():
    base = nn.Linear(8, 4)
    lora = LoRALinear(base, r=2, alpha=6)
    randomize_b(lora)
    x = torch.randn(5, 8)
    expected = base(x) + x @ (lora.lora_B @ lora.lora_A).T * (6 / 2)
    torch.testing.assert_close(lora(x), expected)


@pytest.mark.parametrize("layer_factory", [lambda: nn.Linear(8, 6), lambda: Conv1D(6, 8)])
def test_merge_equals_unmerged_and_unmerge_restores(layer_factory):
    base = layer_factory()
    original = base.weight.detach().clone()
    lora = LoRALinear(base, r=4, alpha=8)
    randomize_b(lora)
    x = torch.randn(2, 3, 8)
    unmerged = lora(x)
    lora.merge()
    assert lora.merged
    torch.testing.assert_close(lora(x), unmerged, rtol=1e-5, atol=1e-5)
    lora.merge()  # idempotent
    torch.testing.assert_close(lora(x), unmerged, rtol=1e-5, atol=1e-5)
    lora.unmerge()
    torch.testing.assert_close(base.weight, original, rtol=1e-5, atol=1e-6)


def test_inject_and_only_lora_trainable():
    model = TinyModel()
    config = LoRAConfig(r=4, alpha=8, target_modules=["q_lin", "v_lin"])
    replaced = inject_lora(model, config)
    assert sorted(replaced) == sorted(f"layers.{i}.{n}" for i in range(2) for n in ("q_lin", "v_lin"))
    mark_only_lora_trainable(model)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all("lora_" in n for n in trainable)
    # 4 adapted layers * r * (in + out)
    assert count_parameters(model).trainable == 4 * 4 * (16 + 16)


def test_modules_to_save_and_bias_modes():
    model = TinyModel()
    inject_lora(model, LoRAConfig(r=2, target_modules=["q_lin"]))
    mark_only_lora_trainable(model, bias="lora_only", modules_to_save=["classifier"])
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    assert "classifier.weight" in names
    assert "layers.0.q_lin.base.bias" in names
    assert "layers.0.k_lin.bias" not in names
    with pytest.raises(ValueError):
        mark_only_lora_trainable(model, bias="weird")


def test_gradients_flow_only_to_adapters():
    model = TinyModel()
    inject_lora(model, LoRAConfig(r=2, target_modules=["q_lin", "v_lin"]))
    mark_only_lora_trainable(model)
    randomize_b(model)
    loss = model(torch.randn(4, 5, 16)).sum()
    loss.backward()
    for name, p in model.named_parameters():
        if "lora_" in name:
            assert p.grad is not None
        else:
            assert p.grad is None


def test_model_level_merge_preserves_function():
    model = TinyModel().eval()
    inject_lora(model, LoRAConfig(r=4, target_modules=["q_lin", "k_lin", "v_lin", "out_lin"]))
    randomize_b(model)
    x = torch.randn(2, 7, 16)
    before = model(x)
    assert merge_lora(model) == 8
    torch.testing.assert_close(model(x), before, rtol=1e-4, atol=1e-5)
    assert unmerge_lora(model) == 8


def test_save_load_roundtrip(tmp_path):
    config = LoRAConfig(r=2, target_modules=["q_lin"], modules_to_save=["classifier"])
    src = TinyModel()
    inject_lora(src, config)
    randomize_b(src)
    save_lora(src, tmp_path, config)

    dst = TinyModel()
    dst.load_state_dict(
        {k.replace(".base.", "."): v for k, v in src.state_dict().items() if "lora_" not in k}
    )
    inject_lora(dst, config)
    loaded_cfg = load_lora(dst, tmp_path)
    assert loaded_cfg == config
    x = torch.randn(1, 3, 16)
    torch.testing.assert_close(dst(x), src(x))


def test_invalid_arguments():
    with pytest.raises(ValueError):
        LoRAConfig(r=0)
    with pytest.raises(TypeError):
        LoRALinear(nn.Conv2d(1, 1, 3))
    with pytest.raises(ValueError):
        inject_lora(TinyModel(), LoRAConfig(target_modules=["does_not_exist"]))
