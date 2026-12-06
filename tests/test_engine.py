"""引擎端到端测试：符号形状、错误检测、size/view/cat/matmul。"""

from __future__ import annotations

import torch
from examples.mlp import MLP, BadMLP
from torch import nn

from shapefix.analysis.engine import analyze_graph
from shapefix.analysis.errors import ErrKind
from shapefix.frontend.lift import build_spec
from shapefix.frontend.trace import trace_module


def _analyze(model: nn.Module, example: tuple[torch.Tensor, ...], shapes: list[str]):
    gm = trace_module(model, example)
    spec = build_spec(shapes, example)
    return analyze_graph(gm, spec)


def _concrete(abs_tensor, sigma: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(d.evaluate(sigma) for d in abs_tensor.shape)


def test_mlp_ok() -> None:
    example = (torch.randn(2, 8),)
    env, errors = _analyze(MLP(), example, ["B,8"])
    assert errors == []
    assert _concrete(env["fc1"], (2,)) == (2, 16)
    assert _concrete(env["fc2"], (2,)) == (2, 4)


def test_bad_mlp_reports_dim() -> None:
    example = (torch.randn(2, 8),)
    _, errors = _analyze(BadMLP(), example, ["B,8"])
    assert [e.kind for e in errors] == [ErrKind.DIM]
    assert errors[0].node == "fc2"


class Chain(nn.Module):
    """fc -> size -> view(-1) -> cat，覆盖三个形状算子。"""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(8, 16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.fc(x)
        z = y.view(y.size(0), -1)
        return torch.cat([z, z], dim=1)


def test_chain_size_view_cat() -> None:
    example = (torch.randn(2, 3, 8),)
    env, errors = _analyze(Chain(), example, ["B,S,8"])
    assert errors == []
    assert _concrete(env["fc"], (2, 3)) == (2, 3, 16)
    assert _concrete(env["view"], (2, 3)) == (2, 48)
    assert _concrete(env["cat"], (2, 3)) == (2, 96)


class MatMulDemo(nn.Module):
    def forward(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        return torch.matmul(q, k)


def test_matmul_ok() -> None:
    example = (torch.randn(2, 4, 5), torch.randn(5, 7))
    env, errors = _analyze(MatMulDemo(), example, ["B,H,K", "K,M"])
    assert errors == []
    assert _concrete(env["matmul"], (2, 4, 5, 7)) == (2, 4, 7)


class BadMatMul(nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a @ b


def test_bad_matmul_reports_dim() -> None:
    example = (torch.randn(2, 4), torch.randn(3, 4))
    _, errors = _analyze(BadMatMul(), example, ["B,H", "S,H"])
    assert [e.kind for e in errors] == [ErrKind.DIM]
    assert errors[0].node == "matmul"
