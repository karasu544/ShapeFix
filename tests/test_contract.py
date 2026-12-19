"""形状契约推断测试。"""

from __future__ import annotations

import torch
from examples.mlp import MLP, BadMLP
from torch import nn

from shapefix.contracts.infer import Contract, format_constraint, format_contract, infer_contract
from shapefix.frontend.lift import build_spec
from shapefix.frontend.trace import trace_module


def _contract(model: nn.Module, example: tuple[torch.Tensor, ...], spec: list[str]) -> Contract:
    gm = trace_module(model, example)
    return infer_contract(gm, build_spec(spec, example))


def _texts(contract: Contract) -> set[str]:
    return {format_constraint(c, contract.var_names) for c in contract.preconditions}


def test_mlp_contract() -> None:
    contract = _contract(MLP(), (torch.randn(2, 8),), ["B,D"])
    assert contract.satisfiable is True
    assert "D == 8" in _texts(contract)
    assert "output: (B, 4)" in format_contract(contract)
    assert contract.example_inputs is not None
    assert contract.example_inputs[0][1] == 8


def test_bad_mlp_contract_unsat() -> None:
    contract = _contract(BadMLP(), (torch.randn(2, 8),), ["B,D"])
    assert contract.satisfiable is False
    texts = _texts(contract)
    assert "D == 8" in texts
    assert "16 == 32" in texts


class ViewModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.size(0), 64)


def test_view_contract() -> None:
    contract = _contract(ViewModel(), (torch.randn(2, 4, 8),), ["B,S,H"])
    assert contract.satisfiable is True
    assert "S*H == 64" in _texts(contract)
    assert "output: (B, 64)" in format_contract(contract)


class AssertModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        torch._assert(x.shape[0] == x.shape[1], "batch == seq")
        return x @ x


def test_assert_contract() -> None:
    contract = _contract(AssertModel(), (torch.randn(2, 2, 2),), ["B,S,H"])
    assert contract.satisfiable is True
    texts = _texts(contract)
    assert "B == S" in texts
    assert "S == H" in texts
    assert "output: (B, S, H)" in format_contract(contract)


class View4DBad(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.size(0), 64)


def test_view_4d_contract() -> None:
    contract = _contract(View4DBad(), (torch.randn(2, 3, 4, 5),), ["B,C,H,W"])
    assert contract.satisfiable is True
    assert "C*H*W == 64" in _texts(contract)
    assert "output: (B, 64)" in format_contract(contract)


def test_example_inputs_execute() -> None:
    cases = [
        (MLP(), ["B,D"], (torch.randn(2, 8),)),
        (ViewModel(), ["B,S,H"], (torch.randn(2, 4, 8),)),
        (AssertModel(), ["B,S,H"], (torch.randn(2, 2, 2),)),
        (View4DBad(), ["B,C,H,W"], (torch.randn(2, 3, 4, 5),)),
    ]
    for model, spec, example in cases:
        contract = _contract(model, example, spec)
        assert contract.example_inputs is not None
        inputs = tuple(torch.randn(*shape) for shape in contract.example_inputs)
        with torch.no_grad():
            out = model(*inputs)
        assert out is not None
