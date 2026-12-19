"""控制流 AST 前端测试。"""

from __future__ import annotations

import torch
from examples.control_flow import AssertIf, BranchOutput, IfModel, LoopModel
from torch import nn

from shapefix.contracts.infer import format_contract
from shapefix.frontend.ast_frontend import has_control_flow, infer_contract_ast
from shapefix.frontend.lift import build_spec
from shapefix.frontend.loader import make_example_inputs


def _contract(model: nn.Module, spec: list[str]):
    example = make_example_inputs(spec)
    return infer_contract_ast(model, build_spec(spec, example))


def test_if_model() -> None:
    model = IfModel()
    contract = _contract(model, ["B,S,H"])
    assert has_control_flow(model) is True
    assert contract.satisfiable is True
    assert len(contract.paths) == 2
    text = format_contract(contract)
    assert "condition: S > 64" in text
    assert "condition: S <= 64" in text
    assert "output: (B, 64)" in text
    assert "output: (B, S*H)" in text
    assert "S <= 64" in text

    assert contract.example_inputs is not None
    with torch.no_grad():
        model(*(torch.randn(*shape) for shape in contract.example_inputs))


def test_loop_model() -> None:
    model = LoopModel()
    contract = _contract(model, ["B,S,H"])
    assert contract.satisfiable is True
    assert "output: (B, S*H)" in format_contract(contract)
    assert contract.example_inputs is not None
    with torch.no_grad():
        model(*(torch.randn(*shape) for shape in contract.example_inputs))


def test_branch_output() -> None:
    model = BranchOutput()
    contract = _contract(model, ["B,S,H"])
    assert contract.satisfiable is True
    text = format_contract(contract)
    assert "(S > 4 or S*H == 64)" in text
    assert contract.example_inputs is not None
    with torch.no_grad():
        model(*(torch.randn(*shape) for shape in contract.example_inputs))


def test_assert_if() -> None:
    model = AssertIf()
    contract = _contract(model, ["B,S,H"])
    assert contract.satisfiable is True
    text = format_contract(contract)
    assert "condition: H > 8" in text
    assert "condition: H <= 8" in text
    assert "B == S" in text
    assert contract.example_inputs is not None
    with torch.no_grad():
        model(*(torch.randn(*shape) for shape in contract.example_inputs))


class ModuleListModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(8, 16), nn.Linear(16, 4)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


def test_module_list_loop() -> None:
    model = ModuleListModel()
    contract = _contract(model, ["B,D"])
    assert contract.satisfiable is True
    assert "D == 8" in format_contract(contract)
    assert "output: (B, 4)" in format_contract(contract)


class WhileModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        i = 0
        while i < 2:
            x = x.view(x.size(0), -1)
            i = i + 1
        return x


def test_static_while() -> None:
    contract = _contract(WhileModel(), ["B,S,H"])
    assert contract.satisfiable is True
    assert "output: (B, S*H)" in format_contract(contract)


class PyAssertModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.shape[0] == x.shape[1]
        return x.view(x.size(0), -1)


def test_python_assert() -> None:
    contract = _contract(PyAssertModel(), ["B,S,H"])
    assert contract.satisfiable is True
    assert "B == S" in format_contract(contract)
