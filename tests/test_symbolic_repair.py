"""符号目标 + Z3 蕴含验证的修复测试。"""

from __future__ import annotations

from examples.control_flow import IfModel
from examples.mlp import MLP
from examples.repair import BranchLinear, FlattenLinear, LoopView, TwoBranchView, TwoInputModel

from shapefix.repair.synthesis import repair_model
from shapefix.repair.target import ExpectedOutput, RepairSpec, SymbolicTarget


def _repair(model, target: SymbolicTarget, max_edits: int = 2):
    return repair_model(model, RepairSpec(symbolic=target, max_edits=max_edits))


def _edit_texts(result):
    return [[edit.describe() for edit in candidate.edits] for candidate in result.candidates]


def test_symbolic_if_model() -> None:
    target = SymbolicTarget(("B", "S", "H"), expected_tokens=("B", "S*H"))
    result = _repair(IfModel(), target)
    assert result.status == "repaired"
    assert result.symbolic is not None
    assert result.symbolic.feasible_paths == 2
    assert result.symbolic.failing_paths == 1
    texts = [text for edits in _edit_texts(result) for text in edits]
    assert any("view/reshape target constant -> -1" in text for text in texts)


def test_symbolic_mlp_with_target_condition() -> None:
    target = SymbolicTarget(("B", "D"), condition="D == 16", expected_tokens=("B", "4"))
    result = _repair(MLP(), target)
    assert result.status == "repaired"
    texts = {tuple(group) for group in _edit_texts(result)}
    assert ("fc1.in_features -> 16",) in texts
    assert ("insert Linear(16, 8) adapter before fc1",) in texts


def test_symbolic_mlp_without_condition_is_not_found() -> None:
    target = SymbolicTarget(("B", "D"), expected_tokens=("B", "4"))
    result = _repair(MLP(), target)
    assert result.status == "not_found"
    assert result.candidates == []


def test_symbolic_static_loop() -> None:
    target = SymbolicTarget(("B", "S", "H"), expected_tokens=("B", "S*H"))
    result = _repair(LoopView(), target)
    assert result.status == "repaired"
    texts = [text for edits in _edit_texts(result) for text in edits]
    assert any("view/reshape target constant -> -1" in text for text in texts)


def test_symbolic_two_branch() -> None:
    target = SymbolicTarget(("B", "S", "H"), expected_tokens=("B", "S*H"))
    result = _repair(TwoBranchView(), target)
    assert result.status == "repaired"
    assert result.candidates
    assert result.candidates[0].cost == 2


def test_symbolic_flatten_before_linear() -> None:
    target = SymbolicTarget(
        ("B", "S", "H"),
        condition="S == 8 and H == 8",
        expected_tokens=("B", "4"),
    )
    result = _repair(FlattenLinear(), target)
    assert result.status == "repaired"
    texts = [text for group in _edit_texts(result) for text in group]
    assert any("insert flatten(1)" in text for text in texts)


def test_symbolic_multi_input() -> None:
    target = SymbolicTarget(
        (("B", "D"), ("B", "D")),
        condition="D == 16",
        expected_tokens=("B", "4"),
    )
    result = _repair(TwoInputModel(), target)
    assert result.status == "repaired"
    texts = {tuple(group) for group in _edit_texts(result)}
    assert ("fc.in_features -> 16",) in texts
    assert ("insert Linear(16, 8) adapter before fc",) in texts


def test_symbolic_expected_cases() -> None:
    target = SymbolicTarget(
        (("B", "D"),),
        condition="D == 16 or D == 8",
        expected_cases=(
            ExpectedOutput("D > 8", ("B", "2")),
            ExpectedOutput("D <= 8", ("B", "4")),
        ),
    )
    result = _repair(BranchLinear(), target)
    assert result.status == "repaired"
    texts = {tuple(group) for group in _edit_texts(result)}
    assert ("fc_big.in_features -> 16",) in texts


def test_multiple_symbolic_targets() -> None:
    targets = [
        SymbolicTarget(("B", "S", "H"), condition="S > 64", expected_tokens=("B", "S*H")),
        SymbolicTarget(("B", "S", "H"), condition="S <= 64", expected_tokens=("B", "S*H")),
    ]
    result = repair_model(IfModel(), RepairSpec(symbolics=targets))
    assert result.status == "repaired"
    assert len(result.symbolics) == 2
    texts = [text for group in _edit_texts(result) for text in group]
    assert any("view/reshape target constant -> -1" in text for text in texts)
