"""修复合成测试。"""

from __future__ import annotations

from examples.control_flow import IfModel
from examples.mlp import MLP, BadMLP
from examples.repair import LoopView, TwoBranchView

from shapefix.repair.synthesis import repair_model
from shapefix.repair.target import RepairSpec, ShapeTest


def _repair(model, tests, max_edits: int = 2):
    return repair_model(model, RepairSpec(tests=tests, max_edits=max_edits))


def _edit_texts(result):
    return [[edit.describe() for edit in candidate.edits] for candidate in result.candidates]


def test_mlp_in_features_repair() -> None:
    result = _repair(MLP(), [ShapeTest((2, 16), (2, 4))])
    assert result.status == "repaired"
    assert result.candidates
    assert _edit_texts(result)[0] == ["fc1.in_features -> 16"]


def test_mlp_out_features_repair() -> None:
    result = _repair(MLP(), [ShapeTest((2, 8), (2, 8))])
    assert result.status == "repaired"
    assert _edit_texts(result)[0] == ["fc2.out_features -> 8"]


def test_bad_mlp_returns_both_repairs() -> None:
    result = _repair(BadMLP(), [ShapeTest((2, 8), (2, 4))])
    assert result.status == "repaired"
    descriptions = {tuple(edits) for edits in _edit_texts(result)}
    assert ("fc1.out_features -> 32",) in descriptions
    assert ("fc2.in_features -> 16",) in descriptions


def test_if_model_repair_and_passing_test_is_kept() -> None:
    tests = [
        ShapeTest((2, 128, 8), (2, 1024), name="failing"),
        ShapeTest((2, 4, 8), (2, 32), name="passing"),
    ]
    result = _repair(IfModel(), tests)
    assert result.status == "repaired"
    assert result.tests[1].passed is True
    first = _edit_texts(result)[0]
    assert len(first) == 1
    assert "view/reshape" in first[0]


def test_two_branch_requires_two_edits() -> None:
    tests = [
        ShapeTest((2, 128, 8), (2, 1024)),
        ShapeTest((2, 4, 8), (2, 32)),
    ]
    result = _repair(TwoBranchView(), tests)
    assert result.status == "repaired"
    assert result.candidates
    assert all(c.cost == 2 for c in result.candidates)
    first = _edit_texts(result)[0]
    assert len(first) == 2
    assert any("forward:3" in text for text in first)
    assert any("forward:4" in text for text in first)


def test_static_loop_body_edit_covers_iterations() -> None:
    tests = [
        ShapeTest((2, 4, 8), (2, 32)),
        ShapeTest((3, 4, 8), (3, 32)),
    ]
    result = _repair(LoopView(), tests)
    assert result.status == "repaired"
    assert result.candidates
    first = result.candidates[0]
    assert first.cost == 1
    assert len(first.edits) == 1
    assert first.edits[0].describe().startswith("forward:4 view/reshape")


def test_already_satisfied() -> None:
    result = _repair(MLP(), [ShapeTest((2, 8), (2, 4))])
    assert result.status == "already_satisfied"
    assert result.candidates == []


def test_not_found_when_output_is_impossible() -> None:
    result = _repair(IfModel(), [ShapeTest((2, 4, 8), (2, 64))])
    assert result.status == "not_found"
