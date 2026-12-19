"""修复合成测试。"""

from __future__ import annotations

from examples.control_flow import IfModel
from examples.mlp import MLP, BadMLP
from examples.repair import (
    BatchNormModel,
    ConvModel,
    EmbeddingModel,
    EmbeddingOutModel,
    FlattenLinear,
    LayerNormModel,
    LoopView,
    TransposeMatMul,
    TwoBranchView,
    TwoInputModel,
)

from shapefix.frontend.ast_frontend import analyze_ast
from shapefix.frontend.lift import build_spec
from shapefix.frontend.loader import make_example_inputs
from shapefix.repair.provenance import dynamic_backward_slice
from shapefix.repair.synthesis import repair_model
from shapefix.repair.target import RepairSpec, ShapeTest


def _repair(model, tests, max_edits: int = 2):
    return repair_model(model, RepairSpec(tests=tests, max_edits=max_edits))


def _edit_texts(result):
    return [[edit.describe() for edit in candidate.edits] for candidate in result.candidates]


def test_mlp_in_features_repair() -> None:
    result = _repair(MLP(), [ShapeTest((2, 16), (2, 4))])
    assert result.status == "repaired"
    descriptions = {tuple(group) for group in _edit_texts(result)}
    assert ("fc1.in_features -> 16",) in descriptions
    assert ("insert Linear(16, 8) adapter before fc1",) in descriptions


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


def test_guard_candidate_from_control_origin() -> None:
    result = _repair(IfModel(), [ShapeTest((2, 128, 8), (2, 1024))])
    assert result.status == "repaired"
    texts = [text for edits in _edit_texts(result) for text in edits]
    assert any("if condition -> not" in text for text in texts)


def test_dynamic_backward_slice_follows_data_dependencies() -> None:
    example = make_example_inputs(["2,8"])
    spec = build_spec(["2,8"], example)
    _, records = analyze_ast(BadMLP(), spec)
    failed = {record.record_id for record in records if record.errors or record.hard_errors}
    slice_ = dynamic_backward_slice(records, failed)
    paths = {record.module_path for record in slice_.records}
    assert {"fc1", "fc2"} <= paths


def test_conv_in_channels_and_adapter() -> None:
    result = _repair(ConvModel(), [ShapeTest((2, 4, 8, 8), (2, 8, 8, 8))])
    assert result.status == "repaired"
    descriptions = {tuple(group) for group in _edit_texts(result)}
    assert ("conv.in_channels -> 4",) in descriptions
    assert ("insert conv2d 1x1 adapter (4 -> 3) before conv",) in descriptions


def test_batchnorm_features_candidate() -> None:
    result = _repair(BatchNormModel(), [ShapeTest((2, 4, 4, 4), (2, 4, 4, 4))])
    assert result.status == "repaired"
    assert _edit_texts(result)[0] == ["bn.num_features -> 4"]


def test_layernorm_shape_candidate() -> None:
    result = _repair(LayerNormModel(), [ShapeTest((2, 4, 6), (2, 4, 6))])
    assert result.status == "repaired"
    assert _edit_texts(result)[0] == ["ln.normalized_shape -> (6)"]


def test_embedding_repair() -> None:
    result = _repair(EmbeddingModel(), [ShapeTest((2, 3), (2, 3, 4))])
    assert result.status == "repaired"
    descriptions = {tuple(group) for group in _edit_texts(result)}
    assert ("fc.in_features -> 8",) in descriptions
    assert ("insert Linear(8, 16) adapter before fc",) in descriptions
    assert ("emb.embedding_dim -> 16",) in descriptions


def test_embedding_output_mismatch() -> None:
    result = _repair(EmbeddingOutModel(), [ShapeTest((2, 3), (2, 3, 16))])
    assert result.status == "repaired"
    assert ("emb.embedding_dim -> 16",) in {tuple(group) for group in _edit_texts(result)}


def test_flatten_before_linear() -> None:
    result = _repair(FlattenLinear(), [ShapeTest((2, 8, 8), (2, 4))])
    assert result.status == "repaired"
    texts = [text for group in _edit_texts(result) for text in group]
    assert any("insert flatten(1)" in text for text in texts)


def test_transpose_before_matmul() -> None:
    result = _repair(TransposeMatMul(), [ShapeTest((2, 8, 4), (2, 8, 8))])
    assert result.status == "repaired"
    texts = [text for group in _edit_texts(result) for text in group]
    assert any("arg 1 insert transpose(-1, -2)" in text for text in texts)


def test_multi_input_shape_test() -> None:
    test = ShapeTest(
        input_shapes=((2, 16), (2, 16)),
        expected_output=(2, 4),
    )
    result = _repair(TwoInputModel(), [test])
    assert result.status == "repaired"
    descriptions = {tuple(group) for group in _edit_texts(result)}
    assert ("fc.in_features -> 16",) in descriptions
    assert ("insert Linear(16, 8) adapter before fc",) in descriptions
