"""基于形状测试的目标导向修复合成。"""

from __future__ import annotations

import ast
import itertools
import json
from dataclasses import dataclass, field
from typing import Any

from rich.console import Console
from torch import nn

from shapefix.contracts.types import Contract
from shapefix.domain.poly import Poly
from shapefix.domain.value import AbsTensor, AbsVal
from shapefix.frontend.ast_frontend import (
    CallRecord,
    UnsupportedError,
    analyze_paths,
    get_forward_ast,
)
from shapefix.frontend.lift import SymbolicSpec, build_spec
from shapefix.frontend.loader import load_model, make_example_inputs
from shapefix.repair.edits import (
    AdapterEdit,
    CallArgOpEdit,
    Edit,
    GuardEdit,
    ModuleEdit,
    ViewEdit,
    apply_edits,
    edits_conflict,
    find_call,
)
from shapefix.repair.provenance import dynamic_backward_slice
from shapefix.repair.rank import Candidate, rank_candidates
from shapefix.repair.target import (
    ExpectedOutput,
    RepairSpec,
    ShapeTest,
    SymbolicTarget,
    parse_input_shapes,
    parse_input_token_groups,
    parse_shape,
    parse_tokens,
)


@dataclass
class TestDiagnosis:
    test: ShapeTest
    passed: bool
    reasons: list[str] = field(default_factory=list)
    output_shape: tuple[int, ...] | None = None
    records: list[CallRecord] = field(default_factory=list)
    output_deps: tuple[int, ...] = ()


@dataclass
class SymbolicDiagnosis:
    target: SymbolicTarget
    passed: bool
    reasons: list[str] = field(default_factory=list)
    feasible_paths: int = 0
    failing_paths: int = 0


@dataclass
class RepairResult:
    status: str
    tests: list[TestDiagnosis]
    candidates: list[Candidate] = field(default_factory=list)
    message: str = ""
    searches: int = 0
    symbolic: SymbolicDiagnosis | None = None
    symbolics: list[SymbolicDiagnosis] = field(default_factory=list)


def _shape_tuple(shape: tuple[Any, ...] | None) -> tuple[int, ...] | None:
    if shape is None:
        return None
    out: list[int] = []
    for d in shape:
        if isinstance(d, Poly) and d.is_const():
            out.append(d.const_value())
        else:
            return None
    return tuple(out)


def _output_shape(value: AbsVal) -> tuple[int, ...] | None:
    if isinstance(value, AbsTensor):
        return _shape_tuple(value.shape)
    return None


def _build_specs(tests: list[ShapeTest]) -> list[SymbolicSpec]:
    specs: list[SymbolicSpec] = []
    for test in tests:
        raw = [",".join(str(d) for d in shape) for shape in test.input_shapes]
        example = make_example_inputs(raw)
        specs.append(build_spec(raw, example))
    return specs


def _check_test(
    contract: Contract, records: list[CallRecord], expected: tuple[int, ...] | None
) -> tuple[bool, list[str], tuple[int, ...] | None]:
    reasons: list[str] = []
    output = _output_shape(contract.output)
    if contract.hard_errors or any(r.hard_errors for r in records):
        reasons.append("存在结构/硬错误")
    if any(r.unknown for r in records):
        reasons.append("存在未建模算子")
    if any(r.errors for r in records):
        reasons.append("前置条件不成立")
    if contract.satisfiable is False:
        reasons.append("约束不可满足")
    elif contract.satisfiable is None:
        reasons.append("约束可满足性未知")
    if any(p.condition for p in contract.paths) or len(contract.paths) > 1:
        reasons.append("路径条件未确定")
    if output is None:
        reasons.append("输出形状未知")
    elif expected is not None and output != expected:
        reasons.append(f"输出形状 {output} != 期望 {expected}")
    return not reasons, reasons, output


def _diagnose(
    model: nn.Module,
    tests: list[ShapeTest],
    specs: list[SymbolicSpec],
    *,
    fdef_override: ast.FunctionDef | None = None,
) -> list[TestDiagnosis]:
    diagnoses: list[TestDiagnosis] = []
    for test, spec in zip(tests, specs, strict=True):
        contract, traces = analyze_paths(model, spec, fdef_override=fdef_override)
        records = [record for trace in traces for record in trace.records]
        output_deps = tuple(dict.fromkeys(dep for trace in traces for dep in trace.output_deps))
        passed, reasons, output = _check_test(contract, records, test.expected_output)
        diagnoses.append(
            TestDiagnosis(
                test=test,
                passed=passed,
                reasons=reasons,
                output_shape=output,
                records=records,
                output_deps=output_deps,
            )
        )
    return diagnoses


# ---------------------------------------------------------------------------
# 候选生成
# ---------------------------------------------------------------------------


def _target_dim_nodes(call: ast.Call) -> list[tuple[ast.expr, tuple[int, ...]]]:
    if not isinstance(call.func, ast.Attribute) or call.func.attr not in ("view", "reshape"):
        return []
    nodes = list(call.args)
    if len(nodes) == 1 and isinstance(nodes[0], (ast.Tuple, ast.List)):
        return [(el, (0, i)) for i, el in enumerate(nodes[0].elts)]
    return [(node, (i,)) for i, node in enumerate(nodes)]


def _view_candidates(
    record: CallRecord, fdef: ast.FunctionDef, expected: tuple[int, ...] | None
) -> list[ViewEdit]:
    if record.lineno is None or record.col_offset is None:
        return []
    call = find_call(fdef, record.lineno, record.col_offset)
    if call is None:
        return []
    if not isinstance(call.func, ast.Attribute) or call.func.attr not in ("view", "reshape"):
        return []
    # 避免把 torch.reshape(x, ...) 里第一个张量参数误当成目标维度
    if isinstance(call.func.value, ast.Name) and call.func.value.id in (
        "torch",
        "F",
        "functional",
        "nn",
    ):
        return []
    dims = _target_dim_nodes(call)
    if not dims:
        return []
    edits: list[ViewEdit] = []
    for j, (node, path) in enumerate(dims):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, int)
            and not isinstance(node.value, bool)
            and node.value > 0
        ):
            edits.append(
                ViewEdit(
                    lineno=record.lineno,
                    col_offset=record.col_offset,
                    kind="constant_minus_one",
                    arg_path=path,
                    new_value=-1,
                    risk=2,
                )
            )
            if expected is not None and len(expected) == len(dims):
                new_value = expected[j]
                if new_value > 0 and new_value != node.value:
                    edits.append(
                        ViewEdit(
                            lineno=record.lineno,
                            col_offset=record.col_offset,
                            kind="constant_value",
                            arg_path=path,
                            new_value=new_value,
                            risk=3,
                        )
                    )
    skip_batch = (
        len(dims) == 2
        and _is_batch_dim(dims[0][0])
        and isinstance(dims[1][0], ast.Constant)
        and isinstance(dims[1][0].value, int)
        and dims[1][0].value > 0
    )
    if not skip_batch:
        edits.append(
            ViewEdit(
                lineno=record.lineno,
                col_offset=record.col_offset,
                kind="batch_minus_one",
                risk=2,
            )
        )
    return edits


def _is_batch_dim(node: ast.expr) -> bool:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "size"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == 0
    ):
        return True
    return (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "shape"
        and isinstance(node.slice, ast.Constant)
        and node.slice.value == 0
    )


def _const_dim(d: Any) -> int | None:
    if isinstance(d, Poly) and d.is_const():
        return d.const_value()
    return None


def _const_product(dims: tuple[Any, ...]) -> int | None:
    product = 1
    for dim in dims:
        value = _const_dim(dim)
        if value is None:
            return None
        product *= value
    return product


def _matmul_transpose_candidates(record: CallRecord, fdef: ast.FunctionDef) -> set[Edit]:
    if record.lineno is None or record.col_offset is None:
        return set()
    if len(record.input_shapes) != 2:
        return set()
    a, b = record.input_shapes
    if len(a) < 2 or len(b) < 2:
        return set()
    call = find_call(fdef, record.lineno, record.col_offset)
    if call is None or len(call.args) != 2:
        return set()
    a_swapped = list(a)
    a_swapped[-1], a_swapped[-2] = a_swapped[-2], a_swapped[-1]
    b_swapped = list(b)
    b_swapped[-1], b_swapped[-2] = b_swapped[-2], b_swapped[-1]
    edits: set[Edit] = set()
    if tuple(a_swapped)[-1] == b[-2]:
        edits.add(
            CallArgOpEdit(
                lineno=record.lineno,
                col_offset=record.col_offset,
                arg_index=0,
                op="transpose_last2",
                risk=3,
            )
        )
    if a[-1] == tuple(b_swapped)[-2]:
        edits.add(
            CallArgOpEdit(
                lineno=record.lineno,
                col_offset=record.col_offset,
                arg_index=1,
                op="transpose_last2",
                risk=3,
            )
        )
    return edits


def _producer(records: list[CallRecord], index: int, input_shape: Any) -> CallRecord | None:
    target = records[index]
    for prev in reversed(records[:index]):
        if (
            prev.output_shape == input_shape
            and prev.module_path is not None
            and prev.module_path != target.module_path
            and prev.op in ("linear", "conv1d", "conv2d", "conv3d", "embedding")
        ):
            return prev
    return None


def _producer_edit(
    model: nn.Module, producer: CallRecord, consumer: nn.Module
) -> ModuleEdit | None:
    if producer.module_path is None:
        return None
    try:
        producer_module = model.get_submodule(producer.module_path)
    except AttributeError:
        return None
    target: int | None = None
    kind: str | None = None
    if isinstance(producer_module, nn.Linear):
        if isinstance(consumer, nn.Linear):
            target, kind = consumer.in_features, "linear_out"
        elif isinstance(consumer, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            target, kind = consumer.in_channels, "linear_out"
        elif isinstance(consumer, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            target, kind = consumer.num_features, "linear_out"
        elif isinstance(consumer, nn.LayerNorm) and len(consumer.normalized_shape) == 1:
            target, kind = int(consumer.normalized_shape[0]), "linear_out"
        if target is not None and target != producer_module.out_features:
            return ModuleEdit(kind, producer.module_path, target)  # type: ignore[arg-type]
    elif isinstance(producer_module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        if isinstance(consumer, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            target, kind = consumer.in_channels, "conv_out"
        elif isinstance(consumer, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            target, kind = consumer.num_features, "conv_out"
        elif isinstance(consumer, nn.Linear):
            target, kind = consumer.in_features, "conv_out"
        if target is not None and target != producer_module.out_channels:
            return ModuleEdit(kind, producer.module_path, target)  # type: ignore[arg-type]
    elif isinstance(producer_module, nn.Embedding):
        if isinstance(consumer, nn.Linear):
            target, kind = consumer.in_features, "embedding_dim"
        elif isinstance(consumer, nn.LayerNorm) and len(consumer.normalized_shape) == 1:
            target, kind = int(consumer.normalized_shape[0]), "embedding_dim"
        if target is not None and target != producer_module.embedding_dim:
            return ModuleEdit(kind, producer.module_path, target)  # type: ignore[arg-type]
    return None


def _generate_edits(
    model: nn.Module,
    fdef: ast.FunctionDef,
    tests: list[ShapeTest],
    diagnoses: list[TestDiagnosis],
    max_candidates: int,
) -> list[Edit]:
    edits: set[Edit] = set()
    for test, diag in zip(tests, diagnoses, strict=True):
        if diag.passed:
            continue
        bad_ids = {r.record_id for r in diag.records if r.errors or r.hard_errors}
        output_mismatch = (
            test.expected_output is not None and diag.output_shape != test.expected_output
        )
        start_ids = set(bad_ids)
        if output_mismatch:
            start_ids.update(diag.output_deps)
        if start_ids:
            slice_ = dynamic_backward_slice(diag.records, start_ids)
            allowed_ids = {r.record_id for r in slice_.records}
            control_origins = slice_.control_origins
        else:
            allowed_ids = {r.record_id for r in diag.records}
            control_origins = [
                origin for record in diag.records for origin in record.control_origins
            ]
        for origin in control_origins:
            if origin.kind == "if" and not origin.inlined:
                edits.add(GuardEdit(origin.lineno, origin.col_offset))

        for index, record in enumerate(diag.records):
            if record.record_id not in allowed_ids or record.unknown:
                continue
            if record.op in ("view", "reshape") and not record.inlined:
                edits.update(_view_candidates(record, fdef, test.expected_output))
            if record.op in ("matmul", "bmm", "mm"):
                if not record.inlined:
                    edits.update(_matmul_transpose_candidates(record, fdef))
                continue
            if record.module_path is None:
                continue
            try:
                module = model.get_submodule(record.module_path)
            except AttributeError:
                continue

            input_shape = record.input_shapes[0] if record.input_shapes else None
            if isinstance(module, nn.Linear):
                if record.errors or record.hard_errors:
                    if input_shape:
                        actual = _const_dim(input_shape[-1])
                        if actual is not None and actual != module.in_features:
                            edits.add(ModuleEdit("linear_in", record.module_path, actual))
                            if (
                                not record.inlined
                                and record.lineno is not None
                                and record.col_offset is not None
                            ):
                                call = find_call(fdef, record.lineno, record.col_offset)
                                if call is not None and call.args:
                                    edits.add(
                                        AdapterEdit(
                                            lineno=record.lineno,
                                            col_offset=record.col_offset,
                                            module_path=record.module_path,
                                            adapter_name=(
                                                f"_shapefix_adapter_{record.lineno}_"
                                                f"{record.col_offset}"
                                            ),
                                            in_value=actual,
                                            out_value=module.in_features,
                                            kind="linear",
                                        )
                                    )
                    if (
                        input_shape
                        and len(input_shape) > 2
                        and not record.inlined
                        and record.lineno is not None
                        and record.col_offset is not None
                    ):
                        call = find_call(fdef, record.lineno, record.col_offset)
                        if call is not None and call.args:
                            for start in range(1, len(input_shape)):
                                product = _const_product(input_shape[start:])
                                if product == module.in_features:
                                    edits.add(
                                        CallArgOpEdit(
                                            lineno=record.lineno,
                                            col_offset=record.col_offset,
                                            arg_index=0,
                                            op="flatten",
                                            arg=start,
                                            risk=2,
                                        )
                                    )
                    producer = _producer(diag.records, index, input_shape)
                    if producer is not None and producer.record_id in allowed_ids:
                        producer_edit = _producer_edit(model, producer, module)
                        if producer_edit is not None:
                            edits.add(producer_edit)
                elif output_mismatch and test.expected_output is not None:
                    rec_out = _shape_tuple(record.output_shape)
                    if (
                        rec_out is not None
                        and rec_out == diag.output_shape
                        and len(test.expected_output) == len(rec_out)
                    ):
                        new_out = test.expected_output[-1]
                        if new_out != module.out_features:
                            edits.add(ModuleEdit("linear_out", record.module_path, new_out))
            elif isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                if record.errors or record.hard_errors:
                    if input_shape is not None and len(input_shape) > 1:
                        actual = _const_dim(input_shape[1])
                        if actual is not None and actual != module.in_channels:
                            edits.add(ModuleEdit("conv_in", record.module_path, actual))
                            if (
                                not record.inlined
                                and record.lineno is not None
                                and record.col_offset is not None
                            ):
                                call = find_call(fdef, record.lineno, record.col_offset)
                                if call is not None and call.args:
                                    conv_kind = {
                                        nn.Conv1d: "conv1d",
                                        nn.Conv2d: "conv2d",
                                        nn.Conv3d: "conv3d",
                                    }[type(module)]
                                    edits.add(
                                        AdapterEdit(
                                            lineno=record.lineno,
                                            col_offset=record.col_offset,
                                            module_path=record.module_path,
                                            adapter_name=(
                                                f"_shapefix_adapter_{record.lineno}_"
                                                f"{record.col_offset}"
                                            ),
                                            in_value=actual,
                                            out_value=module.in_channels,
                                            kind=conv_kind,
                                        )
                                    )
                    producer = _producer(diag.records, index, input_shape)
                    if producer is not None and producer.record_id in allowed_ids:
                        producer_edit = _producer_edit(model, producer, module)
                        if producer_edit is not None:
                            edits.add(producer_edit)
                elif output_mismatch and test.expected_output is not None:
                    rec_out = _shape_tuple(record.output_shape)
                    if (
                        rec_out is not None
                        and rec_out == diag.output_shape
                        and len(rec_out) > 1
                        and len(test.expected_output) == len(rec_out)
                    ):
                        new_out = test.expected_output[1]
                        if new_out != module.out_channels:
                            edits.add(ModuleEdit("conv_out", record.module_path, new_out))
            elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                if record.errors or record.hard_errors:
                    if input_shape is not None and len(input_shape) > 1:
                        actual = _const_dim(input_shape[1])
                        if actual is not None and actual != module.num_features:
                            edits.add(
                                ModuleEdit(
                                    "batchnorm_features",
                                    record.module_path,
                                    actual,
                                )
                            )
                    producer = _producer(diag.records, index, input_shape)
                    if producer is not None and producer.record_id in allowed_ids:
                        producer_edit = _producer_edit(model, producer, module)
                        if producer_edit is not None:
                            edits.add(producer_edit)
            elif isinstance(module, nn.LayerNorm):
                if record.errors or record.hard_errors:
                    normalized = tuple(int(v) for v in module.normalized_shape)
                    if input_shape:
                        take = min(len(normalized), len(input_shape))
                        actual_dims = input_shape[-take:]
                        vals = tuple(_const_dim(d) for d in actual_dims)
                        if all(v is not None for v in vals):
                            new_shape = tuple(int(v) for v in vals if v is not None)
                            if new_shape != normalized:
                                edits.add(
                                    ModuleEdit(
                                        "layernorm_shape",
                                        record.module_path,
                                        new_shape,
                                    )
                                )
                    producer = _producer(diag.records, index, input_shape)
                    if producer is not None and producer.record_id in allowed_ids:
                        producer_edit = _producer_edit(model, producer, module)
                        if producer_edit is not None:
                            edits.add(producer_edit)
            elif (
                isinstance(module, nn.Embedding)
                and output_mismatch
                and test.expected_output is not None
            ):
                rec_out = _shape_tuple(record.output_shape)
                if (
                    rec_out is not None
                    and rec_out == diag.output_shape
                    and len(test.expected_output) == len(rec_out)
                ):
                    new_out = test.expected_output[-1]
                    if new_out != module.embedding_dim:
                        edits.add(ModuleEdit("embedding_dim", record.module_path, new_out))

    ordered = sorted(edits, key=lambda e: (e.risk, e.describe()))
    return ordered[:max_candidates]


# ---------------------------------------------------------------------------
# 搜索与验证
# ---------------------------------------------------------------------------


def repair_model(model: nn.Module, spec: RepairSpec) -> RepairResult:
    targets = spec.all_symbolics()
    if targets and spec.tests:
        raise ValueError("不能同时指定具体形状测试和符号目标")
    if not targets and not spec.tests:
        raise ValueError("至少需要一个形状测试")
    try:
        base_fdef, _ = get_forward_ast(model)
    except UnsupportedError as exc:
        return RepairResult(status="unsupported", tests=[], message=str(exc))
    if targets:
        from shapefix.repair.symbolic import repair_symbolic

        return repair_symbolic(model, spec, base_fdef)
    specs = _build_specs(spec.tests)
    base = _diagnose(model, spec.tests, specs)
    if all(d.passed for d in base):
        return RepairResult(status="already_satisfied", tests=base, message="所有目标测试已通过")

    candidates = _generate_edits(model, base_fdef, spec.tests, base, spec.max_candidates)
    if not candidates:
        return RepairResult(
            status="not_found",
            tests=base,
            message="没有生成任何候选修改",
        )

    verified: list[Candidate] = []
    searches = 0
    budget = 500
    exhausted = False
    for depth in range(1, spec.max_edits + 1):
        depth_found: list[Candidate] = []
        for combo in itertools.combinations(candidates, depth):
            if edits_conflict(list(combo)):
                continue
            searches += 1
            if searches > budget:
                exhausted = True
                break
            new_model, new_fdef = apply_edits(model, base_fdef, list(combo))
            diag = _diagnose(new_model, spec.tests, specs, fdef_override=new_fdef)
            if all(d.passed for d in diag):
                depth_found.append(
                    Candidate(
                        edits=list(combo),
                        cost=depth,
                        risk=sum(e.risk for e in combo),
                        verified=True,
                    )
                )
        if depth_found:
            verified = rank_candidates(depth_found)
            break
        if exhausted:
            break

    if verified:
        return RepairResult(
            status="repaired",
            tests=base,
            candidates=verified,
            message=f"找到 {len(verified)} 个已验证修复",
            searches=searches,
        )
    return RepairResult(
        status="not_found",
        tests=base,
        message=(
            "搜索预算内未找到修复"
            if exhausted
            else f"在最多 {spec.max_edits} 个编辑内未找到已验证修复"
        ),
        searches=searches,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _symbolic_to_json(diagnosis: SymbolicDiagnosis) -> dict[str, Any]:
    return {
        "target": diagnosis.target.label(),
        "passed": diagnosis.passed,
        "reasons": diagnosis.reasons,
        "feasible_paths": diagnosis.feasible_paths,
        "failing_paths": diagnosis.failing_paths,
    }


def _result_to_json(result: RepairResult) -> dict[str, Any]:
    return {
        "status": result.status,
        "message": result.message,
        "searches": result.searches,
        "tests": [
            {
                "name": d.test.name,
                "input_shapes": [list(shape) for shape in d.test.input_shapes],
                "input_shape": list(d.test.input_shape),
                "expected_output": list(d.test.expected_output) if d.test.expected_output else None,
                "passed": d.passed,
                "reasons": d.reasons,
                "output_shape": list(d.output_shape) if d.output_shape else None,
            }
            for d in result.tests
        ],
        "candidates": [
            {
                "edits": [e.describe() for e in c.edits],
                "cost": c.cost,
                "risk": c.risk,
                "verified": c.verified,
            }
            for c in result.candidates
        ],
        "symbolic": (None if result.symbolic is None else _symbolic_to_json(result.symbolic)),
        "symbolics": [_symbolic_to_json(d) for d in result.symbolics],
    }


def _is_concrete_target(raw: str) -> bool:
    try:
        parse_input_shapes(raw)
        return True
    except ValueError:
        return False


def _parse_expected_spec(
    raw: str,
) -> tuple[tuple[str, ...] | None, tuple[ExpectedOutput, ...]]:
    """解析符号目标的期望输出；支持 ``cond => B,64 | cond => B,S*H``。"""
    if "=>" not in raw:
        return parse_tokens(raw), ()
    cases: list[ExpectedOutput] = []
    for part in raw.split("|"):
        if "=>" not in part:
            raise ValueError(f"期望输出 case 必须包含 =>: {part!r}")
        condition, output = part.split("=>", 1)
        cases.append(
            ExpectedOutput(
                condition=condition.strip() or None,
                output=parse_tokens(output),
            )
        )
    return None, tuple(cases)


def run_repair(
    target: str,
    target_shapes: list[str],
    expected_outputs: list[str],
    as_json: bool,
    max_edits: int = 2,
    target_condition: str | list[str] = "",
) -> int:
    console = Console()
    if not target_shapes:
        console.print("[red]至少需要一个 --target-shape[/red]")
        return 2
    if expected_outputs and len(expected_outputs) != len(target_shapes):
        console.print("[red]--expected-output 的数量必须与 --target-shape 一致[/red]")
        return 2
    if isinstance(target_condition, list):
        conditions = target_condition
    else:
        conditions = [target_condition] if target_condition else []
    if conditions and len(conditions) != len(target_shapes):
        console.print("[red]--target-condition 的数量必须与 --target-shape 一致[/red]")
        return 2
    concrete = [_is_concrete_target(raw) for raw in target_shapes]
    if any(not flag for flag in concrete):
        if not all(not flag for flag in concrete):
            console.print("[red]不能混合具体形状测试和符号目标[/red]")
            return 2
        if conditions and any(not condition for condition in conditions):
            console.print("[red]符号目标条件不能为空[/red]")
            return 2
        try:
            symbolics: list[SymbolicTarget] = []
            for i, raw in enumerate(target_shapes):
                expected_tokens: tuple[str, ...] | None = None
                expected_cases: tuple[ExpectedOutput, ...] = ()
                if expected_outputs:
                    expected_tokens, expected_cases = _parse_expected_spec(expected_outputs[i])
                symbolics.append(
                    SymbolicTarget(
                        inputs=parse_input_token_groups(raw),
                        condition=(conditions[i] if conditions else None),
                        expected_tokens=expected_tokens,
                        expected_cases=expected_cases,
                        name=f"symbolic{i}",
                    )
                )
        except ValueError as exc:
            console.print(f"[red]{exc}[/red]")
            return 2
        spec = RepairSpec(tests=[], symbolics=symbolics, max_edits=max_edits)
    else:
        if conditions:
            console.print("[red]--target-condition 只用于符号目标[/red]")
            return 2
        try:
            tests = [
                ShapeTest(
                    input_shapes=parse_input_shapes(raw),
                    expected_output=parse_shape(expected) if expected else None,
                    name=f"test{i}",
                )
                for i, (raw, expected) in enumerate(
                    zip(
                        target_shapes,
                        expected_outputs or [""] * len(target_shapes),
                        strict=True,
                    ),
                    1,
                )
            ]
        except ValueError as exc:
            console.print(f"[red]{exc}[/red]")
            return 2
        spec = RepairSpec(tests=tests, max_edits=max_edits)
    try:
        model = load_model(target)
    except Exception as exc:
        console.print(f"[red]{exc}[/red]")
        return 2

    try:
        result = repair_model(model, spec)
    except Exception as exc:
        console.print(f"[red]修复失败: {exc}[/red]")
        return 2

    if as_json:
        console.print_json(json.dumps(_result_to_json(result), ensure_ascii=False))
    else:
        if result.symbolics or result.symbolic is not None:
            diagnoses = result.symbolics or (
                [result.symbolic] if result.symbolic is not None else []
            )
            for diagnosis in diagnoses:
                console.print(f"target: {diagnosis.target.label()}")
                if diagnosis.reasons:
                    console.print("reasons: " + "; ".join(diagnosis.reasons))
                console.print(
                    f"feasible paths: {diagnosis.feasible_paths}, "
                    f"failing paths: {diagnosis.failing_paths}"
                )
        else:
            console.print("target tests:")
            for test_diagnosis in result.tests:
                label_status = "PASS" if test_diagnosis.passed else "FAIL"
                line = f"  {test_diagnosis.test.label()}  [{label_status}]"
                if test_diagnosis.reasons:
                    line += "  " + "; ".join(test_diagnosis.reasons)
                console.print(line)
        console.print(f"status: {result.status}")
        if result.message:
            console.print(result.message)
        if result.candidates:
            console.print("candidates:")
            for idx, candidate in enumerate(result.candidates, 1):
                edits = "; ".join(e.describe() for e in candidate.edits)
                console.print(f"  {idx}. {edits}  (cost={candidate.cost}, risk={candidate.risk})")
        if result.searches:
            console.print(f"searched candidates: {result.searches}")

    return 0 if result.status in ("already_satisfied", "repaired") else 1
