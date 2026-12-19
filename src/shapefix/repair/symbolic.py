"""符号目标下的修复：Z3 蕴含验证 + 源码/模块候选。"""

from __future__ import annotations

import ast
import itertools
from dataclasses import dataclass, field
from typing import Any

from torch import nn

from shapefix.contracts.types import Contract
from shapefix.domain.constraints import negate_constraint
from shapefix.domain.poly import Poly
from shapefix.domain.value import AbsTensor
from shapefix.frontend.ast_frontend import (
    CallRecord,
    PathTrace,
    analyze_paths,
)
from shapefix.frontend.lift import SymbolicSpec, build_spec
from shapefix.frontend.loader import make_example_inputs
from shapefix.repair.edits import (
    AdapterEdit,
    CallArgOpEdit,
    Edit,
    GuardEdit,
    ModuleEdit,
    apply_edits,
    edits_conflict,
    find_call,
)
from shapefix.repair.provenance import dynamic_backward_slice
from shapefix.repair.rank import Candidate, rank_candidates
from shapefix.repair.synthesis import (
    RepairResult,
    SymbolicDiagnosis,
    _producer,
    _producer_edit,
    _view_candidates,
)
from shapefix.repair.target import (
    RepairSpec,
    SymbolicTarget,
    parse_expected_tokens,
    parse_target_condition,
)
from shapefix.solver.encode import check_constraints


@dataclass
class SymbolicPathDiagnosis:
    trace: PathTrace
    feasible: bool
    passed: bool
    assumptions: list[Any] = field(default_factory=list)
    bad_record_ids: set[int] = field(default_factory=set)
    output_mismatch: bool = False
    reasons: list[str] = field(default_factory=list)


@dataclass
class SymbolicAnalysis:
    target: SymbolicTarget
    expected: tuple[Poly, ...] | None
    constraints: list[Any]
    contract: Contract
    paths: list[SymbolicPathDiagnosis]
    feasible_paths: int
    failing_paths: int
    unknown_paths: int
    passed: bool
    reasons: list[str]


def _implies(assumptions: list[Any], constraint: Any, nvars: int) -> bool | None:
    if constraint == ("false",):
        return False
    sat, _ = check_constraints([*assumptions, negate_constraint(constraint)], nvars)
    if sat is False:
        return True
    if sat is True:
        return False
    return None


def _unique_value(expr: Any, assumptions: list[Any], nvars: int) -> int | None:
    if not isinstance(expr, Poly):
        return None
    sat, model = check_constraints(assumptions, nvars)
    if not sat or model is None:
        return None
    value = expr.evaluate(model)
    if value <= 0:
        return None
    check, _ = check_constraints([*assumptions, ("ne", expr, Poly.const(nvars, value))], nvars)
    if check is False:
        return value
    return None


def _analyze_symbolic(
    model: nn.Module,
    spec: SymbolicSpec,
    target: SymbolicTarget,
    constraints: list[Any],
    expected: tuple[Poly, ...] | None,
    *,
    fdef_override: ast.FunctionDef | None = None,
) -> SymbolicAnalysis:
    nvars = spec.nvars
    contract, traces = analyze_paths(model, spec, fdef_override=fdef_override)
    paths: list[SymbolicPathDiagnosis] = []
    unknown_paths = 0
    feasible_paths = 0
    failing_paths = 0

    for trace in traces:
        assumptions = [*constraints, *trace.contract.condition]
        sat, _ = check_constraints(assumptions, nvars)
        if sat is False:
            continue
        if sat is None:
            unknown_paths += 1
            paths.append(
                SymbolicPathDiagnosis(
                    trace=trace,
                    feasible=False,
                    passed=False,
                    assumptions=assumptions,
                    reasons=["目标路径可行性未知"],
                )
            )
            continue

        feasible_paths += 1
        reasons: list[str] = []
        bad_ids: set[int] = set()

        for record in trace.records:
            if record.unknown:
                reasons.append(f"{record.op}: 存在未建模算子")
            if record.hard_errors:
                reasons.append(f"{record.op}: 存在硬错误")
                bad_ids.add(record.record_id)
            for constraint in record.errors:
                implied = _implies(assumptions, constraint, nvars)
                if implied is False:
                    bad_ids.add(record.record_id)
                    reasons.append(f"{record.op}: 前置条件不被目标蕴含")
                elif implied is None:
                    bad_ids.add(record.record_id)
                    reasons.append(f"{record.op}: 前置条件蕴含未知")

        output_mismatch = False
        if expected is not None:
            output = trace.contract.output
            if not isinstance(output, AbsTensor) or len(output.shape) != len(expected):
                output_mismatch = True
                reasons.append("输出形状未知或秩不符合期望")
            else:
                for out_dim, exp_dim in zip(output.shape, expected, strict=True):
                    implied = _implies(assumptions, ("eq", out_dim, exp_dim), nvars)
                    if implied is not True:
                        output_mismatch = True
                        reasons.append("输出形状不被目标蕴含")
                        break

        passed = not reasons
        if not passed:
            failing_paths += 1
        paths.append(
            SymbolicPathDiagnosis(
                trace=trace,
                feasible=True,
                passed=passed,
                assumptions=assumptions,
                bad_record_ids=bad_ids,
                output_mismatch=output_mismatch,
                reasons=reasons,
            )
        )

    overall_reasons: list[str] = []
    for path in paths:
        for reason in path.reasons:
            if reason not in overall_reasons:
                overall_reasons.append(reason)
    if feasible_paths == 0 and not overall_reasons:
        overall_reasons.append("目标条件下没有可达路径")
    passed = feasible_paths > 0 and failing_paths == 0 and unknown_paths == 0
    return SymbolicAnalysis(
        target=target,
        expected=expected,
        constraints=constraints,
        contract=contract,
        paths=paths,
        feasible_paths=feasible_paths,
        failing_paths=failing_paths,
        unknown_paths=unknown_paths,
        passed=passed,
        reasons=overall_reasons,
    )


def _symbolic_view_candidates(
    record: CallRecord,
    fdef: ast.FunctionDef,
    expected: tuple[Poly, ...] | None,
    assumptions: list[Any],
    nvars: int,
) -> set[Edit]:
    edits: set[Edit] = set()
    edits.update(_view_candidates(record, fdef, None))
    if expected is None:
        return edits
    values: list[int] = []
    for expr in expected:
        value = _unique_value(expr, assumptions, nvars)
        if value is None:
            return edits
        values.append(value)
    for edit in _view_candidates(record, fdef, tuple(values)):
        if edit.kind == "constant_value":
            edits.add(edit)
    return edits


def _product_poly(dims: tuple[Any, ...], nvars: int) -> Poly | None:
    product: Any = Poly.const(nvars, 1)
    for dim in dims:
        if not isinstance(dim, Poly):
            return None
        product = product * dim
    return product if isinstance(product, Poly) else None


def _matmul_transpose_symbolic(
    record: CallRecord,
    fdef: ast.FunctionDef,
    assumptions: list[Any],
    nvars: int,
) -> set[Edit]:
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
    if _implies(assumptions, ("eq", tuple(a_swapped)[-1], b[-2]), nvars) is True:
        edits.add(
            CallArgOpEdit(
                lineno=record.lineno,
                col_offset=record.col_offset,
                arg_index=0,
                op="transpose_last2",
                risk=3,
            )
        )
    if _implies(assumptions, ("eq", a[-1], tuple(b_swapped)[-2]), nvars) is True:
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


def _generate_symbolic_edits(
    model: nn.Module,
    fdef: ast.FunctionDef,
    analysis: SymbolicAnalysis,
    nvars: int,
    max_candidates: int,
) -> list[Edit]:
    edits: set[Edit] = set()
    for path in analysis.paths:
        if not path.feasible or path.passed:
            continue
        records = path.trace.records
        bad_ids = path.bad_record_ids
        if bad_ids and not path.output_mismatch:
            slice_ = dynamic_backward_slice(records, bad_ids)
            allowed_ids = {record.record_id for record in slice_.records}
            controls = slice_.control_origins
        else:
            allowed_ids = {record.record_id for record in records}
            controls = [origin for record in records for origin in record.control_origins]
        for origin in controls:
            if origin.kind == "if":
                edits.add(GuardEdit(origin.lineno, origin.col_offset))

        output = path.trace.contract.output
        output_shape = output.shape if isinstance(output, AbsTensor) else None
        for index, record in enumerate(records):
            if record.record_id not in allowed_ids or record.unknown:
                continue
            if record.op in ("view", "reshape"):
                edits.update(
                    _symbolic_view_candidates(
                        record, fdef, analysis.expected, path.assumptions, nvars
                    )
                )
            if record.op in ("matmul", "bmm", "mm"):
                edits.update(_matmul_transpose_symbolic(record, fdef, path.assumptions, nvars))
                continue
            if record.module_path is None:
                continue
            try:
                module = model.get_submodule(record.module_path)
            except AttributeError:
                continue
            input_shape = record.input_shapes[0] if record.input_shapes else None
            record_bad = record.record_id in bad_ids
            if isinstance(module, nn.Linear):
                if record_bad:
                    value = (
                        _unique_value(input_shape[-1], path.assumptions, nvars)
                        if input_shape
                        else None
                    )
                    if value is not None and value != module.in_features:
                        edits.add(ModuleEdit("linear_in", record.module_path, value))
                        if record.lineno is not None and record.col_offset is not None:
                            call = find_call(fdef, record.lineno, record.col_offset)
                            if call is not None and call.args:
                                edits.add(
                                    AdapterEdit(
                                        lineno=record.lineno,
                                        col_offset=record.col_offset,
                                        module_path=record.module_path,
                                        adapter_name=(
                                            f"_shapefix_adapter_{record.lineno}_{record.col_offset}"
                                        ),
                                        in_value=value,
                                        out_value=module.in_features,
                                        kind="linear",
                                    )
                                )
                    if (
                        input_shape
                        and len(input_shape) > 2
                        and record.lineno is not None
                        and record.col_offset is not None
                    ):
                        call = find_call(fdef, record.lineno, record.col_offset)
                        if call is not None and call.args:
                            for start in range(1, len(input_shape)):
                                product = _product_poly(tuple(input_shape[start:]), nvars)
                                if product is None:
                                    continue
                                if (
                                    _implies(
                                        path.assumptions,
                                        (
                                            "eq",
                                            product,
                                            Poly.const(nvars, module.in_features),
                                        ),
                                        nvars,
                                    )
                                    is True
                                ):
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
                    producer = _producer(records, index, input_shape)
                    if producer is not None and producer.record_id in allowed_ids:
                        producer_edit = _producer_edit(model, producer, module)
                        if producer_edit is not None:
                            edits.add(producer_edit)
                elif (
                    path.output_mismatch
                    and output_shape is not None
                    and record.output_shape == output_shape
                    and analysis.expected is not None
                    and len(analysis.expected) == len(output_shape)
                ):
                    new_out = _unique_value(analysis.expected[-1], path.assumptions, nvars)
                    if new_out is not None and new_out != module.out_features:
                        edits.add(ModuleEdit("linear_out", record.module_path, new_out))
            elif isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                if record_bad:
                    value = (
                        _unique_value(input_shape[1], path.assumptions, nvars)
                        if input_shape is not None and len(input_shape) > 1
                        else None
                    )
                    if value is not None and value != module.in_channels:
                        edits.add(ModuleEdit("conv_in", record.module_path, value))
                        if record.lineno is not None and record.col_offset is not None:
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
                                            f"_shapefix_adapter_{record.lineno}_{record.col_offset}"
                                        ),
                                        in_value=value,
                                        out_value=module.in_channels,
                                        kind=conv_kind,
                                    )
                                )
                    producer = _producer(records, index, input_shape)
                    if producer is not None and producer.record_id in allowed_ids:
                        producer_edit = _producer_edit(model, producer, module)
                        if producer_edit is not None:
                            edits.add(producer_edit)
                elif (
                    path.output_mismatch
                    and output_shape is not None
                    and record.output_shape == output_shape
                    and analysis.expected is not None
                    and len(output_shape) > 1
                    and len(analysis.expected) == len(output_shape)
                ):
                    new_out = _unique_value(analysis.expected[1], path.assumptions, nvars)
                    if new_out is not None and new_out != module.out_channels:
                        edits.add(ModuleEdit("conv_out", record.module_path, new_out))
            elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                if record_bad:
                    value = (
                        _unique_value(input_shape[1], path.assumptions, nvars)
                        if input_shape is not None and len(input_shape) > 1
                        else None
                    )
                    if value is not None and value != module.num_features:
                        edits.add(
                            ModuleEdit(
                                "batchnorm_features",
                                record.module_path,
                                value,
                            )
                        )
                    producer = _producer(records, index, input_shape)
                    if producer is not None and producer.record_id in allowed_ids:
                        producer_edit = _producer_edit(model, producer, module)
                        if producer_edit is not None:
                            edits.add(producer_edit)
            elif isinstance(module, nn.LayerNorm):
                if record_bad:
                    normalized = tuple(int(v) for v in module.normalized_shape)
                    if input_shape:
                        take = min(len(normalized), len(input_shape))
                        actual_dims = input_shape[-take:]
                        values: list[int] = []
                        for dim in actual_dims:
                            value = _unique_value(dim, path.assumptions, nvars)
                            if value is None:
                                values = []
                                break
                            values.append(value)
                        if values:
                            new_shape = tuple(values)
                            if new_shape != normalized:
                                edits.add(
                                    ModuleEdit(
                                        "layernorm_shape",
                                        record.module_path,
                                        new_shape,
                                    )
                                )
                    producer = _producer(records, index, input_shape)
                    if producer is not None and producer.record_id in allowed_ids:
                        producer_edit = _producer_edit(model, producer, module)
                        if producer_edit is not None:
                            edits.add(producer_edit)
            elif (
                isinstance(module, nn.Embedding)
                and path.output_mismatch
                and output_shape is not None
                and record.output_shape == output_shape
                and analysis.expected is not None
                and len(analysis.expected) == len(output_shape)
            ):
                new_out = _unique_value(analysis.expected[-1], path.assumptions, nvars)
                if new_out is not None and new_out != module.embedding_dim:
                    edits.add(ModuleEdit("embedding_dim", record.module_path, new_out))

    ordered = sorted(edits, key=lambda edit: (edit.risk, edit.describe()))
    return ordered[:max_candidates]


def _symbolic_spec(target: SymbolicTarget) -> SymbolicSpec:
    raw = [",".join(target.input_tokens)]
    example = make_example_inputs(raw)
    return build_spec(raw, example)


def repair_symbolic(model: nn.Module, spec: RepairSpec, base_fdef: ast.FunctionDef) -> RepairResult:
    target = spec.symbolic
    if target is None:
        raise ValueError("缺少符号目标")
    symbolic_spec = _symbolic_spec(target)
    nvars = symbolic_spec.nvars
    condition = parse_target_condition(target.condition, symbolic_spec.var_names)
    constraints: list[Any] = [] if condition is None else [condition]
    expected = parse_expected_tokens(target.expected_tokens, symbolic_spec.var_names)

    target_sat, _ = check_constraints(constraints, nvars)
    if target_sat is False:
        diagnosis = SymbolicDiagnosis(
            target=target,
            passed=False,
            reasons=["目标条件不可满足"],
            feasible_paths=0,
            failing_paths=0,
        )
        return RepairResult(
            status="not_found",
            tests=[],
            message="目标条件不可满足",
            symbolic=diagnosis,
        )
    if target_sat is None:
        diagnosis = SymbolicDiagnosis(
            target=target,
            passed=False,
            reasons=["目标条件可满足性未知"],
            feasible_paths=0,
            failing_paths=0,
        )
        return RepairResult(
            status="not_found",
            tests=[],
            message="目标条件可满足性未知",
            symbolic=diagnosis,
        )

    base = _analyze_symbolic(model, symbolic_spec, target, constraints, expected)
    base_summary = SymbolicDiagnosis(
        target=target,
        passed=base.passed,
        reasons=list(base.reasons),
        feasible_paths=base.feasible_paths,
        failing_paths=base.failing_paths,
    )
    if base.passed:
        return RepairResult(
            status="already_satisfied",
            tests=[],
            message="符号目标已经满足",
            symbolic=base_summary,
        )

    candidates = _generate_symbolic_edits(model, base_fdef, base, nvars, spec.max_candidates)
    if not candidates:
        return RepairResult(
            status="not_found",
            tests=[],
            message="没有生成任何候选修改",
            symbolic=base_summary,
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
            result = _analyze_symbolic(
                new_model,
                symbolic_spec,
                target,
                constraints,
                expected,
                fdef_override=new_fdef,
            )
            if result.passed:
                depth_found.append(
                    Candidate(
                        edits=list(combo),
                        cost=depth,
                        risk=sum(edit.risk for edit in combo),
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
            tests=[],
            candidates=verified,
            message=f"找到 {len(verified)} 个已验证修复",
            searches=searches,
            symbolic=base_summary,
        )
    return RepairResult(
        status="not_found",
        tests=[],
        message=(
            "搜索预算内未找到修复"
            if exhausted
            else f"在最多 {spec.max_edits} 个编辑内未找到已验证修复"
        ),
        searches=searches,
        symbolic=base_summary,
    )
