"""内置修复评测：注入已知形状错误，运行修复，并用真实 PyTorch 验证候选。

本批评测覆盖当前已经支持的五类 bug：
- Linear.in_features；
- Conv.in_channels；
- view/reshape 目标；
- 显式 matmul 参数上的 transpose；
- if guard 反转。

每条候选 edit 都会真正应用到一个模型副本，再按测试形状执行 PyTorch；
这样评测不依赖修复器自身的形状分析结论。
"""

from __future__ import annotations

import ast
import copy
import json
import time
import types
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import torch
from rich.console import Console
from rich.table import Table
from torch import nn

from shapefix.eval.inject import BugKind, inject
from shapefix.eval.validate import run_shape_test
from shapefix.frontend.ast_frontend import get_forward_ast
from shapefix.repair.edits import apply_edits
from shapefix.repair.rank import Candidate
from shapefix.repair.synthesis import repair_model
from shapefix.repair.target import RepairSpec, ShapeTest


class _MLP(nn.Module):
    def __init__(self, in_features: int, hidden: int, out_features: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden)
        self.fc2 = nn.Linear(hidden, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


class _Conv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class _ViewModelA(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.size(0), -1)


class _ViewModelB(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.size(0), -1)


class _TransposeModelA(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x, x.transpose(-1, -2))


class _TransposeModelB(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x.transpose(-1, -2), x)


class _GuardModelA(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc_big = nn.Linear(16, 2)
        self.fc_small = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] > 8:
            return self.fc_big(x)
        return self.fc_small(x)


class _GuardModelB(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc_big = nn.Linear(12, 3)
        self.fc_small = nn.Linear(4, 6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] > 4:
            return self.fc_big(x)
        return self.fc_small(x)


class _BranchBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] > 8:
            return self.fc(x)
        return self.fc(x)


class _BranchCustomModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block = _BranchBlock()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _InnerViewBlock(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.size(0), 64)


class _InnerViewModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block = _InnerViewBlock()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _UnsqueezeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x).unsqueeze(1)


class _RNNModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.rnn = nn.RNN(8, 4, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rnn(x)


class _TwoBugMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(12, 16)
        self.fc2 = nn.Linear(12, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


class _ThreeBugMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(12, 16)
        self.fc2 = nn.Linear(12, 16)
        self.fc3 = nn.Linear(12, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(torch.relu(self.fc2(torch.relu(self.fc1(x)))))


class _TwoBranchBugs(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc_big = nn.Linear(20, 2)
        self.fc_small = nn.Linear(12, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] > 8:
            return self.fc_big(x)
        return self.fc_small(x)


class _DeepMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(16, 24)
        self.fc2 = nn.Linear(24, 24)
        self.fc3 = nn.Linear(24, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(torch.relu(self.fc2(torch.relu(self.fc1(x)))))


class _TwoInputMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.fc(x + y)


class _Conv1dModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(3, 4, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class _Conv3dModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv3d(3, 4, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class _ViewModelD(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.size(0), 8, -1)


class _GuardModelC(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc_big = nn.Linear(24, 5)
        self.fc_small = nn.Linear(12, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] > 12:
            return self.fc_big(x)
        return self.fc_small(x)


class _GuardModelD(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc_big = nn.Linear(12, 3)
        self.fc_small = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] > 8 and x.ndim == 2:
            return self.fc_big(x)
        return self.fc_small(x)


class _TwoConvBugs(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(4, 4, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(5, 4, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.conv1(x))


class _ThreeConvBugs(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(4, 4, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(5, 4, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(5, 4, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv3(self.conv2(self.conv1(x)))


class _TwoViewBugs(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.view(x.size(0), 16)
        return y.view(y.size(0), 64)


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    kind: BugKind
    factory: Callable[[], nn.Module]
    tests: tuple[ShapeTest, ...]


@dataclass(frozen=True)
class BoundaryCase:
    name: str
    factory: Callable[[], nn.Module]
    tests: tuple[ShapeTest, ...]
    expected_statuses: tuple[str, ...]
    description: str = ""


@dataclass
class BoundaryResult:
    name: str
    expected_statuses: tuple[str, ...]
    status: str
    handled: bool
    candidate_count: int
    description: str = ""
    error: str | None = None


@dataclass(frozen=True)
class ChallengeCase:
    name: str
    factory: Callable[[], nn.Module]
    tests: tuple[ShapeTest, ...]
    expected_statuses: tuple[str, ...]
    description: str = ""


@dataclass
class ChallengeResult:
    name: str
    expected_statuses: tuple[str, ...]
    status: str
    handled: bool
    candidate_count: int
    top1_eager: bool
    topk_eager: bool
    eager_verified: int
    searched: int
    top1_edit: str = ""
    description: str = ""
    error: str | None = None


@dataclass
class CaseResult:
    name: str
    kind: str
    correct_ok: bool
    buggy_fails: bool
    repair_status: str
    candidate_count: int
    top1_eager: bool
    topk_eager: bool
    eager_verified: int
    searched: int
    top1_edit: str = ""
    buggy_failures: list[str] = field(default_factory=list)
    buggy_detected: bool = False
    correct_false_positive: bool = False
    error: str | None = None
    repair_seconds: float = 0.0
    total_seconds: float = 0.0


def build_cases() -> list[BenchmarkCase]:
    """返回当前评测阶段的内置 bug 注入 case。"""
    return [
        BenchmarkCase(
            name="linear_mlp_a",
            kind=BugKind.WRONG_IN_FEATURES,
            factory=lambda: _MLP(8, 16, 4),
            tests=(ShapeTest(((2, 8),), (2, 4), name="target"),),
        ),
        BenchmarkCase(
            name="linear_mlp_b",
            kind=BugKind.WRONG_IN_FEATURES,
            factory=lambda: _MLP(12, 20, 5),
            tests=(ShapeTest(((3, 12),), (3, 5), name="target"),),
        ),
        BenchmarkCase(
            name="conv_a",
            kind=BugKind.WRONG_CHANNELS,
            factory=lambda: _Conv(3, 8),
            tests=(ShapeTest(((2, 3, 8, 8),), (2, 8, 8, 8), name="target"),),
        ),
        BenchmarkCase(
            name="conv_b",
            kind=BugKind.WRONG_CHANNELS,
            factory=lambda: _Conv(6, 4),
            tests=(ShapeTest(((2, 6, 6, 6),), (2, 4, 6, 6), name="target"),),
        ),
        BenchmarkCase(
            name="view_a",
            kind=BugKind.WRONG_RESHAPE,
            factory=_ViewModelA,
            tests=(
                ShapeTest(((2, 8, 7),), (2, 56), name="target"),
                ShapeTest(((2, 1, 1),), (2, 1), name="passing"),
            ),
        ),
        BenchmarkCase(
            name="view_b",
            kind=BugKind.WRONG_RESHAPE,
            factory=_ViewModelB,
            tests=(
                ShapeTest(((2, 4, 7),), (2, 28), name="target"),
                ShapeTest(((2, 1, 1),), (2, 1), name="passing"),
            ),
        ),
        BenchmarkCase(
            name="transpose_arg1",
            kind=BugKind.DROP_TRANSPOSE,
            factory=_TransposeModelA,
            tests=(
                ShapeTest(((2, 8, 4),), (2, 8, 8), name="target"),
                ShapeTest(((2, 8, 8),), (2, 8, 8), name="passing"),
            ),
        ),
        BenchmarkCase(
            name="transpose_arg0",
            kind=BugKind.DROP_TRANSPOSE,
            factory=_TransposeModelB,
            tests=(
                ShapeTest(((2, 8, 4),), (2, 4, 4), name="target"),
                ShapeTest(((2, 8, 8),), (2, 8, 8), name="passing"),
            ),
        ),
        BenchmarkCase(
            name="guard_a",
            kind=BugKind.WRONG_GUARD,
            factory=_GuardModelA,
            tests=(
                ShapeTest(((2, 16),), (2, 2), name="big"),
                ShapeTest(((2, 8),), (2, 4), name="small"),
            ),
        ),
        BenchmarkCase(
            name="guard_b",
            kind=BugKind.WRONG_GUARD,
            factory=_GuardModelB,
            tests=(
                ShapeTest(((2, 12),), (2, 3), name="big"),
                ShapeTest(((2, 4),), (2, 6), name="small"),
            ),
        ),
        BenchmarkCase(
            name="linear_deep",
            kind=BugKind.WRONG_IN_FEATURES,
            factory=_DeepMLP,
            tests=(ShapeTest(((2, 16),), (2, 8), name="target"),),
        ),
        BenchmarkCase(
            name="linear_two_input",
            kind=BugKind.WRONG_IN_FEATURES,
            factory=_TwoInputMLP,
            tests=(ShapeTest(((2, 8), (2, 8)), (2, 4), name="target"),),
        ),
        BenchmarkCase(
            name="conv1d_a",
            kind=BugKind.WRONG_CHANNELS,
            factory=_Conv1dModel,
            tests=(ShapeTest(((2, 3, 8),), (2, 4, 8), name="target"),),
        ),
        BenchmarkCase(
            name="conv3d_a",
            kind=BugKind.WRONG_CHANNELS,
            factory=_Conv3dModel,
            tests=(ShapeTest(((2, 3, 4, 4, 4),), (2, 4, 4, 4, 4), name="target"),),
        ),
        BenchmarkCase(
            name="view_c",
            kind=BugKind.WRONG_RESHAPE,
            factory=_ViewModelA,
            tests=(
                ShapeTest(((2, 4, 8, 8),), (2, 256), name="target"),
                ShapeTest(((2, 1, 1, 1),), (2, 1), name="passing"),
            ),
        ),
        BenchmarkCase(
            name="view_d",
            kind=BugKind.WRONG_RESHAPE,
            factory=_ViewModelD,
            tests=(
                ShapeTest(((2, 8, 7),), (2, 8, 7), name="target"),
                ShapeTest(((2, 2, 4),), (2, 8, 1), name="passing"),
            ),
        ),
        BenchmarkCase(
            name="transpose_arg1_wide",
            kind=BugKind.DROP_TRANSPOSE,
            factory=_TransposeModelA,
            tests=(
                ShapeTest(((2, 6, 8),), (2, 6, 6), name="target"),
                ShapeTest(((2, 8, 8),), (2, 8, 8), name="passing"),
            ),
        ),
        BenchmarkCase(
            name="transpose_arg0_wide",
            kind=BugKind.DROP_TRANSPOSE,
            factory=_TransposeModelB,
            tests=(
                ShapeTest(((2, 4, 8),), (2, 8, 8), name="target"),
                ShapeTest(((2, 8, 8),), (2, 8, 8), name="passing"),
            ),
        ),
        BenchmarkCase(
            name="guard_c",
            kind=BugKind.WRONG_GUARD,
            factory=_GuardModelC,
            tests=(
                ShapeTest(((2, 24),), (2, 5), name="big"),
                ShapeTest(((2, 12),), (2, 2), name="small"),
            ),
        ),
        BenchmarkCase(
            name="guard_d",
            kind=BugKind.WRONG_GUARD,
            factory=_GuardModelD,
            tests=(
                ShapeTest(((2, 12),), (2, 3), name="big"),
                ShapeTest(((2, 8),), (2, 4), name="small"),
            ),
        ),
    ]


def build_boundary_cases() -> list[BoundaryCase]:
    """返回用于展示当前能力边界的用例。期望结果由 case 自身声明。"""
    not_found = ("not_found",)
    return [
        BoundaryCase(
            name="custom_branch",
            factory=_BranchCustomModel,
            tests=(ShapeTest(((2, 16),), (2, 4), name="target"),),
            expected_statuses=not_found,
            description="自定义模块内部控制流未展开",
        ),
        BoundaryCase(
            name="inner_view",
            factory=_InnerViewModel,
            tests=(ShapeTest(((2, 8, 7),), (2, 56), name="target"),),
            expected_statuses=not_found,
            description="内联模块内部 view 不生成源码编辑",
        ),
        BoundaryCase(
            name="missing_unsqueeze",
            factory=_UnsqueezeModel,
            tests=(ShapeTest(((2, 8),), (2, 4), name="target"),),
            expected_statuses=not_found,
            description="缺少 squeeze/unsqueeze 候选",
        ),
        BoundaryCase(
            name="unsupported_rnn",
            factory=_RNNModel,
            tests=(ShapeTest(((2, 3, 8),), (2, 3, 4), name="target"),),
            expected_statuses=not_found,
            description="RNN 算子未建模",
        ),
    ]


def build_challenge_cases() -> list[ChallengeCase]:
    """返回超出单 bug 基线、但仍位于支持范围内的挑战用例。"""
    return [
        ChallengeCase(
            name="two_linear_bugs",
            factory=_TwoBugMLP,
            tests=(ShapeTest(((2, 8),), (2, 4), name="target"),),
            expected_statuses=("repaired",),
            description="两个 Linear 的 in_features 同时错误，需要 2 个编辑",
        ),
        ChallengeCase(
            name="three_linear_bugs",
            factory=_ThreeBugMLP,
            tests=(ShapeTest(((2, 8),), (2, 4), name="target"),),
            expected_statuses=("not_found",),
            description="三个 Linear 同时错误，超出默认 max_edits=2",
        ),
        ChallengeCase(
            name="two_branch_bugs",
            factory=_TwoBranchBugs,
            tests=(
                ShapeTest(((2, 16),), (2, 2), name="big"),
                ShapeTest(((2, 8),), (2, 4), name="small"),
            ),
            expected_statuses=("repaired",),
            description="两个分支各有一个 Linear 维度错误，需要 2 个编辑",
        ),
        ChallengeCase(
            name="two_conv_bugs",
            factory=_TwoConvBugs,
            tests=(ShapeTest(((2, 3, 8, 8),), (2, 4, 8, 8), name="target"),),
            expected_statuses=("repaired",),
            description="两个 Conv2d 的 in_channels 同时错误，需要 2 个编辑",
        ),
        ChallengeCase(
            name="three_conv_bugs",
            factory=_ThreeConvBugs,
            tests=(ShapeTest(((2, 3, 8, 8),), (2, 4, 8, 8), name="target"),),
            expected_statuses=("not_found",),
            description="三个 Conv2d 同时错误，超出默认 max_edits=2",
        ),
        ChallengeCase(
            name="two_view_bugs",
            factory=_TwoViewBugs,
            tests=(ShapeTest(((2, 4, 8),), (2, 32), name="target"),),
            expected_statuses=("repaired",),
            description="两个 view 目标同时错误，需要 2 个编辑",
        ),
    ]


def _materialize(model: nn.Module, fdef: ast.FunctionDef, source_model: nn.Module) -> nn.Module:
    new_model = copy.deepcopy(model)
    module_node = ast.Module(body=[fdef], type_ignores=[])
    ast.fix_missing_locations(module_node)
    code = compile(module_node, "<shapefix_benchmark>", "exec")
    source_func = getattr(source_model.forward, "__func__", source_model.forward)
    namespace = dict(getattr(source_func, "__globals__", {}))
    exec(code, namespace)
    new_func = namespace[fdef.name]
    new_model.forward = types.MethodType(new_func, new_model)
    return new_model


def _apply_candidate(model: nn.Module, candidate: Candidate) -> nn.Module:
    base_fdef, _ = get_forward_ast(model)
    new_model, new_fdef = apply_edits(model, base_fdef, candidate.edits)
    return _materialize(new_model, new_fdef, model)


def _eager_candidate_checks(
    model: nn.Module, candidates: list[Candidate], tests: tuple[ShapeTest, ...]
) -> list[bool]:
    checks: list[bool] = []
    for candidate in candidates:
        try:
            materialized = _apply_candidate(model, candidate)
        except Exception:  # noqa: BLE001 - 候选无法应用即记为未通过
            checks.append(False)
            continue
        checks.append(all(run_shape_test(materialized, test).ok for test in tests))
    return checks


def evaluate_case(case: BenchmarkCase, top_k: int = 3) -> CaseResult:
    """对一个 case 注入 bug、运行修复，并执行真实 PyTorch 验证。"""
    started = time.perf_counter()
    correct = case.factory()
    correct_ok = all(run_shape_test(correct, test).ok for test in case.tests)
    try:
        correct_result = repair_model(correct, RepairSpec(tests=list(case.tests)))
        correct_false_positive = any(not diag.passed for diag in correct_result.tests)
    except Exception:  # noqa: BLE001 - 形状诊断异常视为检测失败
        correct_false_positive = True
    buggy = inject(correct, case.kind)
    buggy_results = [run_shape_test(buggy, test) for test in case.tests]
    buggy_failures = [
        test.label()
        for test, result in zip(case.tests, buggy_results, strict=True)
        if not result.ok
    ]
    repair_started = time.perf_counter()
    try:
        result = repair_model(buggy, RepairSpec(tests=list(case.tests)))
    except Exception as exc:  # noqa: BLE001 - 评测需要记录而不是中断
        return CaseResult(
            name=case.name,
            kind=str(case.kind),
            correct_ok=correct_ok,
            buggy_fails=bool(buggy_failures),
            repair_status="error",
            candidate_count=0,
            top1_eager=False,
            topk_eager=False,
            eager_verified=0,
            searched=0,
            buggy_failures=buggy_failures,
            buggy_detected=False,
            correct_false_positive=correct_false_positive,
            error=f"{type(exc).__name__}: {exc}",
            repair_seconds=time.perf_counter() - repair_started,
            total_seconds=time.perf_counter() - started,
        )
    repair_seconds = time.perf_counter() - repair_started
    buggy_detected = any(not diag.passed for diag in result.tests)
    candidate_checks: list[bool] = []
    for candidate in result.candidates:
        try:
            materialized = _apply_candidate(buggy, candidate)
        except Exception:  # noqa: BLE001 - 候选无法应用即记为未通过
            candidate_checks.append(False)
            continue
        candidate_checks.append(all(run_shape_test(materialized, test).ok for test in case.tests))
    return CaseResult(
        name=case.name,
        kind=str(case.kind),
        correct_ok=correct_ok,
        buggy_fails=bool(buggy_failures),
        repair_status=result.status,
        candidate_count=len(result.candidates),
        top1_eager=bool(candidate_checks and candidate_checks[0]),
        topk_eager=any(candidate_checks[:top_k]),
        eager_verified=sum(candidate_checks),
        searched=result.searches,
        top1_edit=result.candidates[0].describe() if result.candidates else "",
        buggy_failures=buggy_failures,
        buggy_detected=buggy_detected,
        correct_false_positive=correct_false_positive,
        repair_seconds=repair_seconds,
        total_seconds=time.perf_counter() - started,
    )


def summarize(results: list[CaseResult], top_k: int) -> dict[str, object]:
    cases = len(results)
    return {
        "cases": cases,
        "top_k": top_k,
        "correct_ok": sum(result.correct_ok for result in results),
        "buggy_fails": sum(result.buggy_fails for result in results),
        "shape_repaired": sum(result.repair_status == "repaired" for result in results),
        "top1": sum(result.top1_eager for result in results),
        "topk": sum(result.topk_eager for result in results),
        "buggy_detected": sum(result.buggy_detected for result in results),
        "false_positives": sum(result.correct_false_positive for result in results),
        "tpr": (sum(result.buggy_detected for result in results) / cases if cases else 0.0),
        "fpr": (sum(result.correct_false_positive for result in results) / cases if cases else 0.0),
        "mean_candidates": (
            sum(result.candidate_count for result in results) / cases if cases else 0.0
        ),
        "mean_repair_seconds": (
            sum(result.repair_seconds for result in results) / cases if cases else 0.0
        ),
        "mean_total_seconds": (
            sum(result.total_seconds for result in results) / cases if cases else 0.0
        ),
    }


def evaluate_benchmark(
    cases: list[BenchmarkCase] | None = None, top_k: int = 3
) -> tuple[list[CaseResult], dict[str, object]]:
    selected = cases if cases is not None else build_cases()
    results = [evaluate_case(case, top_k=top_k) for case in selected]
    return results, summarize(results, top_k)


def evaluate_boundary_case(case: BoundaryCase) -> BoundaryResult:
    """运行一个边界用例，只记录结果是否符合预期状态，不做 eager 修复。"""
    model = case.factory()
    try:
        result = repair_model(model, RepairSpec(tests=list(case.tests)))
    except Exception as exc:  # noqa: BLE001 - 边界用例需要记录未捕获异常
        return BoundaryResult(
            name=case.name,
            expected_statuses=case.expected_statuses,
            status="error",
            handled=False,
            candidate_count=0,
            description=case.description,
            error=f"{type(exc).__name__}: {exc}",
        )
    return BoundaryResult(
        name=case.name,
        expected_statuses=case.expected_statuses,
        status=result.status,
        handled=result.status in case.expected_statuses,
        candidate_count=len(result.candidates),
        description=case.description,
    )


def evaluate_boundary(
    cases: list[BoundaryCase] | None = None,
) -> tuple[list[BoundaryResult], dict[str, object]]:
    selected = cases if cases is not None else build_boundary_cases()
    results = [evaluate_boundary_case(case) for case in selected]
    statuses: dict[str, int] = {}
    for result in results:
        statuses[result.status] = statuses.get(result.status, 0) + 1
    summary: dict[str, object] = {
        "cases": len(results),
        "handled": sum(result.handled for result in results),
        "statuses": statuses,
    }
    return results, summary


def evaluate_challenge_case(case: ChallengeCase, top_k: int = 3) -> ChallengeResult:
    """运行需要多个编辑的挑战用例，并验证候选是否真的修复。"""
    model = case.factory()
    try:
        result = repair_model(model, RepairSpec(tests=list(case.tests)))
    except Exception as exc:  # noqa: BLE001
        return ChallengeResult(
            name=case.name,
            expected_statuses=case.expected_statuses,
            status="error",
            handled=False,
            candidate_count=0,
            top1_eager=False,
            topk_eager=False,
            eager_verified=0,
            searched=0,
            description=case.description,
            error=f"{type(exc).__name__}: {exc}",
        )
    checks = _eager_candidate_checks(model, result.candidates, case.tests)
    return ChallengeResult(
        name=case.name,
        expected_statuses=case.expected_statuses,
        status=result.status,
        handled=result.status in case.expected_statuses,
        candidate_count=len(result.candidates),
        top1_eager=bool(checks and checks[0]),
        topk_eager=any(checks[:top_k]),
        eager_verified=sum(checks),
        searched=result.searches,
        top1_edit=result.candidates[0].describe() if result.candidates else "",
        description=case.description,
    )


def evaluate_challenge(
    cases: list[ChallengeCase] | None = None, top_k: int = 3
) -> tuple[list[ChallengeResult], dict[str, object]]:
    selected = cases if cases is not None else build_challenge_cases()
    results = [evaluate_challenge_case(case, top_k=top_k) for case in selected]
    statuses: dict[str, int] = {}
    for result in results:
        statuses[result.status] = statuses.get(result.status, 0) + 1
    summary: dict[str, object] = {
        "cases": len(results),
        "repaired": sum(result.status == "repaired" for result in results),
        "handled": sum(result.handled for result in results),
        "top1": sum(result.top1_eager for result in results),
        "topk": sum(result.topk_eager for result in results),
        "mean_candidates": (
            sum(result.candidate_count for result in results) / len(results) if results else 0.0
        ),
        "statuses": statuses,
    }
    return results, summary


def run_benchmark(*, as_json: bool = False, top_k: int = 3) -> int:
    results, summary = evaluate_benchmark(top_k=top_k)
    boundary_results, boundary_summary = evaluate_boundary()
    challenge_results, challenge_summary = evaluate_challenge(top_k=top_k)
    if as_json:
        print(
            json.dumps(
                {
                    "summary": summary,
                    "cases": [asdict(result) for result in results],
                    "boundary_summary": boundary_summary,
                    "boundary_cases": [asdict(result) for result in boundary_results],
                    "challenge_summary": challenge_summary,
                    "challenge_cases": [asdict(result) for result in challenge_results],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    console = Console(width=120)
    table = Table(title=f"ShapeFix repair benchmark (top-{top_k})")
    table.add_column("case")
    table.add_column("kind")
    table.add_column("status")
    table.add_column("cand", justify="right")
    table.add_column("top1")
    table.add_column("topk")
    table.add_column("eager", justify="right")
    table.add_column("time(s)", justify="right")
    for result in results:
        table.add_row(
            result.name,
            result.kind,
            result.repair_status,
            str(result.candidate_count),
            "Y" if result.top1_eager else "N",
            "Y" if result.topk_eager else "N",
            f"{result.eager_verified}/{result.candidate_count}",
            f"{result.total_seconds:.3f}",
        )
    console.print(table)
    console.print(
        f"cases: {summary['cases']}, correct models: {summary['correct_ok']}, "
        f"injected failures: {summary['buggy_fails']}, shape repaired: "
        f"{summary['shape_repaired']}, eager top1: {summary['top1']}, "
        f"eager top{top_k}: {summary['topk']}, TPR: {summary['buggy_detected']}/"
        f"{summary['cases']}, FPR: {summary['false_positives']}/{summary['cases']}, "
        f"mean repair time: {summary['mean_repair_seconds']:.3f}s"
    )
    challenge_table = Table(title="ShapeFix challenge suite")
    challenge_table.add_column("case")
    challenge_table.add_column("expected")
    challenge_table.add_column("status")
    challenge_table.add_column("cand", justify="right")
    challenge_table.add_column("top1")
    challenge_table.add_column("topk")
    challenge_table.add_column("description")
    for challenge in challenge_results:
        challenge_table.add_row(
            challenge.name,
            "/".join(challenge.expected_statuses),
            challenge.status,
            str(challenge.candidate_count),
            "Y" if challenge.top1_eager else "N",
            "Y" if challenge.topk_eager else "N",
            challenge.description,
        )
    console.print(challenge_table)
    console.print(
        f"challenge cases: {challenge_summary['cases']}, repaired: "
        f"{challenge_summary['repaired']}, top1: {challenge_summary['top1']}, "
        f"top{top_k}: {challenge_summary['topk']}, handled: "
        f"{challenge_summary['handled']}, statuses: {challenge_summary['statuses']}"
    )
    boundary_table = Table(title="ShapeFix boundary suite")
    boundary_table.add_column("case")
    boundary_table.add_column("expected")
    boundary_table.add_column("status")
    boundary_table.add_column("handled")
    boundary_table.add_column("cand", justify="right")
    boundary_table.add_column("description")
    for boundary in boundary_results:
        boundary_table.add_row(
            boundary.name,
            "/".join(boundary.expected_statuses),
            boundary.status,
            "Y" if boundary.handled else "N",
            str(boundary.candidate_count),
            boundary.description,
        )
    console.print(boundary_table)
    console.print(
        f"boundary cases: {boundary_summary['cases']}, handled as expected: "
        f"{boundary_summary['handled']}, breakdown: {boundary_summary['statuses']}"
    )
    return 0
