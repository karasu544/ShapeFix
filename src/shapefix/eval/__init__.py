"""评测：bug 注入、真实执行验证与内置修复 benchmark。"""

from shapefix.eval.benchmark import (
    BenchmarkCase,
    CaseResult,
    build_cases,
    evaluate_benchmark,
    evaluate_case,
    run_benchmark,
)
from shapefix.eval.inject import BUG_KINDS, SUPPORTED_BUG_KINDS, BugKind, inject
from shapefix.eval.validate import ExecutionResult, run_shape_test, run_with_shapes

__all__ = [
    "BUG_KINDS",
    "BenchmarkCase",
    "BugKind",
    "CaseResult",
    "ExecutionResult",
    "SUPPORTED_BUG_KINDS",
    "build_cases",
    "evaluate_benchmark",
    "evaluate_case",
    "inject",
    "run_benchmark",
    "run_shape_test",
    "run_with_shapes",
]
