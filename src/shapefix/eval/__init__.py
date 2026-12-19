"""评测：bug 注入、真实执行验证与内置修复 benchmark。"""

from shapefix.eval.benchmark import (
    BenchmarkCase,
    BoundaryCase,
    BoundaryResult,
    CaseResult,
    ChallengeCase,
    ChallengeResult,
    build_boundary_cases,
    build_cases,
    build_challenge_cases,
    evaluate_benchmark,
    evaluate_boundary,
    evaluate_boundary_case,
    evaluate_case,
    evaluate_challenge,
    evaluate_challenge_case,
    run_benchmark,
)
from shapefix.eval.inject import BUG_KINDS, BugKind, inject
from shapefix.eval.validate import ExecutionResult, run_shape_test, run_with_shapes

__all__ = [
    "BUG_KINDS",
    "BenchmarkCase",
    "BoundaryCase",
    "BoundaryResult",
    "BugKind",
    "CaseResult",
    "ChallengeCase",
    "ChallengeResult",
    "ExecutionResult",
    "build_boundary_cases",
    "build_cases",
    "build_challenge_cases",
    "evaluate_benchmark",
    "evaluate_boundary",
    "evaluate_boundary_case",
    "evaluate_case",
    "evaluate_challenge",
    "evaluate_challenge_case",
    "inject",
    "run_benchmark",
    "run_shape_test",
    "run_with_shapes",
]
