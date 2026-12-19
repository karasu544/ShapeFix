"""bug 注入与修复评测测试。"""

from __future__ import annotations

from shapefix.eval.benchmark import (
    build_boundary_cases,
    build_cases,
    build_challenge_cases,
    evaluate_benchmark,
    evaluate_boundary,
    evaluate_case,
    evaluate_challenge,
)


def test_benchmark_smoke() -> None:
    case = next(case for case in build_cases() if case.name == "view_a")
    result = evaluate_case(case)
    assert result.correct_ok
    assert result.buggy_fails
    assert result.buggy_detected
    assert not result.correct_false_positive
    assert result.repair_status == "repaired"
    assert result.top1_eager


def test_benchmark_all_cases() -> None:
    results, summary = evaluate_benchmark()
    assert len(results) == 10
    assert summary["correct_ok"] == len(results)
    assert summary["buggy_fails"] == len(results)
    assert summary["shape_repaired"] == len(results)
    assert summary["top1"] == len(results)
    assert summary["topk"] == len(results)
    assert summary["buggy_detected"] == len(results)
    assert summary["false_positives"] == 0
    assert summary["tpr"] == 1.0
    assert summary["fpr"] == 0.0


def test_boundary_cases() -> None:
    assert len(build_boundary_cases()) == 4
    results, summary = evaluate_boundary()
    assert summary["cases"] == len(results)
    assert summary["handled"] == len(results)
    assert all(result.handled for result in results)


def test_challenge_cases() -> None:
    assert len(build_challenge_cases()) == 3
    results, summary = evaluate_challenge()
    assert summary["cases"] == len(results)
    assert summary["statuses"] == {"repaired": 2, "not_found": 1}
    assert summary["top1"] == 2
    assert summary["topk"] == 2
    assert summary["handled"] == 3
