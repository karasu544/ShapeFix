"""bug 注入与修复评测测试。"""

from __future__ import annotations

from shapefix.eval.benchmark import build_cases, evaluate_benchmark, evaluate_case


def test_benchmark_smoke() -> None:
    case = next(case for case in build_cases() if case.name == "view_a")
    result = evaluate_case(case)
    assert result.correct_ok
    assert result.buggy_fails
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
