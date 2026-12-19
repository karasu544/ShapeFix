"""用真实 PyTorch 执行一段前向，供 eager 验证与修复 benchmark 使用。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from shapefix.repair.target import ShapeTest


@dataclass
class ExecutionResult:
    """一次真实执行的结果。"""

    ok: bool
    error: str | None = None
    output_shape: tuple[int, ...] | None = None


def run_shape_test(module: nn.Module, test: ShapeTest) -> ExecutionResult:
    """按一个 ShapeTest 构造真实输入并执行，检查异常和输出形状。"""
    try:
        with torch.no_grad():
            inputs = [torch.randn(*shape) for shape in test.input_shapes]
            output = module(*inputs)
    except Exception as exc:  # noqa: BLE001 - 评测需要捕获任意运行时错误
        return ExecutionResult(ok=False, error=f"{type(exc).__name__}: {exc}")
    if not isinstance(output, torch.Tensor):
        return ExecutionResult(ok=False, error="模型输出不是单个 Tensor")
    shape = tuple(output.shape)
    if test.expected_output is not None and shape != test.expected_output:
        return ExecutionResult(
            ok=False,
            error=f"输出形状 {shape} != 期望 {test.expected_output}",
            output_shape=shape,
        )
    return ExecutionResult(ok=True, output_shape=shape)


def run_with_shapes(module: Any, shapes: list[tuple[int, ...]]) -> Exception | None:
    """按给定具体形状构造输入并执行；返回异常对象，正常结束返回 ``None``。"""
    try:
        with torch.no_grad():
            inputs = [torch.randn(*shape) for shape in shapes]
            module(*inputs)
    except Exception as exc:  # noqa: BLE001 - 评测需要捕获任意异常
        return exc
    return None
