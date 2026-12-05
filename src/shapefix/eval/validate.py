"""用真实 PyTorch 执行一段前向，返回捕获到的异常（用于验证反例）。"""

from __future__ import annotations

from typing import Any

import torch


def run_with_shapes(module: Any, shapes: list[tuple[int, ...]]) -> Exception | None:
    """按给定具体形状构造输入并执行；返回异常对象，正常结束返回 ``None``。"""
    try:
        inputs = [torch.randn(*shape) for shape in shapes]
        module(*inputs)
    except Exception as exc:  # noqa: BLE001 - 评测需要捕获任意异常
        return exc
    return None
