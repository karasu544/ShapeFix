"""线性/矩阵乘类算子。"""

from __future__ import annotations

from typing import Any

from shapefix.analysis.registry import register
from shapefix.domain.value import AbsVal


@register("linear")
def linear(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    """``(*, in_features) -> (*, out_features)``，检查最后一维。"""
    raise NotImplementedError("W2")


@register("matmul", "bmm", "mm")
def matmul(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    """``(..., n, k) @ (..., k, m) -> (..., n, m)``，检查内维相等。"""
    raise NotImplementedError("W2")


@register("addmm", "baddbmm")
def addmm(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    raise NotImplementedError("W2")


@register("einsum")
def einsum(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    """TODO(W2): 先支持不带省略号的显式下标。"""
    raise NotImplementedError("W2")
