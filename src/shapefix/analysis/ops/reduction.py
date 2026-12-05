"""归约类算子。"""

from __future__ import annotations

from typing import Any

from shapefix.analysis.registry import register
from shapefix.domain.value import AbsVal


@register("sum", "mean", "prod", "max", "min", "amax", "amin")
def reduce(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    """处理 ``dim`` / ``keepdim``，注意 ``dim=None`` 表示全归约。"""
    raise NotImplementedError("W2")


@register("argmax", "argmin")
def arg_reduce(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    raise NotImplementedError("W2")
