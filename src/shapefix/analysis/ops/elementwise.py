"""逐元素算子：形状不变，只做 dtype/device 合并。"""

from __future__ import annotations

from typing import Any

from shapefix.analysis.registry import register
from shapefix.domain.value import AbsVal


@register(
    "add",
    "sub",
    "mul",
    "div",
    "relu",
    "sigmoid",
    "tanh",
    "gelu",
    "silu",
    "dropout",
    "clone",
    "detach",
    "neg",
    "exp",
    "log",
)
def elementwise(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    raise NotImplementedError("W2: 广播规则 + 形状不变")
