"""归一化与激活类算子（形状不变，检查归一化维）。"""

from __future__ import annotations

from typing import Any

from shapefix.analysis.registry import register
from shapefix.domain.value import AbsVal


@register("batch_norm", "layer_norm", "group_norm", "instance_norm")
def norm(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    raise NotImplementedError("W2")


@register("softmax", "log_softmax")
def softmax(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    """检查 dim 在秩范围内。"""
    raise NotImplementedError("W2")
