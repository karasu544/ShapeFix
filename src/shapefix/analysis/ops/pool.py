"""池化类算子。"""

from __future__ import annotations

from typing import Any

from shapefix.analysis.registry import register
from shapefix.domain.value import AbsVal


@register("max_pool1d", "max_pool2d", "avg_pool2d", "adaptive_avg_pool2d")
def pool(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    """按 kernel/stride/padding 计算空间维输出。"""
    raise NotImplementedError("W2")
