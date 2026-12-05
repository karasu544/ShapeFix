"""卷积类算子。"""

from __future__ import annotations

from typing import Any

from shapefix.analysis.registry import register
from shapefix.domain.value import AbsVal


@register("conv1d", "conv2d", "conv3d")
def conv(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    """检查输入通道数与权重通道数一致，计算空间维输出大小。"""
    raise NotImplementedError("W2")


@register("conv_transpose1d", "conv_transpose2d")
def conv_transpose(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    raise NotImplementedError("W2")
