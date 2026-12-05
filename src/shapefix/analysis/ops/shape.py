"""形状变换类算子：最容易出 E3/E5 的地方。"""

from __future__ import annotations

from typing import Any

from shapefix.analysis.registry import register
from shapefix.domain.value import AbsVal


@register("view", "reshape")
def view(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    """检查元素数守恒；支持一个 ``-1`` 的反解（整除时）。"""
    raise NotImplementedError("W2")


@register("flatten")
def flatten(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    raise NotImplementedError("W2")


@register("squeeze", "unsqueeze")
def squeeze(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    raise NotImplementedError("W2")


@register("permute", "transpose", "swapaxes", "moveaxis")
def permute(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    """检查维度索引合法（E5）。"""
    raise NotImplementedError("W2")


@register("expand", "repeat", "repeat_interleave", "contiguous", "pad")
def expand_like(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    raise NotImplementedError("W2")


@register("cat", "stack", "concat")
def cat(ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any) -> list[AbsVal]:
    """非拼接维必须一致（E1/E2）。"""
    raise NotImplementedError("W2")


@register("split", "chunk", "narrow", "slice", "select", "getitem")
def split_like(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    raise NotImplementedError("W2")
