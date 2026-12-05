"""其它算子：embedding、类型转换、size/numel、RNN。"""

from __future__ import annotations

from typing import Any

from shapefix.analysis.registry import register
from shapefix.domain.value import AbsVal


@register("embedding", "embedding_bag")
def embedding(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    """``(N,) -> (N, D)``，检查索引上界。"""
    raise NotImplementedError("W2")


@register("to", "type_as", "float", "half", "int", "long")
def to_dtype(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    """传播 dtype/device（E6/E7）。"""
    raise NotImplementedError("W2")


@register("size", "shape", "numel", "dim")
def size_like(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    """返回 ``AbsInt``，是 view 等算子的关键参数来源。"""
    raise NotImplementedError("W2")


@register("lstm", "gru", "rnn")
def rnn(ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any) -> list[AbsVal]:
    """返回 ``(output, (h_n, c_n))`` 元组。"""
    raise NotImplementedError("W2")
