"""其它算子：embedding、类型转换、size/numel、RNN。"""

from __future__ import annotations

from typing import Any

from shapefix.analysis.ops._common import prod
from shapefix.analysis.registry import register
from shapefix.domain.value import TOP, AbsInt, AbsTensor, AbsTuple, AbsVal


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


@register("size")
def size(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    """``x.size(dim) -> int``；``x.size() -> tuple``。"""
    x = ins[0]
    if not isinstance(x, AbsTensor) or x.rank == 0:
        return [TOP]
    if len(args) > 1 and isinstance(args[1], int):
        return [AbsInt(x.shape[args[1] % x.rank])]
    return [AbsTuple(tuple(AbsInt(d) for d in x.shape))]


@register("numel")
def numel(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = ins[0]
    if not isinstance(x, AbsTensor):
        return [TOP]
    return [AbsInt(prod(x.shape, ctx))]


@register("dim")
def dim(ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any) -> list[AbsVal]:
    x = ins[0]
    if not isinstance(x, AbsTensor):
        return [TOP]
    return [AbsInt(ctx.const(x.rank))]


@register("lstm", "gru", "rnn")
def rnn(ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any) -> list[AbsVal]:
    """返回 ``(output, (h_n, c_n))`` 元组。"""
    raise NotImplementedError("W2")
