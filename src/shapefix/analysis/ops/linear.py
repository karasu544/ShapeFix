"""线性/矩阵乘类算子。"""

from __future__ import annotations

from typing import Any

from shapefix.analysis.errors import ErrKind
from shapefix.analysis.ops._common import broadcast, dim_status, emit
from shapefix.analysis.registry import register
from shapefix.domain.value import TOP, AbsTensor, AbsVal


@register("linear")
def linear(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    """``(*, in_features) -> (*, out_features)``，检查最后一维。"""
    x = ins[0]
    mod = ctx.module
    if not isinstance(x, AbsTensor) or mod is None:
        return [TOP]

    in_features = getattr(mod, "in_features", None)
    out_features = getattr(mod, "out_features", None)
    if in_features is None or out_features is None:
        return [TOP]

    last = x.shape[-1]
    expected = ctx.const(in_features)
    status = dim_status(last, expected)

    if status == "bad":
        emit(ctx, ErrKind.DIM, f"最后一维 {last} != in_features {in_features}", op="linear")
    elif status == "maybe":
        emit(
            ctx,
            ErrKind.DIM,
            f"最后一维 {last} 可能不等于 in_features {in_features}",
            op="linear",
            constraint=("eq", last, expected),
        )

    return [
        AbsTensor(
            shape=x.shape[:-1] + (ctx.const(out_features),),
            dtype=x.dtype,
            device=x.device,
        )
    ]


@register("matmul", "bmm", "mm")
def matmul(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    """``(..., n, k) @ (..., k, m) -> (..., n, m)``，检查内维相等。"""
    if len(ins) < 2:
        return [TOP]
    a, b = ins[0], ins[1]
    if not isinstance(a, AbsTensor) or not isinstance(b, AbsTensor):
        return [TOP]
    if a.rank == 0 or b.rank == 0:
        emit(ctx, ErrKind.RANK, "matmul 不接受 0 维张量", op="matmul")
        return [TOP]

    # 1-D 补 1，按 2-D 规则算完再裁掉
    a2 = a.shape if a.rank >= 2 else (ctx.const(1),) + a.shape
    b2 = b.shape if b.rank >= 2 else b.shape + (ctx.const(1),)

    k1, k2 = a2[-1], b2[-2]
    status = dim_status(k1, k2)
    if status == "bad":
        emit(ctx, ErrKind.DIM, f"内维 {k1} != {k2}", op="matmul")
    elif status == "maybe":
        emit(
            ctx,
            ErrKind.DIM,
            f"内维 {k1} 可能不等于 {k2}",
            op="matmul",
            constraint=("eq", k1, k2),
        )

    batch = broadcast(a2[:-2], b2[:-2], ctx)
    out = batch + (a2[-2], b2[-1])

    # 按原始秩裁剪
    if a.rank == 1:
        out = out[:-2] + (out[-1],)
    if b.rank == 1:
        out = out[:-1]

    return [AbsTensor(shape=out, dtype=a.dtype, device=a.device)]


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
