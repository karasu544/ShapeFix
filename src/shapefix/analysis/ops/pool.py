"""池化类算子。"""

from __future__ import annotations

from typing import Any

from shapefix.analysis.errors import ErrKind
from shapefix.analysis.ops._common import (
    emit,
    int_tuple,
    spatial_out,
    to_dim,
    to_int,
)
from shapefix.analysis.registry import register
from shapefix.domain.value import TOP, AbsInt, AbsTensor, AbsTuple, AbsVal


def _first(ins: list[AbsVal]) -> AbsTensor | None:
    return ins[0] if ins and isinstance(ins[0], AbsTensor) else None


def _pool_params(
    ctx: Any, args: tuple[Any, ...], kwargs: dict[str, Any], ndim: int
) -> tuple[
    tuple[int, ...] | None,
    tuple[int, ...] | None,
    tuple[int, ...] | None,
    tuple[int, ...] | None,
    bool,
    bool,
]:
    mod = ctx.module
    if mod is not None:
        k = getattr(mod, "kernel_size", None)
        s = getattr(mod, "stride", None)
        p = getattr(mod, "padding", 0)
        d = getattr(mod, "dilation", 1)
        ceil = bool(getattr(mod, "ceil_mode", False))
        ri = bool(getattr(mod, "return_indices", False))
    else:
        k = kwargs.get("kernel_size", args[1] if len(args) > 1 else None)
        s = kwargs.get("stride", args[2] if len(args) > 2 else None)
        p = kwargs.get("padding", args[3] if len(args) > 3 else 0)
        d = kwargs.get("dilation", args[4] if len(args) > 4 else 1)
        ceil = bool(kwargs.get("ceil_mode", args[5] if len(args) > 5 else False))
        ri = bool(kwargs.get("return_indices", False))

    kt = int_tuple(k, ndim)
    st = int_tuple(s, ndim) if s is not None else kt
    pt = int_tuple(p, ndim, 0)
    dt = int_tuple(d, ndim, 1)
    return kt, st, pt, dt, ceil, ri


@register("max_pool1d", "max_pool2d", "max_pool3d")
def max_pool(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    if x is None:
        return [TOP]
    ndim = x.rank - 2
    if ndim not in (1, 2, 3):
        emit(ctx, ErrKind.RANK, f"max_pool 输入的秩 {x.rank} 不支持", op="max_pool")
        return [TOP]
    kt, st, pt, dt, ceil, ri = _pool_params(ctx, args, kwargs, ndim)
    if kt is None or st is None or pt is None or dt is None:
        out_sp: tuple[Any, ...] = (TOP,) * ndim
    else:
        out_sp = tuple(
            spatial_out(x.shape[2 + i], kt[i], st[i], pt[i], dt[i], ctx, ceil_mode=ceil)
            for i in range(ndim)
        )
    out = AbsTensor((x.shape[0], x.shape[1], *out_sp), x.dtype, x.device)
    if ri:
        idx = AbsTensor((x.shape[0], x.shape[1], *out_sp), "torch.int64", x.device)
        return [AbsTuple((out, idx))]
    return [out]


@register("avg_pool1d", "avg_pool2d", "avg_pool3d")
def avg_pool(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    if x is None:
        return [TOP]
    ndim = x.rank - 2
    if ndim not in (1, 2, 3):
        emit(ctx, ErrKind.RANK, f"avg_pool 输入的秩 {x.rank} 不支持", op="avg_pool")
        return [TOP]
    kt, st, pt, dt, ceil, _ = _pool_params(ctx, args, kwargs, ndim)
    if kt is None or st is None or pt is None or dt is None:
        out_sp: tuple[Any, ...] = (TOP,) * ndim
    else:
        out_sp = tuple(
            spatial_out(x.shape[2 + i], kt[i], st[i], pt[i], dt[i], ctx, ceil_mode=ceil)
            for i in range(ndim)
        )
    return [AbsTensor((x.shape[0], x.shape[1], *out_sp), x.dtype, x.device)]


@register(
    "adaptive_avg_pool1d",
    "adaptive_avg_pool2d",
    "adaptive_avg_pool3d",
    "adaptive_max_pool1d",
    "adaptive_max_pool2d",
    "adaptive_max_pool3d",
)
def adaptive_pool(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    if x is None:
        return [TOP]
    ndim = x.rank - 2
    if ndim not in (1, 2, 3):
        emit(ctx, ErrKind.RANK, f"adaptive_pool 输入的秩 {x.rank} 不支持", op="adaptive_pool")
        return [TOP]

    out_size = None
    if ctx.module is not None:
        out_size = getattr(ctx.module, "output_size", None)
    elif len(args) > 1:
        out_size = args[1]
    else:
        out_size = kwargs.get("output_size")

    ri = (
        bool(getattr(ctx.module, "return_indices", False))
        if ctx.module is not None
        else bool(kwargs.get("return_indices", False))
    )

    out_sp: list[Any] = []
    if out_size is None:
        out_sp = list(x.shape[2:])
    elif isinstance(out_size, (int, AbsInt)):
        v = to_int(out_size)
        out_sp = [ctx.const(v) if v is not None else TOP] * ndim
    elif isinstance(out_size, (tuple, list)):
        for i, v in enumerate(out_size):
            if v is None:
                out_sp.append(x.shape[2 + i] if 2 + i < x.rank else TOP)
            else:
                out_sp.append(to_dim(v, ctx))
        if len(out_sp) != ndim:
            return [TOP]
    else:
        out_sp = [TOP] * ndim

    out = AbsTensor((x.shape[0], x.shape[1], *out_sp), x.dtype, x.device)
    if ri:
        idx = AbsTensor((x.shape[0], x.shape[1], *out_sp), "torch.int64", x.device)
        return [AbsTuple((out, idx))]
    return [out]
