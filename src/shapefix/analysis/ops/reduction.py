"""归约类算子。"""

from __future__ import annotations

from typing import Any

from shapefix.analysis.errors import ErrKind
from shapefix.analysis.ops._common import broadcast, emit, normalize_dim, to_int
from shapefix.analysis.registry import register
from shapefix.domain.value import TOP, AbsTensor, AbsTuple, AbsVal, Dim


def _first(ins: list[AbsVal]) -> AbsTensor | None:
    return ins[0] if ins and isinstance(ins[0], AbsTensor) else None


def _reduce_shape(x: AbsTensor, dim_raw: Any, keepdim: bool, ctx: Any) -> tuple[Dim, ...] | None:
    if dim_raw is None:
        dims = list(range(x.rank))
    elif isinstance(dim_raw, (tuple, list)):
        dims = []
        for v in dim_raw:
            iv = to_int(v)
            if iv is None:
                return None
            dims.append(iv)
    else:
        iv = to_int(dim_raw)
        if iv is None:
            return None
        dims = [iv]

    norm: list[int] = []
    for d in dims:
        nd = normalize_dim(d, x.rank)
        if nd is None:
            emit(ctx, ErrKind.INDEX, f"归约 dim={d} 非法", op="reduce")
            return None
        norm.append(nd)

    out = list(x.shape)
    for d in sorted(set(norm), reverse=True):
        if keepdim:
            out[d] = ctx.const(1)
        else:
            del out[d]
    return tuple(out)


@register("sum", "mean", "prod", "amax", "amin", "var", "std")
def reduce(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    if x is None:
        return [TOP]
    dim_raw = kwargs.get("dim")
    if dim_raw is None and len(args) > 1:
        dim_raw = args[1]
    keepdim = kwargs.get("keepdim")
    if keepdim is None:
        keepdim = args[2] if len(args) > 2 and isinstance(args[2], bool) else False
    out = _reduce_shape(x, dim_raw, bool(keepdim), ctx)
    if out is None:
        return [TOP]
    return [AbsTensor(out, x.dtype, x.device)]


@register("max", "min")
def max_min(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    if x is None:
        return [TOP]

    dim_present = "dim" in kwargs
    dim_raw = kwargs.get("dim")
    if not dim_present and len(args) > 1 and not isinstance(args[1], AbsTensor):
        dim_raw = args[1]
        dim_present = True

    if len(ins) >= 2 and not dim_present:
        other = ins[1]
        if isinstance(other, AbsTensor):
            shape = broadcast(x.shape, other.shape, ctx)
            return [AbsTensor(shape, x.dtype, x.device)]
        return [TOP]

    keepdim = kwargs.get("keepdim")
    if keepdim is None:
        keepdim = args[2] if len(args) > 2 and isinstance(args[2], bool) else False

    if dim_raw is None:
        out = _reduce_shape(x, None, bool(keepdim), ctx)
        if out is None:
            return [TOP]
        return [AbsTensor(out, x.dtype, x.device)]

    out = _reduce_shape(x, dim_raw, bool(keepdim), ctx)
    if out is None:
        return [TOP]
    vals = AbsTensor(out, x.dtype, x.device)
    idx = AbsTensor(out, "torch.int64", x.device)
    return [AbsTuple((vals, idx))]


@register("argmax", "argmin")
def arg_reduce(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    if x is None:
        return [TOP]
    dim_raw = kwargs.get("dim")
    if dim_raw is None and len(args) > 1:
        dim_raw = args[1]
    keepdim = kwargs.get("keepdim")
    if keepdim is None:
        keepdim = args[2] if len(args) > 2 and isinstance(args[2], bool) else False

    if dim_raw is None:
        return [AbsTensor((), "torch.int64", x.device)]
    out = _reduce_shape(x, dim_raw, bool(keepdim), ctx)
    if out is None:
        return [TOP]
    return [AbsTensor(out, "torch.int64", x.device)]
