"""归一化与激活类算子（形状不变，检查归一化维）。"""

from __future__ import annotations

from typing import Any

from shapefix.analysis.errors import ErrKind
from shapefix.analysis.ops._common import check_dim_eq, dim_to_int, emit, normalize_dim, to_int
from shapefix.analysis.registry import register
from shapefix.domain.value import TOP, AbsInt, AbsTensor, AbsTuple, AbsVal


def _first(ins: list[AbsVal]) -> AbsTensor | None:
    return ins[0] if ins and isinstance(ins[0], AbsTensor) else None


@register("batch_norm")
def batch_norm(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    if x is None:
        return [TOP]
    expected = None
    if ctx.module is not None:
        nf = getattr(ctx.module, "num_features", None)
        if nf is not None:
            expected = ctx.const(int(nf))
    elif len(args) > 1 and isinstance(args[1], AbsTensor) and args[1].rank >= 1:
        expected = args[1].shape[0]
    if expected is not None and x.rank >= 2:
        check_dim_eq(
            ctx,
            x.shape[1],
            expected,
            ErrKind.DIM,
            f"batch_norm 通道 {x.shape[1]} != {expected}",
            op="batch_norm",
        )
    return [AbsTensor(x.shape, x.dtype, x.device)]


def _normalized_shape(ns: Any) -> list[int] | None:
    if isinstance(ns, int):
        return [ns]
    if isinstance(ns, AbsInt):
        v = to_int(ns)
        return [v] if v is not None else None
    if isinstance(ns, (tuple, list)):
        vals: list[int] = []
        for v in ns:
            iv = to_int(v)
            if iv is None:
                return None
            vals.append(iv)
        return vals
    if isinstance(ns, AbsTuple):
        vals = []
        for item in ns.items:
            iv = to_int(item)
            if iv is None:
                return None
            vals.append(iv)
        return vals
    return None


@register("layer_norm")
def layer_norm(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    if x is None:
        return [TOP]
    ns = None
    if ctx.module is not None:
        ns = getattr(ctx.module, "normalized_shape", None)
    elif len(args) > 1:
        ns = args[1]
    vals = _normalized_shape(ns)
    if vals is not None:
        k = len(vals)
        if x.rank < k:
            emit(
                ctx,
                ErrKind.RANK,
                f"layer_norm 输入秩 {x.rank} < normalized_shape 维数 {k}",
                op="layer_norm",
            )
        else:
            for i, v in enumerate(vals):
                d = x.shape[x.rank - k + i]
                check_dim_eq(
                    ctx,
                    d,
                    ctx.const(v),
                    ErrKind.DIM,
                    f"layer_norm 第 {i} 维 {d} != {v}",
                    op="layer_norm",
                )
    return [AbsTensor(x.shape, x.dtype, x.device)]


@register("group_norm")
def group_norm(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    if x is None:
        return [TOP]
    ng = None
    nc: int | None = None
    if ctx.module is not None:
        ng = to_int(getattr(ctx.module, "num_groups", None))
        nc = to_int(getattr(ctx.module, "num_channels", None))
    else:
        if len(args) > 1:
            ng = to_int(args[1])
    if x.rank >= 2:
        if nc is None:
            nc = dim_to_int(x.shape[1])
        else:
            check_dim_eq(
                ctx,
                x.shape[1],
                ctx.const(nc),
                ErrKind.DIM,
                f"group_norm 通道 {x.shape[1]} != {nc}",
                op="group_norm",
            )
    if ng is not None and ng > 0 and nc is not None and nc % ng != 0:
        emit(ctx, ErrKind.DIM, f"group_norm: 通道数 {nc} 不能被组数 {ng} 整除", op="group_norm")
    return [AbsTensor(x.shape, x.dtype, x.device)]


@register("instance_norm")
def instance_norm(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    if x is None:
        return [TOP]
    if ctx.module is not None and x.rank >= 2:
        nf = getattr(ctx.module, "num_features", None)
        if nf is not None:
            check_dim_eq(
                ctx,
                x.shape[1],
                ctx.const(int(nf)),
                ErrKind.DIM,
                f"instance_norm 通道 {x.shape[1]} != {nf}",
                op="instance_norm",
            )
    return [AbsTensor(x.shape, x.dtype, x.device)]


@register("softmax", "log_softmax")
def softmax(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    if x is None:
        return [TOP]
    dim_raw = kwargs.get("dim")
    if dim_raw is None and len(args) > 1:
        dim_raw = args[1]
    if ctx.module is not None:
        mdim = getattr(ctx.module, "dim", None)
        if mdim is not None:
            dim_raw = mdim
    if dim_raw is None:
        emit(ctx, ErrKind.INDEX, "softmax 需要 dim", op="softmax")
        return [AbsTensor(x.shape, x.dtype, x.device)]
    d = to_int(dim_raw)
    if d is not None and normalize_dim(d, x.rank) is None:
        emit(ctx, ErrKind.INDEX, f"softmax 的 dim={d} 超出秩 {x.rank}", op="softmax")
    return [AbsTensor(x.shape, x.dtype, x.device)]
