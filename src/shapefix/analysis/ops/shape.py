"""形状变换类算子：最容易出 E3/E5 的地方。"""

from __future__ import annotations

from typing import Any

from shapefix.analysis.errors import ErrKind
from shapefix.analysis.ops._common import dim_status, emit, prod, to_dim
from shapefix.analysis.registry import register
from shapefix.domain.poly import Poly
from shapefix.domain.value import TOP, AbsTensor, AbsVal, dim_add


@register("view", "reshape")
def view(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    """检查元素数守恒；支持一个 ``-1`` 的反解（整除时）。"""
    if not ins or not isinstance(ins[0], AbsTensor):
        return [TOP]
    x = ins[0]

    # view(x, a, b, -1) 和 reshape(x, (a, b, -1)) 两种形态
    raw = args[1:]
    if len(raw) == 1 and isinstance(raw[0], (tuple, list)):
        raw = tuple(raw[0])
    target = [to_dim(v, ctx) for v in raw]

    # 只允许一个 -1
    neg = [
        i
        for i, d in enumerate(target)
        if isinstance(d, Poly) and d.is_const() and d.const_value() == -1
    ]
    if len(neg) > 1:
        emit(ctx, ErrKind.NUMEL, "reshape 最多只能有一个 -1", op="view")
        return [TOP]

    if neg:
        i = neg[0]
        total = prod(x.shape, ctx)
        known = prod(tuple(d for j, d in enumerate(target) if j != i), ctx)
        if isinstance(total, Poly) and isinstance(known, Poly):
            solved = total.div_exact(known)
            target[i] = solved if solved is not None else TOP
        else:
            target[i] = TOP

    lhs = prod(x.shape, ctx)
    rhs = prod(tuple(target), ctx)
    if isinstance(lhs, Poly) and isinstance(rhs, Poly) and lhs != rhs:
        emit(ctx, ErrKind.NUMEL, f"元素数 {lhs} != {rhs}", op="view")

    return [AbsTensor(shape=tuple(target), dtype=x.dtype, device=x.device)]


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


@register("cat", "concat")
def cat(ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any) -> list[AbsVal]:
    """非拼接维必须一致（E1/E2）。"""
    tensors = [t for t in ins if isinstance(t, AbsTensor)]
    if not tensors:
        return [TOP]

    dim = kwargs.get("dim", 0)
    if dim == 0 and len(args) > 1 and isinstance(args[1], int):
        dim = args[1]

    rank = tensors[0].rank
    if not -rank <= dim < rank:
        emit(ctx, ErrKind.INDEX, f"cat 的 dim={dim} 超出秩 {rank}", op="cat")
        return [TOP]
    dim %= rank

    base = tensors[0]
    for t in tensors[1:]:
        if t.rank != rank:
            emit(ctx, ErrKind.RANK, f"cat 输入秩不一致: {rank} vs {t.rank}", op="cat")
            continue
        for i, (a, b) in enumerate(zip(base.shape, t.shape, strict=True)):
            if i == dim:
                continue
            status = dim_status(a, b)
            if status == "bad":
                emit(ctx, ErrKind.DIM, f"cat 第 {i} 维 {a} != {b}", op="cat")
            elif status == "maybe":
                emit(
                    ctx,
                    ErrKind.DIM,
                    f"cat 第 {i} 维 {a} 可能不等于 {b}",
                    op="cat",
                    constraint=("eq", a, b),
                )

    out = list(base.shape)
    total = ctx.const(0)
    for t in tensors:
        total = dim_add(total, t.shape[dim])
    out[dim] = total

    return [AbsTensor(shape=tuple(out), dtype=base.dtype, device=base.device)]


@register("split", "chunk", "narrow", "slice", "select", "getitem")
def split_like(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    raise NotImplementedError("W2")
