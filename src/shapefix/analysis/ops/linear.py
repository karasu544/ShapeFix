"""线性/矩阵乘类算子。"""

from __future__ import annotations

from typing import Any

from shapefix.analysis.errors import ErrKind
from shapefix.analysis.ops._common import broadcast, check_dim_eq, emit
from shapefix.analysis.registry import register
from shapefix.domain.value import TOP, AbsTensor, AbsVal, Dim


def _first(ins: list[AbsVal]) -> AbsTensor | None:
    return ins[0] if ins and isinstance(ins[0], AbsTensor) else None


@register("linear")
def linear(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    """``(*, in_features) -> (*, out_features)``，检查最后一维。"""
    x = _first(ins)
    mod = ctx.module
    if x is None or mod is None:
        return [TOP]

    in_features = getattr(mod, "in_features", None)
    out_features = getattr(mod, "out_features", None)
    if in_features is None or out_features is None:
        return [TOP]

    last = x.shape[-1]
    expected = ctx.const(in_features)
    check_dim_eq(
        ctx,
        last,
        expected,
        ErrKind.DIM,
        f"最后一维 {last} != in_features {in_features}",
        op="linear",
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
    check_dim_eq(ctx, k1, k2, ErrKind.DIM, f"内维 {k1} != {k2}", op="matmul")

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
    """``bias + a @ b``，输出为两者广播后的形状。"""
    if len(ins) < 3:
        return [TOP]
    bias, a, b = ins[0], ins[1], ins[2]
    if not (isinstance(bias, AbsTensor) and isinstance(a, AbsTensor) and isinstance(b, AbsTensor)):
        return [TOP]
    res = matmul([a, b], (), {}, ctx)
    if not res or not isinstance(res[0], AbsTensor):
        return [TOP]
    shape = broadcast(bias.shape, res[0].shape, ctx)
    return [AbsTensor(shape=shape, dtype=a.dtype, device=a.device)]


@register("einsum")
def einsum(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    """支持显式 / 隐式下标，暂不支持省略号。"""
    eq = args[0] if args and isinstance(args[0], str) else kwargs.get("equation")
    if not isinstance(eq, str):
        return [TOP]
    eq = eq.replace(" ", "")
    if "..." in eq:
        return [TOP]

    tensors = [t for t in ins if isinstance(t, AbsTensor)]
    lhs, _, rhs = eq.partition("->")
    terms = lhs.split(",")
    if len(terms) != len(tensors):
        return [TOP]

    dims: dict[str, Dim] = {}
    for term, t in zip(terms, tensors, strict=True):
        if len(term) != t.rank:
            emit(ctx, ErrKind.RANK, f"einsum 下标 {term} 与秩 {t.rank} 不一致", op="einsum")
            return [TOP]
        for ch, d in zip(term, t.shape, strict=True):
            if ch in dims:
                check_dim_eq(
                    ctx, dims[ch], d, ErrKind.DIM, f"einsum 下标 {ch} 维度不一致", op="einsum"
                )
            else:
                dims[ch] = d

    if not rhs:
        counts: dict[str, int] = {}
        for term in terms:
            for ch in set(term):
                counts[ch] = counts.get(ch, 0) + 1
        rhs = "".join(ch for ch in sorted(counts) if counts[ch] == 1)

    out: list[Dim] = []
    for ch in rhs:
        if ch not in dims:
            return [TOP]
        out.append(dims[ch])
    return [AbsTensor(tuple(out), tensors[0].dtype, tensors[0].device)]
