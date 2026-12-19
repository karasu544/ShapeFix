"""形状变换类算子：view / flatten / squeeze / permute / cat / stack / split / getitem。"""

from __future__ import annotations

import math
from typing import Any

from shapefix.analysis.errors import ErrKind
from shapefix.analysis.ops._common import (
    check_dim_eq,
    dim_to_int,
    emit,
    is_one,
    is_top,
    normalize_dim,
    prod,
    to_dim,
    to_int,
)
from shapefix.analysis.registry import register
from shapefix.domain.poly import Poly
from shapefix.domain.value import TOP, AbsTensor, AbsTuple, AbsVal, Dim, dim_add, dim_mul


def _first(ins: list[AbsVal]) -> AbsTensor | None:
    return ins[0] if ins and isinstance(ins[0], AbsTensor) else None


@register("view", "reshape")
def view(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    """检查元素数守恒；支持一个 ``-1`` 的反解（整除时）。"""
    x = _first(ins)
    if x is None:
        return [TOP]

    raw = args[1:]
    if len(raw) == 1 and isinstance(raw[0], (tuple, list)):
        raw = tuple(raw[0])
    target = [to_dim(v, ctx) for v in raw]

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
        emit(
            ctx,
            ErrKind.NUMEL,
            f"元素数 {lhs} != {rhs}",
            op="view",
            constraint=("eq", lhs, rhs),
        )

    return [AbsTensor(shape=tuple(target), dtype=x.dtype, device=x.device)]


@register("flatten")
def flatten(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    if x is None or x.rank == 0:
        return [TOP]

    if ctx.module is not None:
        start = getattr(ctx.module, "start_dim", 0)
        end = getattr(ctx.module, "end_dim", -1)
    else:
        start = kwargs.get("start_dim", args[1] if len(args) > 1 else 0)
        end = kwargs.get("end_dim", args[2] if len(args) > 2 else -1)

    s = to_int(start)
    e = to_int(end)
    if s is None or e is None:
        return [TOP]
    s %= x.rank
    e %= x.rank
    if s > e:
        emit(ctx, ErrKind.INDEX, f"flatten 的 start_dim={s} > end_dim={e}", op="flatten")
        return [TOP]

    merged = prod(x.shape[s : e + 1], ctx)
    out = x.shape[:s] + (merged,) + x.shape[e + 1 :]
    return [AbsTensor(shape=out, dtype=x.dtype, device=x.device)]


@register("unsqueeze")
def unsqueeze(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    if x is None:
        return [TOP]
    dim = kwargs.get("dim", args[1] if len(args) > 1 else None)
    d = to_int(dim)
    if d is None:
        return [TOP]
    if not -(x.rank + 1) <= d <= x.rank:
        emit(ctx, ErrKind.INDEX, f"unsqueeze 的 dim={d} 超出范围", op="unsqueeze")
        return [TOP]
    d %= x.rank + 1
    out = x.shape[:d] + (ctx.const(1),) + x.shape[d:]
    return [AbsTensor(shape=out, dtype=x.dtype, device=x.device)]


@register("squeeze")
def squeeze(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    if x is None:
        return [TOP]
    dim = kwargs.get("dim", args[1] if len(args) > 1 else None)

    def _is_one_dim(d: Dim) -> bool:
        return isinstance(d, Poly) and d.is_const() and d.const_value() == 1

    if dim is None:
        # 符号维可能是 1 也可能不是，rank 无法确定
        if any(not isinstance(d, Poly) or not d.is_const() for d in x.shape):
            return [TOP]
        out = tuple(d for d in x.shape if not _is_one_dim(d))
        return [AbsTensor(shape=out, dtype=x.dtype, device=x.device)]

    d = to_int(dim)
    if d is None:
        return [TOP]
    if not -x.rank <= d < x.rank:
        emit(ctx, ErrKind.INDEX, f"squeeze 的 dim={d} 超出范围", op="squeeze")
        return [TOP]
    d %= x.rank
    cur = x.shape[d]
    if not (isinstance(cur, Poly) and cur.is_const()):
        return [TOP]
    out = x.shape[:d] + x.shape[d + 1 :] if _is_one_dim(cur) else x.shape
    return [AbsTensor(shape=out, dtype=x.dtype, device=x.device)]


@register("permute")
def permute(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    if x is None:
        return [TOP]
    raw = args[1:]
    if len(raw) == 1 and isinstance(raw[0], (tuple, list)):
        raw = tuple(raw[0])
    dims = [to_int(v) for v in raw]
    if any(d is None for d in dims):
        return [TOP]
    norm: list[int] = []
    for d in dims:
        if d is None:
            return [TOP]
        nd = normalize_dim(d, x.rank)
        if nd is None:
            emit(ctx, ErrKind.INDEX, f"permute 的 dim={d} 非法", op="permute")
            return [TOP]
        norm.append(nd)
    if sorted(norm) != list(range(x.rank)):
        emit(ctx, ErrKind.INDEX, f"permute 不是合法排列: {norm}", op="permute")
        return [TOP]
    out = tuple(x.shape[i] for i in norm)
    return [AbsTensor(shape=out, dtype=x.dtype, device=x.device)]


@register("transpose", "swapaxes")
def transpose(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    if x is None:
        return [TOP]
    raw0 = kwargs.get("dim0", args[1] if len(args) > 1 else None)
    raw1 = kwargs.get("dim1", args[2] if len(args) > 2 else None)
    d0 = to_int(raw0)
    d1 = to_int(raw1)
    if d0 is None or d1 is None:
        return [TOP]
    n0 = normalize_dim(d0, x.rank)
    n1 = normalize_dim(d1, x.rank)
    if n0 is None or n1 is None:
        emit(ctx, ErrKind.INDEX, f"transpose 的 dim ({d0},{d1}) 非法", op="transpose")
        return [TOP]
    shape = list(x.shape)
    shape[n0], shape[n1] = shape[n1], shape[n0]
    return [AbsTensor(shape=tuple(shape), dtype=x.dtype, device=x.device)]


@register("moveaxis")
def moveaxis(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    if x is None:
        return [TOP]
    src = kwargs.get("source", args[1] if len(args) > 1 else None)
    dst = kwargs.get("destination", args[2] if len(args) > 2 else None)
    srcs = list(src) if isinstance(src, (tuple, list)) else [src]
    dsts = list(dst) if isinstance(dst, (tuple, list)) else [dst]
    if len(srcs) != len(dsts):
        return [TOP]
    order = list(range(x.rank))
    for s, t in zip(srcs, dsts, strict=True):
        si = to_int(s)
        ti = to_int(t)
        if si is None or ti is None:
            return [TOP]
        ns = normalize_dim(si, x.rank)
        nt = normalize_dim(ti, x.rank)
        if ns is None or nt is None:
            emit(ctx, ErrKind.INDEX, f"moveaxis 的 dim ({si},{ti}) 非法", op="moveaxis")
            return [TOP]
        v = order.pop(ns)
        order.insert(nt, v)
    out = tuple(x.shape[i] for i in order)
    return [AbsTensor(shape=out, dtype=x.dtype, device=x.device)]


def _expand(x: AbsTensor, targets: list[Dim | None], ctx: Any) -> tuple[Dim, ...] | None:
    if len(targets) < x.rank:
        emit(ctx, ErrKind.RANK, f"expand 的目标秩 {len(targets)} < {x.rank}", op="expand")
        return None
    pad = len(targets) - x.rank
    src = (ctx.const(1),) * pad + x.shape
    out: list[Dim] = []
    for a, t in zip(src, targets, strict=True):
        if t is None:
            out.append(a)
        elif is_one(a) or a == t:
            out.append(t)
        elif is_top(a) or is_top(t):
            out.append(TOP)
        elif isinstance(a, Poly) and isinstance(t, Poly) and a.is_const() and t.is_const():
            emit(ctx, ErrKind.BROADCAST, f"expand 维度 {a} -> {t} 非法", op="expand")
            out.append(t)
        else:
            emit(
                ctx,
                ErrKind.BROADCAST,
                f"expand 维度 {a} -> {t} 可能非法",
                op="expand",
                constraint=("broadcast", a, t),
            )
            out.append(t)
    return tuple(out)


@register("expand")
def expand(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    if x is None:
        return [TOP]
    raw = args[1:] if len(args) > 1 else ()
    if len(raw) == 1 and isinstance(raw[0], (tuple, list)):
        raw = tuple(raw[0])
    targets: list[Dim | None] = []
    for v in raw:
        iv = to_int(v)
        if iv == -1:
            targets.append(None)
        else:
            targets.append(to_dim(v, ctx))
    out = _expand(x, targets, ctx)
    if out is None:
        return [TOP]
    return [AbsTensor(shape=out, dtype=x.dtype, device=x.device)]


@register("expand_as")
def expand_as(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    if x is None or len(ins) < 2 or not isinstance(ins[1], AbsTensor):
        return [TOP]
    out = _expand(x, list(ins[1].shape), ctx)
    if out is None:
        return [TOP]
    return [AbsTensor(shape=out, dtype=x.dtype, device=x.device)]


@register("repeat")
def repeat(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    if x is None:
        return [TOP]
    raw = args[1:] if len(args) > 1 else ()
    if len(raw) == 1 and isinstance(raw[0], (tuple, list)):
        raw = tuple(raw[0])
    reps = [to_int(v) for v in raw]
    if any(r is None for r in reps):
        return [TOP]
    rints = [r for r in reps if r is not None]
    if len(rints) < x.rank:
        emit(ctx, ErrKind.RANK, f"repeat 维数 {len(rints)} < {x.rank}", op="repeat")
        return [TOP]
    pad = len(rints) - x.rank
    src = (ctx.const(1),) * pad + x.shape
    out = tuple(dim_mul(a, ctx.const(r)) for a, r in zip(src, rints, strict=True))
    return [AbsTensor(shape=out, dtype=x.dtype, device=x.device)]


@register("repeat_interleave")
def repeat_interleave(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    if x is None:
        return [TOP]
    repeats = args[1] if len(args) > 1 else kwargs.get("repeats")
    dim = kwargs.get("dim", args[2] if len(args) > 2 else None)
    r = to_int(repeats)
    if r is None or r < 0:
        return [TOP]
    if dim is None:
        out = (dim_mul(prod(x.shape, ctx), ctx.const(r)),)
        return [AbsTensor(shape=out, dtype=x.dtype, device=x.device)]
    d = to_int(dim)
    if d is None:
        return [TOP]
    nd = normalize_dim(d, x.rank)
    if nd is None:
        emit(ctx, ErrKind.INDEX, f"repeat_interleave 的 dim={d} 非法", op="repeat_interleave")
        return [TOP]
    shape = list(x.shape)
    shape[nd] = dim_mul(shape[nd], ctx.const(r))
    return [AbsTensor(shape=tuple(shape), dtype=x.dtype, device=x.device)]


@register("contiguous")
def contiguous(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    return [x] if x is not None else [TOP]


@register("pad", "constant_pad_nd")
def pad(ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any) -> list[AbsVal]:
    x = _first(ins)
    if x is None:
        return [TOP]
    p = args[1] if len(args) > 1 else kwargs.get("pad")
    if not isinstance(p, (tuple, list)):
        return [TOP]
    if len(p) % 2 != 0:
        emit(ctx, ErrKind.DIM, "pad 的长度必须是偶数", op="pad")
        return [TOP]
    k = len(p) // 2
    if k > x.rank:
        emit(ctx, ErrKind.INDEX, f"pad 的维数 {k} > 输入秩 {x.rank}", op="pad")
        return [TOP]
    shape = list(x.shape)
    for i in range(k):
        d = x.rank - 1 - i
        left = to_int(p[2 * i])
        right = to_int(p[2 * i + 1])
        if left is None or right is None:
            shape[d] = TOP
            continue
        shape[d] = dim_add(dim_add(shape[d], ctx.const(left)), ctx.const(right))
    return [AbsTensor(shape=tuple(shape), dtype=x.dtype, device=x.device)]


@register("cat", "concat")
def cat(ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any) -> list[AbsVal]:
    """非拼接维必须一致（E1/E2）。"""
    tensors = [t for t in ins if isinstance(t, AbsTensor)]
    if not tensors:
        return [TOP]

    dim_raw = kwargs.get("dim")
    if dim_raw is None and len(args) > 1 and not isinstance(args[1], (tuple, list)):
        dim_raw = args[1]
    d = to_int(dim_raw if dim_raw is not None else 0)
    if d is None:
        return [TOP]

    rank = tensors[0].rank
    nd = normalize_dim(d, rank)
    if nd is None:
        emit(ctx, ErrKind.INDEX, f"cat 的 dim={d} 超出秩 {rank}", op="cat")
        return [TOP]

    base = tensors[0]
    for t in tensors[1:]:
        if t.rank != rank:
            emit(ctx, ErrKind.RANK, f"cat 输入秩不一致: {rank} vs {t.rank}", op="cat")
            continue
        for i, (a, b) in enumerate(zip(base.shape, t.shape, strict=True)):
            if i == nd:
                continue
            check_dim_eq(ctx, a, b, ErrKind.DIM, f"cat 第 {i} 维 {a} != {b}", op="cat")

    out = list(base.shape)
    total: Dim = ctx.const(0)
    for t in tensors:
        total = dim_add(total, t.shape[nd])
    out[nd] = total

    return [AbsTensor(shape=tuple(out), dtype=base.dtype, device=base.device)]


@register("stack")
def stack(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    tensors = [t for t in ins if isinstance(t, AbsTensor)]
    if not tensors:
        return [TOP]
    dim_raw = kwargs.get("dim")
    if dim_raw is None and len(args) > 1 and isinstance(args[1], int):
        dim_raw = args[1]
    d = to_int(dim_raw if dim_raw is not None else 0)
    if d is None:
        return [TOP]
    rank = tensors[0].rank
    if not -(rank + 1) <= d <= rank:
        emit(ctx, ErrKind.INDEX, f"stack 的 dim={d} 超出范围", op="stack")
        return [TOP]
    nd = d % (rank + 1)

    base = tensors[0]
    for t in tensors[1:]:
        if t.rank != rank:
            emit(ctx, ErrKind.RANK, f"stack 输入秩不一致: {rank} vs {t.rank}", op="stack")
            continue
        for i, (a, b) in enumerate(zip(base.shape, t.shape, strict=True)):
            check_dim_eq(ctx, a, b, ErrKind.DIM, f"stack 第 {i} 维 {a} != {b}", op="stack")

    out = base.shape[:nd] + (ctx.const(len(tensors)),) + base.shape[nd:]
    return [AbsTensor(shape=out, dtype=base.dtype, device=base.device)]


@register("split")
def split(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    if x is None:
        return [TOP]
    arg = args[1] if len(args) > 1 else kwargs.get("split_size_or_sections")
    dim_raw = kwargs.get("dim", args[2] if len(args) > 2 else 0)
    d = to_int(dim_raw)
    if d is None:
        return [TOP]
    nd = normalize_dim(d, x.rank)
    if nd is None:
        emit(ctx, ErrKind.INDEX, f"split 的 dim={d} 非法", op="split")
        return [TOP]
    length = x.shape[nd]
    chunks: list[AbsTensor] = []

    if isinstance(arg, (tuple, list)):
        sizes = [to_int(v) for v in arg]
        if any(s is None for s in sizes):
            return [TOP]
        sints = [s for s in sizes if s is not None]
        c = dim_to_int(length)
        if c is not None and sum(sints) != c:
            emit(ctx, ErrKind.DIM, f"split sections 之和 {sum(sints)} != {c}", op="split")
        for s in sints:
            sh = list(x.shape)
            sh[nd] = ctx.const(s)
            chunks.append(AbsTensor(shape=tuple(sh), dtype=x.dtype, device=x.device))
        return [AbsTuple(tuple(chunks))]

    split_size = to_int(arg)
    c = dim_to_int(length)
    if split_size is None or split_size <= 0 or c is None:
        return [TOP]
    remaining = c
    while remaining > 0:
        take = min(split_size, remaining)
        sh = list(x.shape)
        sh[nd] = ctx.const(take)
        chunks.append(AbsTensor(shape=tuple(sh), dtype=x.dtype, device=x.device))
        remaining -= take
    return [AbsTuple(tuple(chunks))]


@register("chunk")
def chunk(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    if x is None:
        return [TOP]
    n_raw = args[1] if len(args) > 1 else kwargs.get("chunks")
    dim_raw = kwargs.get("dim", args[2] if len(args) > 2 else 0)
    n = to_int(n_raw)
    d = to_int(dim_raw)
    if n is None or d is None or n <= 0:
        return [TOP]
    nd = normalize_dim(d, x.rank)
    if nd is None:
        emit(ctx, ErrKind.INDEX, f"chunk 的 dim={d} 非法", op="chunk")
        return [TOP]
    c = dim_to_int(x.shape[nd])
    if c is None:
        return [TOP]
    size = math.ceil(c / n)
    chunks: list[AbsTensor] = []
    remaining = c
    while remaining > 0:
        take = min(size, remaining)
        sh = list(x.shape)
        sh[nd] = ctx.const(take)
        chunks.append(AbsTensor(shape=tuple(sh), dtype=x.dtype, device=x.device))
        remaining -= take
    return [AbsTuple(tuple(chunks))]


@register("narrow")
def narrow(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    if x is None:
        return [TOP]
    dim_raw = kwargs.get("dim", args[1] if len(args) > 1 else None)
    start_raw = kwargs.get("start", args[2] if len(args) > 2 else None)
    len_raw = kwargs.get("length", args[3] if len(args) > 3 else None)
    d = to_int(dim_raw)
    if d is None:
        return [TOP]
    nd = normalize_dim(d, x.rank)
    if nd is None:
        emit(ctx, ErrKind.INDEX, f"narrow 的 dim={d} 非法", op="narrow")
        return [TOP]
    length_dim = to_dim(len_raw, ctx)
    start = to_int(start_raw)
    c = dim_to_int(x.shape[nd])
    li = dim_to_int(length_dim)
    if (
        c is not None
        and start is not None
        and li is not None
        and (start < 0 or li < 0 or start + li > c)
    ):
        emit(ctx, ErrKind.DIM, f"narrow 越界: start={start}, len={li}, dim={c}", op="narrow")
    shape = list(x.shape)
    shape[nd] = length_dim
    return [AbsTensor(shape=tuple(shape), dtype=x.dtype, device=x.device)]


@register("select")
def select(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    if x is None:
        return [TOP]
    d = to_int(kwargs.get("dim", args[1] if len(args) > 1 else None))
    idx = to_int(kwargs.get("index", args[2] if len(args) > 2 else None))
    if d is None:
        return [TOP]
    nd = normalize_dim(d, x.rank)
    if nd is None:
        emit(ctx, ErrKind.INDEX, f"select 的 dim={d} 非法", op="select")
        return [TOP]
    c = dim_to_int(x.shape[nd])
    if c is not None and idx is not None and not (-c <= idx < c):
        emit(ctx, ErrKind.INDEX, f"select 的 index={idx} 越界 (dim={c})", op="select")
    out = x.shape[:nd] + x.shape[nd + 1 :]
    return [AbsTensor(shape=out, dtype=x.dtype, device=x.device)]


@register("unbind")
def unbind(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    if x is None:
        return [TOP]
    d = to_int(kwargs.get("dim", args[1] if len(args) > 1 else 0))
    if d is None:
        return [TOP]
    nd = normalize_dim(d, x.rank)
    if nd is None:
        emit(ctx, ErrKind.INDEX, f"unbind 的 dim={d} 非法", op="unbind")
        return [TOP]
    c = dim_to_int(x.shape[nd])
    if c is None:
        return [TOP]
    out_shape = x.shape[:nd] + x.shape[nd + 1 :]
    items = tuple(AbsTensor(shape=out_shape, dtype=x.dtype, device=x.device) for _ in range(c))
    return [AbsTuple(items)]


def _slice_len(dim: Dim, sl: slice, ctx: Any) -> Dim:
    c = dim_to_int(dim)
    if c is not None:
        start, stop, step = sl.indices(c)
        return ctx.const(len(range(start, stop, step)))
    if (
        (sl.start is None or sl.start == 0)
        and sl.stop is None
        and (sl.step is None or sl.step == 1)
    ):
        return dim
    return TOP


def _index_shape(shape: tuple[Dim, ...], idx: Any, ctx: Any) -> tuple[Dim, ...] | None:
    if not isinstance(idx, tuple):
        idx = (idx,)
    if sum(1 for x in idx if x is Ellipsis) > 1:
        emit(ctx, ErrKind.INDEX, "getitem 中只能有一个省略号", op="getitem")
        return None
    consuming = sum(1 for x in idx if x is not Ellipsis and x is not None)
    rank = len(shape)
    if consuming > rank:
        emit(ctx, ErrKind.INDEX, f"getitem 索引数 {consuming} > 秩 {rank}", op="getitem")
        return None
    fill = rank - consuming
    items: list[Any] = []
    for x in idx:
        if x is Ellipsis:
            items.extend([slice(None)] * fill)
        else:
            items.append(x)

    out: list[Dim] = []
    di = 0
    for item in items:
        if item is None:
            out.append(ctx.const(1))
            continue
        if di >= rank:
            emit(ctx, ErrKind.INDEX, "getitem 索引过多", op="getitem")
            return None
        dim = shape[di]
        if isinstance(item, int):
            c = dim_to_int(dim)
            if c is not None and not (-c <= item < c):
                emit(ctx, ErrKind.INDEX, f"getitem 的索引 {item} 越界 (dim={c})", op="getitem")
            di += 1
        elif isinstance(item, slice):
            out.append(_slice_len(dim, item, ctx))
            di += 1
        else:
            return None
    while di < rank:
        out.append(shape[di])
        di += 1
    return tuple(out)


@register("getitem")
def getitem(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    # 索引对象可能是 AbsTensor，也可能是 AbsTuple（来自 split/chunk/max 等）
    if not args:
        return [TOP]
    obj = args[0]
    idx = args[1] if len(args) > 1 else kwargs.get("index")

    if isinstance(obj, AbsTuple):
        if isinstance(idx, int):
            if -len(obj.items) <= idx < len(obj.items):
                return [obj.items[idx]]
            emit(ctx, ErrKind.INDEX, f"tuple 索引 {idx} 越界", op="getitem")
            return [TOP]
        if isinstance(idx, slice):
            return [AbsTuple(obj.items[idx])]
        return [TOP]

    if not isinstance(obj, AbsTensor):
        return [TOP]
    out = _index_shape(obj.shape, idx, ctx)
    if out is None:
        return [TOP]
    return [AbsTensor(shape=out, dtype=obj.dtype, device=obj.device)]
