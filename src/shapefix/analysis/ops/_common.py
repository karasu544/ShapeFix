"""算子共用的形状辅助函数。"""

from __future__ import annotations

import math
from typing import Any

from shapefix.analysis.errors import ErrKind, ShapeError
from shapefix.domain.poly import Poly
from shapefix.domain.value import TOP, AbsInt, Dim, dim_add, dim_mul


def is_top(d: Dim) -> bool:
    return d is TOP


def is_one(d: Dim) -> bool:
    return isinstance(d, Poly) and d.is_const() and d.const_value() == 1


def to_int(value: Any) -> int | None:
    """把 int / AbsInt / 常量 Poly / 整数值 float 转成 int；否则 None。"""
    if isinstance(value, AbsInt):
        value = value.value
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, Poly) and value.is_const():
        return value.const_value()
    return None


def dim_to_int(d: Dim) -> int | None:
    if isinstance(d, Poly) and d.is_const():
        return d.const_value()
    return None


def to_dim(value: Any, ctx: Any) -> Dim:
    """把 AbsInt / int 统一成 Dim；认不出来的退化为 ⊤。"""
    if isinstance(value, AbsInt):
        return value.value
    if isinstance(value, int):
        return ctx.const(value)
    if isinstance(value, float) and value.is_integer():
        return ctx.const(int(value))
    return TOP


def dim_status(a: Dim, b: Dim) -> str:
    """返回 ok / bad / maybe / unknown。

    ok      : 结构相等，确定安全
    bad     : 两个常量不等，确定出错
    maybe   : 符号不等，需 SMT 判定是否可能相等
    unknown : 有 ⊤ 参与，无法判断（不报错）
    """
    if a is TOP or b is TOP:
        return "unknown"
    if a == b:
        return "ok"
    if isinstance(a, Poly) and isinstance(b, Poly) and a.is_const() and b.is_const():
        return "bad"
    return "maybe"


def prod(dims: tuple[Dim, ...], ctx: Any) -> Dim:
    """元素数乘积；次数超限时 dim_mul 会退化为 ⊤。"""
    result: Dim = ctx.const(1)
    for d in dims:
        result = dim_mul(result, d)
    return result


def op_name(ctx: Any) -> str:
    target = ctx.node.target
    return target if isinstance(target, str) else getattr(target, "__name__", str(target))


def emit(
    ctx: Any, kind: ErrKind, message: str, *, op: str | None = None, constraint: Any = None
) -> None:
    node = ctx.node
    ctx.emit(
        ShapeError(
            node=node.name,
            op=op or str(node.target),
            kind=kind,
            message=message,
            constraint=constraint,
            blame=tuple(n.name for n in node.all_input_nodes),
        )
    )


def check_dim_eq(
    ctx: Any, a: Dim, b: Dim, kind: ErrKind, message: str, *, op: str | None = None
) -> str:
    status = dim_status(a, b)
    if status == "bad":
        emit(ctx, kind, message, op=op, constraint=("eq", a, b))
    elif status == "maybe":
        emit(ctx, kind, message + " (maybe)", op=op, constraint=("eq", a, b))
    return status


def broadcast(s1: tuple[Dim, ...], s2: tuple[Dim, ...], ctx: Any) -> tuple[Dim, ...]:
    """从右往左对齐；缺失的维按 1 处理。"""
    n = max(len(s1), len(s2))
    a_pad = (ctx.const(1),) * (n - len(s1)) + s1
    b_pad = (ctx.const(1),) * (n - len(s2)) + s2

    out: list[Dim] = []
    for a, b in zip(a_pad, b_pad, strict=True):
        if is_top(a) or is_top(b):
            out.append(TOP)
        elif is_one(a):
            out.append(b)
        elif is_one(b) or a == b:
            out.append(a)
        elif isinstance(a, Poly) and isinstance(b, Poly) and a.is_const() and b.is_const():
            emit(
                ctx,
                ErrKind.BROADCAST,
                f"{a} 与 {b} 无法广播",
                op="broadcast",
                constraint=("broadcast", a, b),
            )
            out.append(TOP)
        else:
            emit(
                ctx,
                ErrKind.BROADCAST,
                f"{a} 与 {b} 可能无法广播",
                op="broadcast",
                constraint=("broadcast", a, b),
            )
            out.append(TOP)
    return tuple(out)


def normalize_dim(dim: int, rank: int) -> int | None:
    if rank <= 0:
        return None
    if -rank <= dim < rank:
        return dim % rank
    return None


def int_tuple(value: Any, n: int, default: int | None = None) -> tuple[int, ...] | None:
    """把 int / int 序列规范化为长度 n 的整数元组。"""
    if value is None:
        value = default
    if value is None:
        return None
    if isinstance(value, (tuple, list)):
        vals: list[int] = []
        for v in value:
            iv = to_int(v)
            if iv is None:
                return None
            vals.append(iv)
        return tuple(vals) if len(vals) == n else None
    iv = to_int(value)
    if iv is None:
        return None
    return (iv,) * n


def spatial_out(
    dim: Dim,
    k: int,
    s: int,
    p: int,
    dil: int,
    ctx: Any,
    *,
    ceil_mode: bool = False,
) -> Dim:
    """卷积 / 池化的空间维输出。符号维且 stride>1 时退化为 ⊤。"""
    c = dim_to_int(dim)
    if c is not None:
        num = c + 2 * p - dil * (k - 1) - 1
        out = math.ceil(num / s) + 1 if ceil_mode else math.floor(num / s) + 1
        return ctx.const(max(out, 0))
    if s == 1:
        return dim_add(dim, ctx.const(2 * p - dil * (k - 1)))
    return TOP
