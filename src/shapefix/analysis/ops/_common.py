"""算子共用的形状辅助函数。"""

from __future__ import annotations

from typing import Any

from shapefix.analysis.errors import ErrKind, ShapeError
from shapefix.domain.poly import Poly
from shapefix.domain.value import TOP, AbsInt, Dim, dim_mul


def is_top(d: Dim) -> bool:
    return d is TOP


def is_one(d: Dim) -> bool:
    return isinstance(d, Poly) and d.is_const() and d.const_value() == 1


def to_dim(value: Any, ctx: Any) -> Dim:
    """把 AbsInt / int 统一成 Dim；认不出来的退化为 ⊤。"""
    if isinstance(value, AbsInt):
        return value.value
    if isinstance(value, int):
        return ctx.const(value)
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
            emit(ctx, ErrKind.BROADCAST, f"{a} 与 {b} 无法广播", op="broadcast")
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
