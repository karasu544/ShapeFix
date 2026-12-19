"""形状约束的布尔组合辅助。"""

from __future__ import annotations

from typing import Any


def negate_constraint(c: Any) -> Any:
    if not isinstance(c, tuple) or not c:
        return ("not", c)
    kind = c[0]
    if kind == "eq":
        return ("ne", c[1], c[2])
    if kind == "ne":
        return ("eq", c[1], c[2])
    if kind == "lt":
        return ("ge", c[1], c[2])
    if kind == "le":
        return ("gt", c[1], c[2])
    if kind == "gt":
        return ("le", c[1], c[2])
    if kind == "ge":
        return ("lt", c[1], c[2])
    if kind == "not":
        return c[1]
    if kind == "and":
        return ("or", *[negate_constraint(x) for x in c[1:]])
    if kind == "or":
        return ("and", *[negate_constraint(x) for x in c[1:]])
    return ("not", c)


def and_constraints(cs: list[Any]) -> Any | None:
    if not cs:
        return None
    if len(cs) == 1:
        return cs[0]
    return ("and", *cs)


def or_constraints(cs: list[Any]) -> Any | None:
    if not cs:
        return None
    if len(cs) == 1:
        return cs[0]
    return ("or", *cs)
