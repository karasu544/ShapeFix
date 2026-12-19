"""把维度多项式与约束编码为 Z3 公式。

约定
----
- 每个形状变量 ``v_i`` 对应一个 ``z3.Int``，并附加 ``v_i >= 1``；
- 多项式按规范形展开为 Z3 算术表达式；
- 约束求解设置超时，超时视为"无法判定"，由调用方降级。

支持的约束形式：
- ``("eq", a, b)`` / ``("ne", a, b)``
- ``("lt", a, b)`` / ``("le", a, b)`` / ``("gt", a, b)`` / ``("ge", a, b)``
- ``("broadcast", a, b)`` 表示 ``a == b or a == 1 or b == 1``
- ``("false",)``
"""

from __future__ import annotations

from typing import Any

import z3

from shapefix.analysis.errors import ShapeError
from shapefix.domain.poly import Poly

DEFAULT_TIMEOUT_MS = 5000


def make_vars(nvars: int) -> list[z3.Int]:
    return [z3.Int(f"v{i}") for i in range(nvars)]


def poly_to_z3(poly: Poly, vars_: list[z3.Int]) -> z3.ArithRef:
    """把多项式转成 Z3 算术表达式。"""
    total: z3.ArithRef = z3.IntVal(0)
    for exp, coeff in poly.terms.items():
        term: z3.ArithRef = z3.IntVal(coeff)
        for i, e in enumerate(exp):
            if e:
                term = term * (vars_[i] ** e)
        total = total + term
    return total


def positive_constraints(vars_: list[z3.Int]) -> list[z3.BoolRef]:
    return [v >= 1 for v in vars_]


def _dim_to_z3(d: Any, vars_: list[z3.Int]) -> z3.ArithRef | None:
    if isinstance(d, Poly):
        return poly_to_z3(d, vars_)
    return None


def _encode_one(c: Any, vars_: list[z3.Int]) -> z3.BoolRef | None:
    if not isinstance(c, tuple) or not c:
        return None
    kind = c[0]
    if kind == "false":
        return z3.BoolVal(False)
    if kind == "and":
        parts = [_encode_one(x, vars_) for x in c[1:]]
        if any(p is None for p in parts):
            return None
        return z3.And(*parts) if parts else z3.BoolVal(True)
    if kind == "or":
        parts = [_encode_one(x, vars_) for x in c[1:]]
        if any(p is None for p in parts):
            return None
        return z3.Or(*parts) if parts else z3.BoolVal(False)
    if kind == "not":
        if len(c) != 2:
            return None
        inner = _encode_one(c[1], vars_)
        return None if inner is None else z3.Not(inner)
    if len(c) < 3:
        return None
    a = _dim_to_z3(c[1], vars_)
    b = _dim_to_z3(c[2], vars_)
    if a is None or b is None:
        return None
    if kind == "eq":
        return a == b
    if kind == "ne":
        return a != b
    if kind == "lt":
        return a < b
    if kind == "le":
        return a <= b
    if kind == "gt":
        return a > b
    if kind == "ge":
        return a >= b
    if kind == "broadcast":
        return z3.Or(a == b, a == 1, b == 1)
    return None


def constraints_to_z3(constraints: list[Any], vars_: list[z3.Int]) -> list[z3.BoolRef] | None:
    """把约束列表编码成 Z3 布尔公式；遇到无法编码的约束返回 None。"""
    out: list[z3.BoolRef] = []
    for c in constraints:
        encoded = _encode_one(c, vars_)
        if encoded is None:
            return None
        out.append(encoded)
    return out


def check_constraints(
    constraints: list[Any], nvars: int, timeout_ms: int = DEFAULT_TIMEOUT_MS
) -> tuple[bool | None, tuple[int, ...] | None]:
    """返回 (是否可满足, 一个满足赋值)。unknown 时返回 (None, None)。"""
    vars_ = make_vars(nvars)
    encoded = constraints_to_z3(constraints, vars_)
    if encoded is None:
        return None, None

    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    for c in positive_constraints(vars_):
        solver.add(c)
    for c in encoded:
        solver.add(c)

    res = solver.check()
    if res == z3.sat:
        model = solver.model()
        values = tuple(model.eval(v, model_completion=True).as_long() for v in vars_)
        return True, values
    if res == z3.unsat:
        return False, None
    return None, None


def encode_error(error: ShapeError, nvars: int) -> tuple[z3.Solver, list[z3.Int]]:
    """把 ``error.constraint`` 编码进 solver，返回 (solver, 变量表)。"""
    vars_ = make_vars(nvars)
    solver = z3.Solver()
    for c in positive_constraints(vars_):
        solver.add(c)
    if error.constraint is not None:
        encoded = constraints_to_z3([error.constraint], vars_)
        if encoded is not None:
            for c in encoded:
                solver.add(c)
    return solver, vars_


def is_satisfiable(error: ShapeError, nvars: int, timeout_ms: int = DEFAULT_TIMEOUT_MS) -> Any:
    """返回 ``True`` / ``False`` / ``None``（unknown）。"""
    solver, _ = encode_error(error, nvars)
    solver.set("timeout", timeout_ms)
    res = solver.check()
    if res == z3.sat:
        return True
    if res == z3.unsat:
        return False
    return None
