"""把维度多项式与错误约束编码为 Z3 公式。

约定
----
- 每个形状变量 ``v_i`` 对应一个 ``z3.Int``，并附加 ``v_i >= 1``；
- 多项式按规范形展开为 Z3 算术表达式；
- 约束求解设置超时（默认 500ms），超时视为"无法判定"，由调用方降级。

优先用规范形判等，只有结构不等时才调用本模块。非线性整数算术在 Z3 中不完备，
因此超时与 ``unknown`` 必须显式处理。
"""

from __future__ import annotations

from typing import Any

import z3

from shapefix.analysis.errors import ShapeError
from shapefix.domain.poly import Poly

DEFAULT_TIMEOUT_MS = 500


def make_vars(nvars: int) -> list[z3.Int]:
    return [z3.Int(f"v{i}") for i in range(nvars)]


def poly_to_z3(poly: Poly, vars_: list[z3.Int]) -> z3.ArithRef:
    """把多项式转成 Z3 算术表达式。"""
    raise NotImplementedError("W3")


def positive_constraints(vars_: list[z3.Int]) -> list[z3.BoolRef]:
    return [v >= 1 for v in vars_]


def encode_error(error: ShapeError, nvars: int) -> tuple[z3.Solver, list[z3.Int]]:
    """把 ``error.constraint`` 编码进 solver，返回 (solver, 变量表)。"""
    raise NotImplementedError("W3")


def is_satisfiable(error: ShapeError, nvars: int, timeout_ms: int = DEFAULT_TIMEOUT_MS) -> Any:
    """返回 ``True`` / ``False`` / ``None``（unknown）。"""
    raise NotImplementedError("W3")
