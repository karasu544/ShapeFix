"""修复规格与形状测试。"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Any

from shapefix.domain.constraints import (
    and_constraints,
    negate_constraint,
    or_constraints,
)
from shapefix.domain.poly import Poly


@dataclass(frozen=True)
class ShapeTest:
    """一个具体形状测试：输入形状 + 可选的期望输出形状。"""

    input_shape: tuple[int, ...]
    expected_output: tuple[int, ...] | None = None
    name: str = ""

    def label(self) -> str:
        src = "(" + ", ".join(str(d) for d in self.input_shape) + ")"
        dst = (
            "(" + ", ".join(str(d) for d in self.expected_output) + ")"
            if self.expected_output is not None
            else "?"
        )
        return f"{self.name or 'test'}: {src} -> {dst}"


@dataclass(frozen=True)
class SymbolicTarget:
    """一个符号目标：输入形状变量、可选的目标条件与期望输出表达式。"""

    input_tokens: tuple[str, ...]
    condition: str | None = None
    expected_tokens: tuple[str, ...] | None = None
    name: str = "symbolic"

    def label(self) -> str:
        src = "(" + ", ".join(self.input_tokens) + ")"
        dst = "(" + ", ".join(self.expected_tokens) + ")" if self.expected_tokens else "?"
        cond = f" if {self.condition}" if self.condition else ""
        return f"{self.name}: {src}{cond} -> {dst}"


@dataclass
class RepairSpec:
    """修复任务的目标：形状测试或符号目标，以及搜索预算。"""

    tests: list[ShapeTest] = field(default_factory=list)
    max_edits: int = 2
    max_candidates: int = 200
    symbolic: SymbolicTarget | None = None


def parse_shape(raw: str) -> tuple[int, ...]:
    """解析具体形状字符串，例如 ``2,128,8``。"""
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("空形状")
    shape: list[int] = []
    for part in parts:
        try:
            shape.append(int(part))
        except ValueError as exc:
            raise ValueError(f"修复目标必须是具体整数形状，收到 {raw!r}") from exc
    return tuple(shape)


def format_shape(shape: tuple[int, ...]) -> str:
    return "(" + ", ".join(str(d) for d in shape) + ")"


def parse_tokens(raw: str) -> tuple[str, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("空的形状表达式")
    return tuple(parts)


def _var_index(name: str, var_names: tuple[str, ...]) -> int:
    try:
        return var_names.index(name)
    except ValueError as exc:
        raise ValueError(f"未知的形状变量 {name}") from exc


def _poly_from_ast(node: ast.expr, var_names: tuple[str, ...]) -> Poly:
    nvars = len(var_names)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int):
            raise ValueError(f"期望输出只支持整数表达式，收到 {node.value!r}")
        return Poly.const(nvars, node.value)
    if isinstance(node, ast.Name):
        return Poly.var(nvars, _var_index(node.id, var_names))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_poly_from_ast(node.operand, var_names)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _poly_from_ast(node.operand, var_names)
    if isinstance(node, ast.BinOp):
        left = _poly_from_ast(node.left, var_names)
        right = _poly_from_ast(node.right, var_names)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if (
            isinstance(node.op, ast.Pow)
            and isinstance(node.right, ast.Constant)
            and isinstance(node.right.value, int)
        ):
            return left**node.right.value
        raise ValueError("期望输出只支持 + - * 和整数幂")
    raise ValueError(f"不支持的形状表达式: {ast.dump(node)}")


def parse_dim_expression(expr: str, var_names: tuple[str, ...]) -> Poly:
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"无法解析形状表达式 {expr!r}") from exc
    return _poly_from_ast(tree.body, var_names)


def parse_expected_tokens(
    tokens: tuple[str, ...] | None, var_names: tuple[str, ...]
) -> tuple[Poly, ...] | None:
    if tokens is None:
        return None
    return tuple(parse_dim_expression(token, var_names) for token in tokens)


def _constraint_from_ast(node: ast.expr, var_names: tuple[str, ...]) -> Any | None:
    """返回约束；``None`` 表示恒真。"""
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return None if node.value else ("false",)
    if isinstance(node, ast.BoolOp):
        parts = [_constraint_from_ast(value, var_names) for value in node.values]
        if isinstance(node.op, ast.And):
            if any(part == ("false",) for part in parts):
                return ("false",)
            filtered = [part for part in parts if part is not None]
            return and_constraints(filtered)
        if any(part is None for part in parts):
            return None
        filtered = [part for part in parts if part is not None]
        if not filtered:
            return ("false",)
        return or_constraints(filtered)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        inner = _constraint_from_ast(node.operand, var_names)
        if inner is None:
            return ("false",)
        if inner == ("false",):
            return None
        return negate_constraint(inner)
    if isinstance(node, ast.Compare):
        left = _poly_from_ast(node.left, var_names)
        comparisons: list[Any] = []
        prev = left
        for op, comparator in zip(node.ops, node.comparators, strict=True):
            right = _poly_from_ast(comparator, var_names)
            name = {
                ast.Eq: "eq",
                ast.NotEq: "ne",
                ast.Lt: "lt",
                ast.LtE: "le",
                ast.Gt: "gt",
                ast.GtE: "ge",
            }.get(type(op))
            if name is None:
                raise ValueError("目标条件只支持 == != < <= > >=")
            comparisons.append((name, prev, right))
            prev = right
        return and_constraints(comparisons)
    raise ValueError(f"不支持的目标条件: {ast.dump(node)}")


def parse_target_condition(expr: str | None, var_names: tuple[str, ...]) -> Any | None:
    if not expr:
        return None
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"无法解析目标条件 {expr!r}") from exc
    if not isinstance(tree.body, ast.expr):
        raise ValueError("目标条件必须是表达式")
    return _constraint_from_ast(tree.body, var_names)
