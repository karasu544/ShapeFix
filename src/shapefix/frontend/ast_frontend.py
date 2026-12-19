"""基于 Python AST 的路径敏感形状分析与受限内联（支持 if / for / while）。"""

from __future__ import annotations

import ast
import builtins
import inspect
import textwrap
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn

from shapefix.analysis.engine import collect_tensors
from shapefix.analysis.errors import ShapeError
from shapefix.analysis.registry import MODULE_OPS, OP_ALIASES, TRANSFER, transfer_for
from shapefix.contracts.types import Contract, PathContract
from shapefix.domain.constraints import (
    and_constraints as _and_list,
)
from shapefix.domain.constraints import (
    negate_constraint as _negate,
)
from shapefix.domain.constraints import (
    or_constraints as _or_list,
)
from shapefix.domain.poly import Poly
from shapefix.domain.value import (
    TOP,
    AbsBool,
    AbsInt,
    AbsTensor,
    AbsTuple,
    AbsVal,
    Dim,
    dim_add,
    dim_mul,
)
from shapefix.frontend.lift import SymbolicSpec
from shapefix.solver.encode import check_constraints


class UnsupportedError(Exception):
    """AST 前端不支持的语法/语义。"""


# ---------------------------------------------------------------------------
# 约束辅助
# ---------------------------------------------------------------------------


def _dedupe(cs: list[Any]) -> list[Any]:
    seen: set[str] = set()
    out: list[Any] = []
    for c in cs:
        key = repr(c)
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


# ---------------------------------------------------------------------------
# 状态与调用上下文
# ---------------------------------------------------------------------------


@dataclass
class _State:
    env: dict[str, Any] = field(default_factory=dict)
    pc: list[Any] = field(default_factory=list)
    pre: list[Any] = field(default_factory=list)
    hard: list[ShapeError] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)
    records: list[CallRecord] = field(default_factory=list)
    control_origins: list[ControlOrigin] = field(default_factory=list)
    loop_stack: list[LoopContext] = field(default_factory=list)
    returned: bool = False
    output: Any = None
    control: str | None = None

    def clone(self) -> _State:
        return _State(
            env=dict(self.env),
            pc=list(self.pc),
            pre=list(self.pre),
            hard=list(self.hard),
            unknown=list(self.unknown),
            records=list(self.records),
            control_origins=list(self.control_origins),
            loop_stack=list(self.loop_stack),
            returned=self.returned,
            output=self.output,
            control=self.control,
        )


@dataclass
class _CallCtx:
    spec: SymbolicSpec
    node: Any
    module: Any = None
    errors: list[ShapeError] = field(default_factory=list)
    assumptions: list[Any] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)

    @property
    def nvars(self) -> int:
        return self.spec.nvars

    def const(self, c: int) -> Poly:
        return Poly.const(self.nvars, c)

    def emit(self, error: ShapeError) -> None:
        self.errors.append(error)


@dataclass(frozen=True)
class LoopContext:
    """动态循环上下文：哪次循环、第几次迭代。"""

    kind: str
    lineno: int
    col_offset: int
    iteration: int


@dataclass(frozen=True)
class ControlOrigin:
    """动态控制依赖来源：一次 if / while 条件判定。"""

    kind: str
    lineno: int
    col_offset: int
    branch: str | None = None
    deps: tuple[int, ...] = ()
    inlined: bool = False


@dataclass
class CallRecord:
    """一次算子调用的轨迹，用于修复阶段的失败定位。"""

    op: str
    module_path: str | None = None
    module_type: str | None = None
    input_shapes: tuple[tuple[Dim, ...], ...] = field(default_factory=tuple)
    output_shape: tuple[Dim, ...] | None = None
    errors: list[Any] = field(default_factory=list)
    hard_errors: list[ShapeError] = field(default_factory=list)
    unknown: bool = False
    lineno: int | None = None
    col_offset: int | None = None
    record_id: int = 0
    data_deps: tuple[int, ...] = ()
    control_origins: tuple[ControlOrigin, ...] = ()
    loop_stack: tuple[LoopContext, ...] = ()
    inlined: bool = False


# ---------------------------------------------------------------------------
# 前向源码解析
# ---------------------------------------------------------------------------


def _get_callable_ast(func: Any, label: str) -> tuple[ast.FunctionDef, dict[str, Any]]:
    target = getattr(func, "__func__", func)
    globals_ = getattr(target, "__globals__", {})
    try:
        src = inspect.getsource(func)
    except (OSError, TypeError) as exc:
        raise UnsupportedError(f"无法读取 {label} 源码") from exc
    try:
        tree = ast.parse(textwrap.dedent(src))
    except SyntaxError as exc:
        raise UnsupportedError(f"{label} 源码解析失败") from exc
    fdef = next(
        (n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))), None
    )
    if fdef is None or not isinstance(fdef, ast.FunctionDef):
        raise UnsupportedError(f"找不到 {label} 定义")
    return fdef, globals_


def _is_straight_line_function(fdef: ast.FunctionDef) -> bool:
    """受限内联限制：单基本块、没有分支/循环、只有一个末尾 return。"""
    returns = [node for node in ast.walk(fdef) if isinstance(node, ast.Return)]
    if len(returns) != 1:
        return False
    if not fdef.body or fdef.body[-1] is not returns[0]:
        return False
    forbidden = (
        ast.If,
        ast.For,
        ast.While,
        ast.AsyncFor,
        ast.Try,
        ast.Raise,
        ast.Break,
        ast.Continue,
        ast.IfExp,
        ast.Yield,
        ast.YieldFrom,
        ast.Await,
        ast.Lambda,
        ast.FunctionDef,
        ast.AsyncFunctionDef,
    )
    for node in ast.walk(fdef):
        if node is fdef:
            continue
        if isinstance(node, forbidden):
            return False
    return True


def _is_user_forward(module: nn.Module) -> bool:
    forward = getattr(type(module), "forward", None)
    module_name = getattr(forward, "__module__", "") or ""
    return not module_name.startswith(("torch.", "torchvision."))


def _is_user_method(method: Any) -> bool:
    target = getattr(method, "__func__", method)
    module_name = getattr(target, "__module__", "") or ""
    return not module_name.startswith(("torch.", "torchvision.", "builtins."))


def _get_forward(model: nn.Module) -> tuple[ast.FunctionDef, dict[str, Any]]:
    func = getattr(model, "forward", None)
    if func is None:
        raise UnsupportedError("模型没有 forward 方法")
    return _get_callable_ast(func, "forward")


def has_control_flow(model: nn.Module) -> bool:
    try:
        fdef, _ = _get_forward(model)
    except UnsupportedError:
        return False
    return any(isinstance(n, (ast.If, ast.For, ast.While)) for n in ast.walk(fdef))


# ---------------------------------------------------------------------------
# 解释器
# ---------------------------------------------------------------------------


class _Interpreter:
    def __init__(self, model: nn.Module, spec: SymbolicSpec, globals_: dict[str, Any]) -> None:
        self.model = model
        self.spec = spec
        self.nvars = spec.nvars
        self.globals = globals_
        self.max_states = 256
        self.max_loop_iters = 1000
        self.max_while_iters = 1000
        self.input_names: tuple[str, ...] = ()
        self.module_paths = {id(m): name for name, m in model.named_modules()}
        self.current_site: ast.AST | None = None
        self._record_counter = 0
        self.value_origins: dict[int, int] = {}
        self.expr_deps: dict[int, tuple[int, ...]] = {}
        self._origin_keepalive: list[Any] = []
        self.inlining_depth = 0
        self.max_inlining_depth = 8
        self.call_stack: list[tuple[int, int]] = []

    # ---------- 基础 ----------

    def _to_abs(self, value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            return AbsTensor(
                shape=tuple(Poly.const(self.nvars, int(d)) for d in value.shape),
                dtype=str(value.dtype),
                device=str(value.device),
            )
        return value

    def _collect_origins(self, value: Any) -> list[int]:
        out: list[int] = []
        if isinstance(value, (AbsTensor, AbsInt, AbsBool, AbsTuple)):
            rid = self.value_origins.get(id(value))
            if rid is not None:
                out.append(rid)
            deps = self.expr_deps.get(id(value))
            if deps:
                out.extend(deps)
            if isinstance(value, AbsTuple):
                for item in value.items:
                    out.extend(self._collect_origins(item))
        elif isinstance(value, (list, tuple)):
            for item in value:
                out.extend(self._collect_origins(item))
        elif isinstance(value, dict):
            for item in value.values():
                out.extend(self._collect_origins(item))
        return out

    def _with_expr_deps(self, value: Any, *deps_values: Any) -> Any:
        if not isinstance(value, (AbsTensor, AbsInt, AbsBool, AbsTuple)):
            return value
        deps: list[int] = []
        for dep in deps_values:
            deps.extend(self._collect_origins(dep))
        if deps:
            existing = self.expr_deps.get(id(value), ())
            self.expr_deps[id(value)] = tuple(dict.fromkeys((*existing, *deps)))
            self._origin_keepalive.append(value)
        return value

    def _register_origins(self, value: Any, record_id: int) -> None:
        if isinstance(value, (AbsTensor, AbsInt, AbsBool)):
            self.value_origins[id(value)] = record_id
            self._origin_keepalive.append(value)
        elif isinstance(value, AbsTuple):
            for item in value.items:
                self._register_origins(item, record_id)
        elif isinstance(value, (list, tuple)):
            for item in value:
                self._register_origins(item, record_id)

    def _as_dim(self, value: Any) -> Dim | None:
        if isinstance(value, AbsInt):
            return value.value
        if isinstance(value, Poly):
            return value
        if isinstance(value, bool):
            return Poly.const(self.nvars, int(value))
        if isinstance(value, int):
            return Poly.const(self.nvars, value)
        if isinstance(value, float) and value.is_integer():
            return Poly.const(self.nvars, int(value))
        return None

    def _int_value(self, value: Any) -> int | None:
        if isinstance(value, AbsInt):
            value = value.value
        if isinstance(value, Poly) and value.is_const():
            return value.const_value()
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, int):
            return value
        return None

    def _feasible(self, pc: list[Any]) -> bool:
        sat, _ = check_constraints(pc, self.nvars)
        return sat is not False

    # ---------- 参数绑定 ----------

    def bind_params(self, fdef: ast.FunctionDef, state: _State) -> None:
        args = fdef.args.args
        if not args:
            raise UnsupportedError("forward 缺少参数")
        self_name = args[0].arg
        state.env[self_name] = self.model
        params = args[1:]
        inputs = list(self.spec.inputs)
        if len(inputs) > len(params):
            raise UnsupportedError("输入规格数量与 forward 参数数量不匹配")

        defaults: dict[str, ast.expr] = {}
        if fdef.args.defaults:
            for a, d in zip(params[-len(fdef.args.defaults) :], fdef.args.defaults, strict=True):
                defaults[a.arg] = d
        for a, kw_default in zip(fdef.args.kwonlyargs, fdef.args.kw_defaults, strict=True):
            if kw_default is not None:
                state.env[a.arg] = self.eval_expr(kw_default, state)
            else:
                raise UnsupportedError(f"缺少关键字参数 {a.arg} 的形状规格")

        names: list[str] = []
        for i, a in enumerate(params):
            names.append(a.arg)
            if i < len(inputs):
                state.env[a.arg] = inputs[i]
            elif a.arg in defaults:
                state.env[a.arg] = self.eval_expr(defaults[a.arg], state)
            else:
                raise UnsupportedError(f"缺少输入 {a.arg} 的形状规格")
        self.input_names = tuple(names[: len(inputs)])

    def _bind_call_args(
        self,
        fdef: ast.FunctionDef,
        state: _State,
        self_obj: Any,
        args: list[Any],
        kwargs: dict[str, Any],
        label: str,
    ) -> None:
        fargs = fdef.args
        if fargs.vararg is not None or fargs.kwarg is not None:
            raise UnsupportedError(f"{label} 不支持 *args/**kwargs")
        params = [*fargs.posonlyargs, *fargs.args]
        if not params:
            raise UnsupportedError(f"{label} 缺少 self 参数")
        posonly_names = {param.arg for param in fargs.posonlyargs}
        state.env = {params[0].arg: self_obj}
        positional_params = params[1:]
        if len(args) > len(positional_params):
            raise UnsupportedError(f"{label} 传入参数过多")
        for param, value in zip(positional_params, args, strict=False):
            state.env[param.arg] = value
        remaining = dict(kwargs)
        default_map: dict[str, ast.expr] = {}
        if fargs.defaults:
            for param, default in zip(
                positional_params[-len(fargs.defaults) :],
                fargs.defaults,
                strict=True,
            ):
                default_map[param.arg] = default
        for param in positional_params:
            if param.arg in state.env:
                if param.arg in remaining:
                    raise UnsupportedError(f"{label} 参数 {param.arg} 重复传入")
                continue
            if param.arg in remaining:
                if param.arg in posonly_names:
                    raise UnsupportedError(f"{label} 位置参数 {param.arg} 不能按关键字传入")
                state.env[param.arg] = remaining.pop(param.arg)
                continue
            if param.arg in default_map:
                state.env[param.arg] = self.eval_expr(default_map[param.arg], state)
                continue
            raise UnsupportedError(f"{label} 缺少参数 {param.arg}")
        for param, kw_default in zip(fargs.kwonlyargs, fargs.kw_defaults, strict=True):
            if param.arg in remaining:
                state.env[param.arg] = remaining.pop(param.arg)
                continue
            if kw_default is not None:
                state.env[param.arg] = self.eval_expr(kw_default, state)
                continue
            raise UnsupportedError(f"{label} 缺少关键字参数 {param.arg}")
        if remaining:
            unknown = next(iter(remaining))
            raise UnsupportedError(f"{label} 不支持参数 {unknown}")

    def _execute_callable(
        self,
        func: Any,
        self_obj: nn.Module,
        args: list[Any],
        kwargs: dict[str, Any],
        state: _State,
        *,
        label: str,
    ) -> Any:
        """受限内联：内联直线代码的自定义模块/辅助方法。"""
        fdef, globals_ = _get_callable_ast(func, label)
        if not _is_straight_line_function(fdef):
            raise UnsupportedError(f"{label} 含分支/循环或不是单 return，受限内联暂不支持")
        function = getattr(func, "__func__", func)
        key = (id(function), id(self_obj))
        if key in self.call_stack:
            raise UnsupportedError(f"{label} 递归调用暂不支持")
        if len(self.call_stack) >= self.max_inlining_depth:
            raise UnsupportedError("自定义模块/辅助方法内联层级过深")
        base_path = self.module_paths.get(id(self_obj))
        if base_path is None:
            raise UnsupportedError("无法定位内联模块的模块路径")
        sub_paths: dict[int, str] = {}
        for name, module in self_obj.named_modules():
            if name:
                sub_paths[id(module)] = f"{base_path}.{name}" if base_path else name
            else:
                sub_paths[id(module)] = base_path
        old_model = self.model
        old_paths = self.module_paths
        old_globals = self.globals
        old_site = self.current_site
        old_env = state.env
        old_returned = state.returned
        old_output = state.output
        old_control = state.control
        self.call_stack.append(key)
        self.inlining_depth += 1
        self.model = self_obj
        self.module_paths = {**self.module_paths, **sub_paths}
        self.globals = globals_
        try:
            self._bind_call_args(fdef, state, self_obj, args, kwargs, label)
            states = self.exec_stmts(fdef.body, state)
            if len(states) != 1:
                raise UnsupportedError(f"{label} 展开后产生多条路径，受限内联暂不支持")
            result_state = states[0]
            if not result_state.returned:
                raise UnsupportedError(f"{label} 没有 return，受限内联暂不支持")
            return result_state.output
        finally:
            self.call_stack.pop()
            self.inlining_depth -= 1
            self.model = old_model
            self.module_paths = old_paths
            self.globals = old_globals
            self.current_site = old_site
            state.env = old_env
            state.returned = old_returned
            state.output = old_output
            state.control = old_control

    # ---------- 语句执行 ----------

    def exec_stmts(self, stmts: list[ast.stmt], state: _State) -> list[_State]:
        states = [state]
        for stmt in stmts:
            next_states: list[_State] = []
            for s in states:
                if s.returned or s.control is not None:
                    next_states.append(s)
                else:
                    next_states.extend(self.exec_stmt(stmt, s))
            states = next_states
            if len(states) > self.max_states:
                raise UnsupportedError("路径数超过上限")
        return states

    def exec_stmt(self, stmt: ast.stmt, state: _State) -> list[_State]:
        if isinstance(stmt, ast.Pass):
            return [state]
        if isinstance(stmt, ast.Expr):
            self.eval_expr(stmt.value, state)
            return [state]
        if isinstance(stmt, ast.Assign):
            value = self.eval_expr(stmt.value, state)
            for target in stmt.targets:
                self.bind_target(target, value, state)
            return [state]
        if isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                self.bind_target(stmt.target, self.eval_expr(stmt.value, state), state)
            return [state]
        if isinstance(stmt, ast.AugAssign):
            cur = self.eval_expr(stmt.target, state)
            val = self.eval_expr(stmt.value, state)
            result = self.eval_binop_values(stmt.op, cur, val, state)
            self.bind_target(stmt.target, result, state)
            return [state]
        if isinstance(stmt, ast.Return):
            value = self.eval_expr(stmt.value, state) if stmt.value is not None else None
            state.returned = True
            state.output = value
            return [state]
        if isinstance(stmt, ast.Assert):
            test = self.eval_expr(stmt.test, state)
            if isinstance(test, AbsBool) and test.constraint is not None:
                state.pre.append(test.constraint)
            elif isinstance(test, (bool, int)):
                if not test:
                    state.pre.append(("false",))
            else:
                raise UnsupportedError("不支持的 assert 条件")
            return [state]
        if isinstance(stmt, ast.If):
            return self.exec_if(stmt, state)
        if isinstance(stmt, ast.For):
            return self.exec_for(stmt, state)
        if isinstance(stmt, ast.While):
            return self.exec_while(stmt, state)
        if isinstance(stmt, ast.Break):
            state.control = "break"
            return [state]
        if isinstance(stmt, ast.Continue):
            state.control = "continue"
            return [state]
        if isinstance(stmt, ast.With):
            return self.exec_stmts(stmt.body, state)
        if isinstance(stmt, ast.Raise):
            state.pre.append(("false",))
            state.returned = True
            state.output = None
            return [state]
        raise UnsupportedError(f"不支持的语句: {type(stmt).__name__}")

    def bind_target(self, target: ast.expr, value: Any, state: _State) -> None:
        if isinstance(target, ast.Name):
            state.env[target.id] = value
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(value, AbsTuple):
                vals = list(value.items)
            elif isinstance(value, (tuple, list)):
                vals = list(value)
            else:
                raise UnsupportedError("解包目标不支持的值")
            if len(vals) != len(target.elts):
                raise UnsupportedError("解包长度不一致")
            for t, v in zip(target.elts, vals, strict=True):
                self.bind_target(t, v, state)
            return
        raise UnsupportedError(f"不支持的赋值目标: {type(target).__name__}")

    def _combine_compare_results(self, results: list[Any]) -> Any:
        if all(isinstance(r, bool) for r in results):
            return all(results)
        if all(
            isinstance(r, bool) or (isinstance(r, AbsBool) and r.constraint is not None)
            for r in results
        ):
            cs = [r for r in results if isinstance(r, bool)]
            if any(r is False for r in cs):
                return False
            cps = [r.constraint for r in results if isinstance(r, AbsBool)]
            c = _and_list(cps)
            return AbsBool(c) if c is not None else True
        if len(results) == 1:
            return results[0]
        raise UnsupportedError("链式比较暂不支持")

    def _eval_condition(self, node: ast.expr, state: _State) -> tuple[Any, tuple[int, ...]]:
        if isinstance(node, ast.Compare):
            left = self.eval_expr(node.left, state)
            deps: list[int] = list(self._collect_origins(left))
            results: list[Any] = []
            prev = left
            for op, comparator in zip(node.ops, node.comparators, strict=True):
                right = self.eval_expr(comparator, state)
                deps.extend(self._collect_origins(right))
                results.append(self.compare_pair(op, prev, right, state))
                prev = right
            return self._combine_compare_results(results), tuple(dict.fromkeys(deps))
        if isinstance(node, ast.BoolOp):
            is_and = isinstance(node.op, ast.And)
            constraints: list[Any] = []
            deps_acc: list[int] = []
            for value_node in node.values:
                value, value_deps = self._eval_condition(value_node, state)
                deps_acc.extend(value_deps)
                if isinstance(value, bool):
                    if is_and and not value:
                        return False, tuple(dict.fromkeys(deps_acc))
                    if not is_and and value:
                        return True, tuple(dict.fromkeys(deps_acc))
                    continue
                if isinstance(value, AbsBool) and value.constraint is not None:
                    constraints.append(value.constraint)
                    continue
                raise UnsupportedError("布尔运算的操作数不是形状约束")
            if constraints:
                c = _and_list(constraints) if is_and else _or_list(constraints)
                if c is None:
                    raise UnsupportedError("空布尔表达式")
                return AbsBool(c), tuple(dict.fromkeys(deps_acc))
            return bool(is_and), tuple(dict.fromkeys(deps_acc))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            value, not_deps = self._eval_condition(node.operand, state)
            if isinstance(value, bool):
                return not value, not_deps
            if isinstance(value, AbsBool) and value.constraint is not None:
                return AbsBool(_negate(value.constraint)), not_deps
            raise UnsupportedError("not 作用在非布尔值上")
        value = self.eval_expr(node, state)
        return value, tuple(dict.fromkeys(self._collect_origins(value)))

    def exec_if(self, stmt: ast.If, state: _State) -> list[_State]:
        test, deps = self._eval_condition(stmt.test, state)
        if isinstance(test, AbsBool):
            c = test.constraint
            if c is None:
                raise UnsupportedError("未知条件")
            true_s = state.clone()
            true_s.pc.append(c)
            true_s.control_origins.append(
                ControlOrigin(
                    "if",
                    stmt.lineno,
                    stmt.col_offset,
                    "then",
                    deps,
                    self.inlining_depth > 0,
                )
            )
            false_s = state.clone()
            false_s.pc.append(_negate(c))
            false_s.control_origins.append(
                ControlOrigin(
                    "if",
                    stmt.lineno,
                    stmt.col_offset,
                    "else",
                    deps,
                    self.inlining_depth > 0,
                )
            )
            out: list[_State] = []
            if self._feasible(true_s.pc):
                out.extend(self.exec_stmts(stmt.body, true_s))
            if self._feasible(false_s.pc):
                out.extend(self.exec_stmts(stmt.orelse, false_s))
            return out
        if isinstance(test, (bool, int)):
            branch = stmt.body if bool(test) else stmt.orelse
            state.control_origins.append(
                ControlOrigin(
                    "if",
                    stmt.lineno,
                    stmt.col_offset,
                    "then" if bool(test) else "else",
                    deps,
                    self.inlining_depth > 0,
                )
            )
            return self.exec_stmts(branch, state)
        raise UnsupportedError("if 条件不是形状/布尔值")

    def exec_for(self, stmt: ast.For, state: _State) -> list[_State]:
        iterable = self.eval_expr(stmt.iter, state)
        if isinstance(iterable, (AbsTensor, AbsInt, AbsBool, Poly)) or iterable is TOP:
            raise UnsupportedError("动态循环暂不支持（iter 是符号值）")
        try:
            items = list(iterable)
        except TypeError as exc:
            raise UnsupportedError("不支持的 for iterable") from exc

        states = [state]
        done: list[_State] = []
        for iteration, item in enumerate(items):
            next_states: list[_State] = []
            for s in states:
                if s.returned:
                    done.append(s)
                    continue
                if s.control == "break":
                    s.control = None
                    done.append(s)
                    continue
                if s.control == "continue":
                    s.control = None
                ns = s.clone()
                self.bind_target(stmt.target, item, ns)
                loop_context = LoopContext("for", stmt.lineno, stmt.col_offset, iteration)
                ns.loop_stack.append(loop_context)
                body_states = self.exec_stmts(stmt.body, ns)
                for b in body_states:
                    if b.loop_stack and b.loop_stack[-1] == loop_context:
                        b.loop_stack.pop()
                    if b.control == "break":
                        b.control = None
                        done.append(b)
                    elif b.control == "continue":
                        b.control = None
                        next_states.append(b)
                    else:
                        next_states.append(b)
            states = next_states
            if not states:
                break
            if len(states) + len(done) > self.max_states:
                raise UnsupportedError("路径数超过上限")
        return states + done

    def exec_while(self, stmt: ast.While, state: _State) -> list[_State]:
        states = [state]
        done: list[_State] = []
        iters = 0
        while states:
            iters += 1
            if iters > self.max_while_iters:
                raise UnsupportedError("while 循环超过展开上限")
            next_states: list[_State] = []
            for s in states:
                if s.returned:
                    done.append(s)
                    continue
                test, deps = self._eval_condition(stmt.test, s)
                if isinstance(test, AbsBool):
                    raise UnsupportedError("符号 while 循环暂不支持")
                if not bool(test):
                    done.append(s)
                    continue
                body_s = s.clone()
                loop_context = LoopContext("while", stmt.lineno, stmt.col_offset, iters - 1)
                while_origin = ControlOrigin(
                    "while",
                    stmt.lineno,
                    stmt.col_offset,
                    "true",
                    deps,
                    self.inlining_depth > 0,
                )
                body_s.loop_stack.append(loop_context)
                body_s.control_origins.append(while_origin)
                body_states = self.exec_stmts(stmt.body, body_s)
                for b in body_states:
                    if b.loop_stack and b.loop_stack[-1] == loop_context:
                        b.loop_stack.pop()
                    if while_origin in b.control_origins:
                        b.control_origins.remove(while_origin)
                    if b.control == "break":
                        b.control = None
                        done.append(b)
                    elif b.control == "continue":
                        b.control = None
                        next_states.append(b)
                    else:
                        next_states.append(b)
            states = next_states
            if len(states) + len(done) > self.max_states:
                raise UnsupportedError("路径数超过上限")
        return done

    # ---------- 表达式执行 ----------

    def eval_expr(self, node: ast.expr, state: _State) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in state.env:
                return state.env[node.id]
            if node.id in self.globals:
                return self._to_abs(self.globals[node.id])
            if hasattr(builtins, node.id):
                return getattr(builtins, node.id)
            raise UnsupportedError(f"未知变量 {node.id}")
        if isinstance(node, ast.Attribute):
            base = self.eval_expr(node.value, state)
            return self.get_attr(base, node.attr)
        if isinstance(node, ast.BinOp):
            left = self.eval_expr(node.left, state)
            right = self.eval_expr(node.right, state)
            return self.eval_binop_values(node.op, left, right, state)
        if isinstance(node, ast.UnaryOp):
            return self.eval_unary(node, state)
        if isinstance(node, ast.BoolOp):
            return self.eval_boolop(node, state)
        if isinstance(node, ast.Compare):
            return self.eval_compare(node, state)
        if isinstance(node, ast.Call):
            return self.eval_call(node, state)
        if isinstance(node, ast.Subscript):
            return self.eval_subscript(node, state)
        if isinstance(node, ast.Tuple):
            return tuple(self.eval_expr(e, state) for e in node.elts)
        if isinstance(node, ast.List):
            return [self.eval_expr(e, state) for e in node.elts]
        if isinstance(node, ast.Dict):
            return {
                self.eval_expr(k, state): self.eval_expr(v, state)
                for k, v in zip(node.keys, node.values, strict=True)
                if k is not None
            }
        if isinstance(node, ast.Slice):
            return self.eval_slice(node, state)
        if isinstance(node, ast.IfExp):
            test = self.eval_expr(node.test, state)
            if isinstance(test, AbsBool):
                raise UnsupportedError("条件表达式暂不支持")
            return self.eval_expr(node.body if test else node.orelse, state)
        if isinstance(node, ast.Starred):
            raise UnsupportedError("不支持 *args")
        raise UnsupportedError(f"不支持的表达式: {type(node).__name__}")

    def get_attr(self, base: Any, attr: str) -> Any:
        if isinstance(base, nn.Module):
            try:
                value = getattr(base, attr)
            except AttributeError as exc:
                raise UnsupportedError(f"模块没有属性 {attr}") from exc
            return self._to_abs(value)
        if isinstance(base, AbsTensor):
            if attr == "shape":
                items = tuple(AbsInt(d) for d in base.shape)
                for item in items:
                    self._with_expr_deps(item, base)
                return self._with_expr_deps(AbsTuple(items), base)
            if attr == "ndim":
                return self._with_expr_deps(AbsInt(Poly.const(self.nvars, base.rank)), base)
            if attr == "T":
                return self._with_expr_deps(
                    AbsTensor(tuple(reversed(base.shape)), base.dtype, base.device),
                    base,
                )
            if attr == "mT":
                if base.rank < 2:
                    return TOP
                sh = list(base.shape)
                sh[-1], sh[-2] = sh[-2], sh[-1]
                return self._with_expr_deps(AbsTensor(tuple(sh), base.dtype, base.device), base)
            if attr in ("dtype", "device", "is_cuda"):
                return getattr(base, attr)
            if attr == "real":
                return base
            raise UnsupportedError(f"张量不支持属性 {attr}")
        if isinstance(base, AbsTuple):
            if attr == "values" and base.items:
                return self._with_expr_deps(base.items[0], base)
            if attr == "indices" and len(base.items) > 1:
                return self._with_expr_deps(base.items[1], base)
            raise UnsupportedError(f"元组不支持属性 {attr}")
        if isinstance(base, AbsInt):
            if attr == "item":
                return base
            raise UnsupportedError(f"维度值不支持属性 {attr}")
        try:
            value = getattr(base, attr)
        except AttributeError as exc:
            raise UnsupportedError(f"对象没有属性 {attr}") from exc
        return self._to_abs(value)

    def eval_slice(self, node: ast.Slice, state: _State) -> slice:
        def one(x: ast.expr | None) -> int | None:
            if x is None:
                return None
            v = self.eval_expr(x, state)
            iv = self._int_value(v)
            if iv is None:
                raise UnsupportedError("符号切片暂不支持")
            return iv

        return slice(one(node.lower), one(node.upper), one(node.step))

    def eval_subscript(self, node: ast.Subscript, state: _State) -> Any:
        base = self.eval_expr(node.value, state)
        idx = self.eval_expr(node.slice, state)
        if isinstance(base, (AbsTensor, AbsTuple)):
            previous = self.current_site
            self.current_site = node
            try:
                return self.call_op("getitem", [base, idx], {}, state)
            finally:
                self.current_site = previous
        try:
            result = base[idx]
        except Exception as exc:
            raise UnsupportedError("下标运算暂不支持") from exc
        return self._to_abs(result)

    def eval_unary(self, node: ast.UnaryOp, state: _State) -> Any:
        value = self.eval_expr(node.operand, state)
        if isinstance(node.op, ast.Not):
            if isinstance(value, bool):
                return not value
            if isinstance(value, AbsBool) and value.constraint is not None:
                return self._with_expr_deps(AbsBool(_negate(value.constraint)), value)
            raise UnsupportedError("not 作用在非布尔值上")
        if isinstance(node.op, ast.USub):
            if isinstance(value, AbsTensor):
                return self.call_op("neg", [value], {}, state)
            if isinstance(value, (int, float)):
                return -value
            dim = self._as_dim(value)
            if dim is not None:
                if isinstance(dim, Poly):
                    return self._with_expr_deps(AbsInt(-dim), value)
                return self._with_expr_deps(AbsInt(TOP), value)
            raise UnsupportedError("一元负号不支持")
        if isinstance(node.op, ast.UAdd):
            return value
        raise UnsupportedError("不支持的一元运算")

    def eval_binop_values(self, op: ast.operator, left: Any, right: Any, state: _State) -> Any:
        if isinstance(left, AbsTensor) or isinstance(right, AbsTensor):
            mapping: dict[type[ast.operator], str] = {
                ast.Add: "add",
                ast.Sub: "sub",
                ast.Mult: "mul",
                ast.Div: "div",
                ast.MatMult: "matmul",
                ast.Pow: "pow",
            }
            name = mapping.get(type(op))
            if name is None:
                raise UnsupportedError("不支持的张量运算")
            return self.call_op(name, [left, right], {}, state)

        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            if isinstance(op, ast.Add):
                return left + right
            if isinstance(op, ast.Sub):
                return left - right
            if isinstance(op, ast.Mult):
                return left * right
            if isinstance(op, ast.Div):
                return left / right
            if isinstance(op, ast.FloorDiv):
                return left // right
            if isinstance(op, ast.Mod):
                return left % right
            if isinstance(op, ast.Pow):
                return left**right

        a = self._as_dim(left)
        b = self._as_dim(right)
        if a is None or b is None:
            raise UnsupportedError("不支持的二元运算")
        if isinstance(op, ast.Add):
            return self._with_expr_deps(AbsInt(dim_add(a, b)), left, right)
        if isinstance(op, ast.Sub):
            if isinstance(a, Poly) and isinstance(b, Poly):
                result = a - b
                return self._with_expr_deps(AbsInt(result), left, right)
            return self._with_expr_deps(AbsInt(TOP), left, right)
        if isinstance(op, ast.Mult):
            return self._with_expr_deps(AbsInt(dim_mul(a, b)), left, right)
        if isinstance(op, ast.FloorDiv):
            ai = self._int_value(a)
            bi = self._int_value(b)
            if ai is not None and bi is not None and bi != 0:
                return self._with_expr_deps(AbsInt(Poly.const(self.nvars, ai // bi)), left, right)
            return self._with_expr_deps(AbsInt(TOP), left, right)
        if isinstance(op, ast.Mod):
            ai = self._int_value(a)
            bi = self._int_value(b)
            if ai is not None and bi is not None and bi != 0:
                return self._with_expr_deps(AbsInt(Poly.const(self.nvars, ai % bi)), left, right)
            return self._with_expr_deps(AbsInt(TOP), left, right)
        if isinstance(op, ast.Pow):
            ai = self._int_value(a)
            bi = self._int_value(b)
            if ai is not None and bi is not None:
                return self._with_expr_deps(AbsInt(Poly.const(self.nvars, ai**bi)), left, right)
            return self._with_expr_deps(AbsInt(TOP), left, right)
        if isinstance(op, ast.Div):
            return self._with_expr_deps(AbsInt(TOP), left, right)
        raise UnsupportedError("不支持的维度运算")

    def eval_boolop(self, node: ast.BoolOp, state: _State) -> Any:
        is_and = isinstance(node.op, ast.And)
        constraints: list[Any] = []
        for value_node in node.values:
            value = self.eval_expr(value_node, state)
            if isinstance(value, bool):
                if is_and and not value:
                    return False
                if not is_and and value:
                    return True
                continue
            if isinstance(value, AbsBool) and value.constraint is not None:
                constraints.append(value.constraint)
                continue
            raise UnsupportedError("布尔运算的操作数不是形状约束")
        if constraints:
            c = _and_list(constraints) if is_and else _or_list(constraints)
            if c is None:
                raise UnsupportedError("空布尔表达式")
            return AbsBool(c)
        return bool(is_and)

    def eval_compare(self, node: ast.Compare, state: _State) -> Any:
        left = self.eval_expr(node.left, state)
        results: list[Any] = []
        prev = left
        for op, comp in zip(node.ops, node.comparators, strict=True):
            right = self.eval_expr(comp, state)
            results.append(self.compare_pair(op, prev, right, state))
            prev = right
        if all(isinstance(r, bool) for r in results):
            return all(results)
        if all(
            isinstance(r, bool) or (isinstance(r, AbsBool) and r.constraint is not None)
            for r in results
        ):
            cs = [r for r in results if isinstance(r, bool)]
            if any(r is False for r in cs):
                return False
            cps = [r.constraint for r in results if isinstance(r, AbsBool)]
            c = _and_list(cps)
            return AbsBool(c) if c is not None else True
        if len(results) == 1:
            return results[0]
        raise UnsupportedError("链式比较暂不支持")

    def compare_pair(self, op: ast.cmpop, left: Any, right: Any, state: _State) -> Any:
        if isinstance(op, (ast.Is, ast.IsNot)):
            is_none_check = left is None or right is None
            is_tensor_check = isinstance(
                left, (AbsTensor, AbsInt, AbsBool, AbsTuple)
            ) or isinstance(right, (AbsTensor, AbsInt, AbsBool, AbsTuple))
            if is_none_check or is_tensor_check:
                res = left is right
                if isinstance(left, (AbsTensor, AbsInt, AbsBool, AbsTuple)) and right is None:
                    res = False
                if isinstance(right, (AbsTensor, AbsInt, AbsBool, AbsTuple)) and left is None:
                    res = False
                return res if isinstance(op, ast.Is) else not res
            return (left is right) if isinstance(op, ast.Is) else (left is not right)

        if isinstance(left, AbsTensor) or isinstance(right, AbsTensor):
            mapping: dict[type[ast.cmpop], str] = {
                ast.Eq: "eq",
                ast.NotEq: "ne",
                ast.Lt: "lt",
                ast.LtE: "le",
                ast.Gt: "gt",
                ast.GtE: "ge",
            }
            name = mapping.get(type(op))
            if name is None:
                raise UnsupportedError("不支持的张量比较")
            return self.call_op(name, [left, right], {}, state)

        a = self._as_dim(left)
        b = self._as_dim(right)
        if a is None or b is None:
            if isinstance(op, ast.Eq):
                return left == right
            if isinstance(op, ast.NotEq):
                return left != right
            if isinstance(op, ast.Lt):
                return left < right
            if isinstance(op, ast.LtE):
                return left <= right
            if isinstance(op, ast.Gt):
                return left > right
            if isinstance(op, ast.GtE):
                return left >= right
            raise UnsupportedError("不支持的比较")

        ai = self._int_value(a)
        bi = self._int_value(b)
        if ai is not None and bi is not None:
            return {
                ast.Eq: ai == bi,
                ast.NotEq: ai != bi,
                ast.Lt: ai < bi,
                ast.LtE: ai <= bi,
                ast.Gt: ai > bi,
                ast.GtE: ai >= bi,
            }[type(op)]

        mapping = {
            ast.Eq: "eq",
            ast.NotEq: "ne",
            ast.Lt: "lt",
            ast.LtE: "le",
            ast.Gt: "gt",
            ast.GtE: "ge",
        }
        name = mapping.get(type(op))
        if name is None:
            raise UnsupportedError("不支持的维度比较")
        return self._with_expr_deps(AbsBool((name, a, b)), left, right)

    def eval_call(self, node: ast.Call, state: _State) -> Any:
        args: list[Any] = []
        for a in node.args:
            if isinstance(a, ast.Starred):
                raise UnsupportedError("不支持 *args")
            args.append(self.eval_expr(a, state))
        kwargs: dict[str, Any] = {}
        for kw in node.keywords:
            if kw.arg is None:
                raise UnsupportedError("不支持 **kwargs")
            kwargs[kw.arg] = self.eval_expr(kw.value, state)

        func_node = node.func
        prev_site = self.current_site
        self.current_site = node
        try:
            if isinstance(func_node, ast.Attribute):
                base = self.eval_expr(func_node.value, state)
                return self.call_attr(base, func_node.attr, args, kwargs, state)
            func = self.eval_expr(func_node, state)
            return self.call_callable(func, args, kwargs, state)
        finally:
            self.current_site = prev_site

    def call_attr(
        self, base: Any, attr: str, args: list[Any], kwargs: dict[str, Any], state: _State
    ) -> Any:
        if isinstance(base, nn.Module):
            target = getattr(base, attr, None)
            if isinstance(target, nn.Module):
                return self.call_module(target, args, kwargs, state)
            if inspect.ismethod(target) and _is_user_method(target):
                return self._execute_callable(
                    target,
                    base,
                    args,
                    kwargs,
                    state,
                    label=f"{type(base).__name__}.{attr}",
                )
            raise UnsupportedError(f"不支持的模块方法调用: {type(base).__name__}.{attr}")
        if isinstance(base, AbsTensor):
            return self.call_op(attr, [base, *args], kwargs, state)
        if isinstance(base, (AbsTuple, AbsBool)):
            raise UnsupportedError(f"不支持的调用: {attr}")
        target = getattr(base, attr, None)
        if callable(target):
            name = getattr(target, "__name__", attr)
            if name in TRANSFER or attr in TRANSFER or name in OP_ALIASES:
                return self.call_op(attr, args, kwargs, state)
            if attr in ("_assert",):
                return self.call_op("_assert", args, kwargs, state)
            return self.call_callable(target, args, kwargs, state)
        raise UnsupportedError(f"不支持的属性调用: {attr}")

    def call_callable(
        self, func: Any, args: list[Any], kwargs: dict[str, Any], state: _State
    ) -> Any:
        if isinstance(func, nn.Module):
            return self.call_module(func, args, kwargs, state)
        owner = getattr(func, "__self__", None)
        if inspect.ismethod(func) and isinstance(owner, nn.Module) and _is_user_method(func):
            return self._execute_callable(
                func,
                owner,
                args,
                kwargs,
                state,
                label=f"{type(owner).__name__}.{getattr(func, '__name__', 'method')}",
            )
        name = getattr(func, "__name__", None)
        if name == "range":
            ints = [self._int_value(a) for a in args]
            if any(i is None for i in ints):
                raise UnsupportedError("动态循环暂不支持（range 参数是符号值）")
            return range(*[i for i in ints if i is not None])
        if name in ("enumerate", "zip"):
            vals = [
                list(a) if not isinstance(a, (AbsTensor, AbsInt, AbsBool, Poly)) else None
                for a in args
            ]
            if any(v is None for v in vals):
                raise UnsupportedError("动态循环暂不支持")
            return getattr(builtins, name)(*vals)
        if name == "len":
            if not args:
                raise UnsupportedError("len 缺少参数")
            v = args[0]
            if isinstance(v, AbsTensor):
                return AbsInt(v.shape[0]) if v.rank else 0
            if isinstance(v, AbsTuple):
                return len(v.items)
            return len(v)
        if name == "print":
            return None
        if name == "getattr":
            if len(args) < 2:
                raise UnsupportedError("getattr 缺少参数")
            return self.get_attr(args[0], args[1])
        if name == "isinstance":
            if len(args) < 2:
                raise UnsupportedError("isinstance 缺少参数")
            if isinstance(args[0], AbsTensor) and args[1] is torch.Tensor:
                return True
            return isinstance(args[0], args[1])
        if name in ("int", "float", "bool", "tuple", "list", "str"):
            if all(not isinstance(a, (AbsTensor, AbsInt, AbsBool, Poly)) for a in args):
                return getattr(builtins, name)(*args)
            if name == "int" and args:
                iv = self._int_value(args[0])
                return iv if iv is not None else args[0]
            raise UnsupportedError(f"{name} 作用在符号值上")
        if name in TRANSFER or name in OP_ALIASES:
            return self.call_op(name, args, kwargs, state)
        if name == "float32" or name == "float16":
            return getattr(torch, name) if hasattr(torch, name) else None
        if name in ("zeros", "ones", "randn", "empty", "full"):
            return self.make_tensor(name, args, kwargs)
        if name in ("zeros_like", "ones_like", "randn_like"):
            if args and isinstance(args[0], AbsTensor):
                return AbsTensor(args[0].shape, args[0].dtype, args[0].device)
            return TOP
        if callable(func):
            raise UnsupportedError(f"不支持的函数调用: {name}")
        raise UnsupportedError("调用的对象不可调用")

    def make_tensor(self, name: str, args: list[Any], kwargs: dict[str, Any]) -> Any:
        dims: list[Dim] = []
        if args and isinstance(args[0], (list, tuple)):
            raw = list(args[0])
        elif args:
            raw = list(args)
        else:
            raw = list(kwargs.get("size", []))
        for a in raw:
            d = self._as_dim(a)
            if d is None:
                return TOP
            dims.append(d)
        return AbsTensor(tuple(dims))

    def call_module(
        self, module: nn.Module, args: list[Any], kwargs: dict[str, Any], state: _State
    ) -> Any:
        cls = type(module).__name__
        if cls in MODULE_OPS:
            op = MODULE_OPS[cls]
            return self.call_op(op, args, kwargs, state, module=module)
        if _is_user_forward(module):
            try:
                fdef, _ = _get_callable_ast(module.forward, f"{cls}.forward")
            except UnsupportedError:
                fdef = None
            if fdef is not None and _is_straight_line_function(fdef):
                return self._execute_callable(
                    module.forward,
                    module,
                    args,
                    kwargs,
                    state,
                    label=f"{cls}.forward",
                )
        op = MODULE_OPS.get(cls, cls)
        return self.call_op(op, args, kwargs, state, module=module)

    def call_op(
        self,
        op_name: str,
        args: list[Any],
        kwargs: dict[str, Any],
        state: _State,
        module: Any = None,
    ) -> Any:
        name = OP_ALIASES.get(op_name, op_name)
        if name not in TRANSFER and name.endswith("_"):
            base = OP_ALIASES.get(name[:-1], name[:-1])
            if base in TRANSFER:
                name = base
        ins = collect_tensors(args)
        if name not in TRANSFER:
            state.unknown.append(op_name)
            self._record_call(state, name, module, args, ins, TOP, [], [], True)
            return TOP

        node = SimpleNamespace(
            name=f"ast_{name}_{len(state.pre)}_{len(state.unknown)}",
            target=name,
            all_input_nodes=(),
        )
        ctx = _CallCtx(spec=self.spec, node=node, module=module)
        fn = transfer_for(name)
        try:
            outs = fn(ins, tuple(args), kwargs, ctx)
        except NotImplementedError:
            state.unknown.append(op_name)
            self._record_call(state, name, module, args, ins, TOP, [], [], True)
            return TOP

        errors = [e.constraint for e in ctx.errors if e.constraint is not None]
        errors.extend(ctx.assumptions)
        hard = [e for e in ctx.errors if e.constraint is None]
        state.pre.extend(errors)
        if hard:
            state.hard.extend(hard)
            state.pre.append(("false",))
        if not outs:
            value: Any = TOP
        else:
            value = outs[0] if len(outs) == 1 else AbsTuple(tuple(outs))
        self._record_call(state, name, module, args, ins, value, errors, hard, False)
        return value

    def _record_call(
        self,
        state: _State,
        op: str,
        module: Any,
        args: list[Any],
        ins: list[Any],
        value: Any,
        errors: list[Any],
        hard: list[ShapeError],
        unknown: bool,
    ) -> None:
        site = self.current_site
        module_path = self.module_paths.get(id(module)) if module is not None else None
        deps = tuple(dict.fromkeys(self._collect_origins(args)))
        self._record_counter += 1
        record_id = self._record_counter
        state.records.append(
            CallRecord(
                op=op,
                module_path=module_path,
                module_type=type(module).__name__ if module is not None else None,
                input_shapes=tuple(t.shape for t in ins if isinstance(t, AbsTensor)),
                output_shape=value.shape if isinstance(value, AbsTensor) else None,
                errors=list(errors),
                hard_errors=list(hard),
                unknown=unknown,
                lineno=getattr(site, "lineno", None),
                col_offset=getattr(site, "col_offset", None),
                record_id=record_id,
                data_deps=deps,
                control_origins=tuple(state.control_origins),
                loop_stack=tuple(state.loop_stack),
                inlined=self.inlining_depth > 0,
            )
        )
        self._register_origins(value, record_id)

    # ---------- 收尾 ----------

    def finish(self, states: list[_State]) -> Contract:
        paths: list[PathContract] = []
        clauses: list[Any] = []
        hard_all: list[ShapeError] = []
        satisfiable: bool | None
        model: tuple[int, ...] | None
        for s in states:
            hard_all.extend(s.hard)
            path_output = s.output if s.returned else None
            sat_pc, _ = check_constraints(s.pc, self.nvars)
            if sat_pc is False:
                continue
            sat_pre, _ = check_constraints([*s.pc, *s.pre], self.nvars)
            pc_conj = _and_list(s.pc)
            pre_conj = _and_list(s.pre)
            if sat_pre is False:
                clause = _negate(pc_conj) if pc_conj is not None else ("false",)
                clauses.append(clause)
            elif pre_conj is not None:
                if pc_conj is None:
                    clauses.append(pre_conj)
                else:
                    clauses.append(("or", _negate(pc_conj), pre_conj))
            paths.append(
                PathContract(condition=list(s.pc), preconditions=list(s.pre), output=path_output)
            )

        clauses = _dedupe(clauses)
        if not paths:
            clauses = [("false",)]
            satisfiable, model = False, None
        else:
            satisfiable, model = check_constraints(clauses, self.nvars)

        example: tuple[tuple[int, ...], ...] | None = None
        if satisfiable and model is not None:
            shapes: list[tuple[int, ...]] = []
            ok = True
            for t in self.spec.inputs:
                dims: list[int] = []
                for d in t.shape:
                    if isinstance(d, Poly):
                        dims.append(d.evaluate(model))
                    else:
                        ok = False
                        break
                if not ok:
                    break
                shapes.append(tuple(dims))
            if ok:
                example = tuple(shapes)

        flat_pre: list[Any] = []
        flat_output: AbsVal = TOP
        if len(paths) == 1:
            flat_output = paths[0].output
            if not paths[0].condition:
                flat_pre = paths[0].preconditions
        else:
            flat_output = TOP

        return Contract(
            var_names=self.spec.var_names,
            inputs=self.spec.inputs,
            output=flat_output,
            preconditions=flat_pre,
            hard_errors=hard_all,
            satisfiable=satisfiable,
            example_inputs=example,
            input_names=self.input_names,
            paths=paths,
            clauses=clauses,
        )


def get_forward_ast(model: nn.Module) -> tuple[ast.FunctionDef, dict[str, Any]]:
    """返回 forward 的 AST 与全局命名空间（供修复阶段做源码变换）。"""
    return _get_forward(model)


@dataclass
class PathTrace:
    """一条最终路径的契约片段与执行轨迹。"""

    contract: PathContract
    records: list[CallRecord]
    output_deps: tuple[int, ...] = ()


def analyze_paths(
    model: nn.Module,
    spec: SymbolicSpec,
    *,
    fdef_override: ast.FunctionDef | None = None,
) -> tuple[Contract, list[PathTrace]]:
    """执行 AST 分析，返回契约以及每条可达路径的轨迹。"""
    original, globals_ = _get_forward(model)
    fdef = fdef_override if fdef_override is not None else original
    interp = _Interpreter(model, spec, globals_)
    initial = _State()
    interp.bind_params(fdef, initial)
    states = interp.exec_stmts(fdef.body, initial)
    contract = interp.finish(states)
    traces: list[PathTrace] = []
    for state in states:
        sat_pc, _ = check_constraints(state.pc, interp.nvars)
        if sat_pc is False:
            continue
        traces.append(
            PathTrace(
                contract=PathContract(
                    condition=list(state.pc),
                    preconditions=list(state.pre),
                    output=state.output if state.returned else None,
                ),
                records=list(state.records),
                output_deps=(
                    tuple(dict.fromkeys(interp._collect_origins(state.output)))
                    if state.returned and state.output is not None
                    else ()
                ),
            )
        )
    return contract, traces


def analyze_ast(
    model: nn.Module,
    spec: SymbolicSpec,
    *,
    fdef_override: ast.FunctionDef | None = None,
) -> tuple[Contract, list[CallRecord]]:
    """执行 AST 分析，同时返回算子调用轨迹。"""
    original, globals_ = _get_forward(model)
    fdef = fdef_override if fdef_override is not None else original
    interp = _Interpreter(model, spec, globals_)
    initial = _State()
    interp.bind_params(fdef, initial)
    states = interp.exec_stmts(fdef.body, initial)
    contract = interp.finish(states)
    records = [record for state in states for record in state.records]
    return contract, records


def infer_contract_ast(
    model: nn.Module,
    spec: SymbolicSpec,
    *,
    fdef_override: ast.FunctionDef | None = None,
) -> Contract:
    return analyze_ast(model, spec, fdef_override=fdef_override)[0]
