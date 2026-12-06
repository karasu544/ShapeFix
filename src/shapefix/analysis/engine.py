"""抽象解释引擎（W2 实现）。

流程
----
1. 从 placeholder 节点初始化抽象环境（由 ``frontend.lift`` 给出符号输入形状）；
2. 按 ``gm.graph.nodes`` 的拓扑序遍历；
3. 对每个节点解析 op 名、取转移函数、计算输出抽象值；
4. 转移函数在无法保证前置条件时通过 ``ctx.emit`` 收集 ``ShapeError``；
5. 返回 ``{节点名: 抽象值}`` 与错误列表。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch.fx import GraphModule, Node

import shapefix.analysis.ops  # noqa: F401  # 导入即注册全部转移函数
from shapefix.analysis.errors import ShapeError
from shapefix.analysis.registry import normalize_op_name, transfer_for
from shapefix.domain.concrete import format_dim
from shapefix.domain.poly import Poly
from shapefix.domain.value import TOP, AbsInt, AbsTensor, AbsTuple, AbsVal
from shapefix.frontend.lift import SymbolicSpec


@dataclass
class AnalyzeContext:
    gm: GraphModule
    spec: SymbolicSpec
    errors: list[ShapeError] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)
    node: Node | None = None
    module: Any = None  # call_module 时是子模块，否则 None

    @property
    def nvars(self) -> int:
        return self.spec.nvars

    def const(self, c: int) -> Poly:
        return Poly.const(self.nvars, c)

    def emit(self, error: ShapeError) -> None:
        self.errors.append(error)

    def attr_value(self, target: str) -> AbsTensor:
        t: torch.Tensor
        try:
            t = self.gm.get_parameter(target)
        except AttributeError:
            t = self.gm.get_buffer(target)
        return AbsTensor(
            shape=tuple(self.const(d) for d in t.shape),
            dtype=str(t.dtype),
            device=str(t.device),
        )


def resolve(value: Any, env: dict[str, AbsVal]) -> Any:
    """把 node.args / node.kwargs 里的 Node 换成抽象值，常量原样保留。"""
    if isinstance(value, Node):
        return env[value.name]
    if isinstance(value, tuple):
        return tuple(resolve(v, env) for v in value)
    if isinstance(value, list):
        return [resolve(v, env) for v in value]
    if isinstance(value, dict):
        return {k: resolve(v, env) for k, v in value.items()}
    return value


def collect_tensors(value: Any) -> list[AbsTensor]:
    """递归收集 args 里的 AbsTensor，保持出现顺序。"""
    if isinstance(value, AbsTensor):
        return [value]
    if isinstance(value, (tuple, list)):
        out: list[AbsTensor] = []
        for v in value:
            out.extend(collect_tensors(v))
        return out
    return []


def analyze_graph(
    gm: GraphModule, spec: SymbolicSpec
) -> tuple[dict[str, AbsVal], list[ShapeError]]:
    env: dict[str, AbsVal] = {}
    ctx = AnalyzeContext(gm=gm, spec=spec)
    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    if len(placeholders) != len(spec.inputs):
        raise ValueError(
            f"placeholder 数量 ({len(placeholders)}) 与输入规格数量 ({len(spec.inputs)}) 不一致"
        )
    for node, value in zip(placeholders, spec.inputs, strict=True):
        env[node.name] = value

    for node in gm.graph.nodes:
        if node.op in ("placeholder", "output"):
            continue

        ctx.node = node

        if node.op == "get_attr":
            env[node.name] = ctx.attr_value(node.target)
            continue

        op = normalize_op_name(node, gm)
        ctx.module = gm.get_submodule(node.target) if node.op == "call_module" else None

        try:
            fn = transfer_for(op)
        except KeyError:
            ctx.unknown.append(op)
            env[node.name] = TOP
            continue

        args = resolve(node.args, env)
        kwargs = resolve(node.kwargs, env)
        ins = collect_tensors(args)

        try:
            outs = fn(ins, args, kwargs, ctx)
        except NotImplementedError:
            # 已注册但还没实现的算子：降级为 ⊤，记录后继续
            ctx.unknown.append(op)
            env[node.name] = TOP
            continue

        env[node.name] = outs[0] if len(outs) == 1 else AbsTuple(tuple(outs))

    return env, ctx.errors


def run_analyze(target: str, input_shapes: list[str], as_json: bool) -> int:
    import importlib.util
    import json
    from pathlib import Path

    import torch
    from rich.console import Console
    from rich.table import Table

    from shapefix.frontend.lift import build_spec
    from shapefix.frontend.trace import trace_module

    console = Console()

    # 1. 参数检查
    if not input_shapes:
        console.print("[red]至少需要一个 --input-shape[/red]")
        return 2

    # 2. 加载 file:Class
    path_str, _, class_name = target.rpartition(":")
    if not path_str:
        console.print("[red]target 格式应为 文件:类名[/red]")
        return 2
    path = Path(path_str)
    mod_spec = importlib.util.spec_from_file_location("_shapefix_target", path)
    if mod_spec is None or mod_spec.loader is None:
        console.print(f"[red]无法加载 {path}[/red]")
        return 2
    module = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(module)

    obj = getattr(module, class_name, None)
    if obj is None:
        console.print(f"[red]{path} 中没有 {class_name}[/red]")
        return 2
    model = obj() if isinstance(obj, type) else obj

    # 3. 示例输入：符号维默认取 2
    example_inputs = tuple(torch.randn(*_concrete_shape(s)) for s in input_shapes)

    # 4. trace -> spec -> analyze
    gm = trace_module(model, example_inputs)
    spec = build_spec(input_shapes, example_inputs)
    env, errors = analyze_graph(gm, spec)

    # 5. 渲染
    if as_json:
        payload = {
            "nodes": {name: _shape_text(value) for name, value in env.items()},
            "errors": [
                {"node": e.node, "op": e.op, "kind": e.kind.value, "message": e.message}
                for e in errors
            ],
        }
        console.print_json(json.dumps(payload, ensure_ascii=False))
    else:
        table = Table(title=target)
        table.add_column("node")
        table.add_column("op")
        table.add_column("shape")
        for node in gm.graph.nodes:
            if node.name not in env:
                continue
            table.add_row(node.name, node.op, _shape_text(env[node.name]))
        console.print(table)

        for e in errors:
            console.print(f"[red]{e}[/red]")
        if not errors:
            console.print("[green]no shape errors[/green]")

    return 1 if errors else 0


def _concrete_shape(raw: str, symbol_default: int = 2) -> tuple[int, ...]:
    out = []
    for token in raw.split(","):
        token = token.strip()
        if token:
            out.append(int(token) if token.isdigit() else symbol_default)
    return tuple(out)


def _shape_text(value: AbsVal) -> str:
    if value is TOP:
        return "TOP"
    if isinstance(value, AbsTensor):
        return "(" + ", ".join(format_dim(d) for d in value.shape) + ")"
    if isinstance(value, AbsInt):
        return f"int({format_dim(value.value)})"
    if isinstance(value, AbsTuple):
        return "(" + ", ".join(_shape_text(v) for v in value.items) + ")"
    return repr(value)
