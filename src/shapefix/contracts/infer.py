"""形状契约推断：在 assume 模式下收集前置条件并输出形状签名。"""

from __future__ import annotations

import math
import re
from typing import Any

from torch.fx import GraphModule, Node

from shapefix.analysis.engine import AnalyzeContext, analyze_graph
from shapefix.contracts.types import Contract, PathContract
from shapefix.domain.poly import Poly
from shapefix.domain.value import TOP, AbsInt, AbsTensor, AbsTuple, AbsVal
from shapefix.frontend.lift import SymbolicSpec
from shapefix.solver.encode import check_constraints


def _constraint_key(c: Any) -> Any:
    if isinstance(c, tuple) and len(c) == 3 and c[0] in ("eq", "ne", "broadcast"):
        sa, sb = repr(c[1]), repr(c[2])
        if sa > sb:
            return (c[0], sb, sa)
        return (c[0], sa, sb)
    return repr(c)


def _dedupe(constraints: list[Any]) -> list[Any]:
    seen: set[Any] = set()
    out: list[Any] = []
    for c in constraints:
        key = _constraint_key(c)
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def _output_value(gm: GraphModule, env: dict[str, AbsVal]) -> AbsVal:
    out = next((n for n in gm.graph.nodes if n.op == "output"), None)
    if out is None:
        return TOP

    def resolve(arg: Any) -> Any:
        if isinstance(arg, Node):
            return env.get(arg.name)
        if isinstance(arg, tuple):
            return tuple(resolve(a) for a in arg)
        if isinstance(arg, list):
            return [resolve(a) for a in arg]
        return arg

    result = resolve(out.args[0])
    return result if isinstance(result, (AbsTensor, AbsTuple, AbsInt)) or result is TOP else TOP


def infer_contract(gm: GraphModule, spec: SymbolicSpec) -> Contract:
    ctx = AnalyzeContext(gm=gm, spec=spec)
    env, errors = analyze_graph(gm, spec, ctx=ctx)

    constraints = [e.constraint for e in errors if e.constraint is not None]
    constraints.extend(ctx.assumptions)
    constraints = _dedupe(constraints)
    hard = [e for e in errors if e.constraint is None]

    if hard:
        satisfiable: bool | None = False
        model = None
    else:
        satisfiable, model = check_constraints(constraints, spec.nvars)

    example: tuple[tuple[int, ...], ...] | None = None
    if satisfiable and model is not None:
        shapes: list[tuple[int, ...]] = []
        ok = True
        for t in spec.inputs:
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

    input_names = tuple(n.name for n in gm.graph.nodes if n.op == "placeholder")
    output = _output_value(gm, env)
    path = PathContract(condition=[], preconditions=constraints, output=output)
    return Contract(
        var_names=spec.var_names,
        inputs=spec.inputs,
        output=output,
        preconditions=constraints,
        hard_errors=hard,
        satisfiable=satisfiable,
        example_inputs=example,
        input_names=input_names,
        paths=[path],
        clauses=constraints,
    )


def _fmt_dim(d: Any, names: tuple[str, ...]) -> str:
    if isinstance(d, Poly):
        s = repr(d)

        def repl(m: re.Match[str]) -> str:
            idx = int(m.group(1))
            return names[idx] if idx < len(names) else m.group(0)

        return re.sub(r"\bv(\d+)\b", repl, s)
    return repr(d)


def _fmt_val(v: Any, names: tuple[str, ...]) -> str:
    if v is TOP:
        return "TOP"
    if isinstance(v, AbsTensor):
        return "(" + ", ".join(_fmt_dim(d, names) for d in v.shape) + ")"
    if isinstance(v, AbsTuple):
        return "(" + ", ".join(_fmt_val(x, names) for x in v.items) + ")"
    if isinstance(v, AbsInt):
        return f"int({_fmt_dim(v.value, names)})"
    if v is None:
        return "None"
    return repr(v)


def _simplify_eq(a: Any, b: Any, names: tuple[str, ...]) -> str | None:
    if not (isinstance(a, Poly) and isinstance(b, Poly)):
        return f"{_fmt_dim(a, names)} == {_fmt_dim(b, names)}"
    d = a - b
    if not d.terms:
        return None

    exps = list(d.terms.keys())
    n = d.nvars
    mins = [min(e[i] for e in exps) for i in range(n)]
    factored: dict[tuple[int, ...], int] = {}
    for e, c in d.terms.items():
        factored[tuple(e[i] - mins[i] for i in range(n))] = c

    g = 0
    for c in factored.values():
        g = math.gcd(g, abs(c))
    if g > 1:
        factored = {e: c // g for e, c in factored.items()}

    if all(sum(e) == 0 for e in factored):
        return f"{_fmt_dim(a, names)} == {_fmt_dim(b, names)}"

    first = max(factored.keys())
    if factored[first] < 0:
        factored = {e: -c for e, c in factored.items()}

    pos = {e: c for e, c in factored.items() if c > 0}
    neg = {e: -c for e, c in factored.items() if c < 0}
    if not pos:
        return None
    lhs = _fmt_dim(Poly(n, pos), names)
    if neg:
        rhs = _fmt_dim(Poly(n, neg), names)
        return f"{lhs} == {rhs}"
    return f"{lhs} == 0"


def format_constraint(c: Any, names: tuple[str, ...]) -> str:
    if not isinstance(c, tuple) or not c:
        return repr(c)
    kind = c[0]
    if kind == "false":
        return "False"
    if kind == "and":
        return "(" + " and ".join(format_constraint(x, names) for x in c[1:]) + ")"
    if kind == "or":
        return "(" + " or ".join(format_constraint(x, names) for x in c[1:]) + ")"
    if kind == "not":
        return f"not ({format_constraint(c[1], names)})"
    if kind == "eq":
        text = _simplify_eq(c[1], c[2], names)
        return text if text is not None else "True"
    if kind in ("ne", "lt", "le", "gt", "ge"):
        ops = {"ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}
        return f"{_fmt_dim(c[1], names)} {ops[kind]} {_fmt_dim(c[2], names)}"
    if kind == "broadcast":
        a, b = c[1], c[2]
        return (
            f"({_fmt_dim(a, names)} == {_fmt_dim(b, names)}) or "
            f"({_fmt_dim(a, names)} == 1) or ({_fmt_dim(b, names)} == 1)"
        )
    return repr(c)


def _format_pre_list(pre: list[Any], names: tuple[str, ...]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for c in pre:
        text = format_constraint(c, names)
        if text == "True" or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def format_contract(contract: Contract) -> str:
    names = contract.var_names
    input_names = contract.input_names or tuple(f"x{i}" for i in range(len(contract.inputs)))
    lines: list[str] = ["inputs:"]
    for name, t in zip(input_names, contract.inputs, strict=True):
        lines.append(f"  {name}: {_fmt_val(t, names)}")

    multi = bool(contract.paths) and (
        len(contract.paths) > 1 or any(p.condition for p in contract.paths)
    )
    if multi:
        lines.append("paths:")
        for idx, p in enumerate(contract.paths, 1):
            cond_texts = [format_constraint(c, names) for c in p.condition]
            cond = " and ".join(cond_texts) if cond_texts else "(always)"
            lines.append(f"  path {idx}:")
            lines.append(f"    condition: {cond}")
            pre_texts = _format_pre_list(p.preconditions, names)
            if pre_texts:
                lines.append("    preconditions:")
                for text in pre_texts:
                    lines.append(f"      {text}")
            else:
                lines.append("    preconditions: (none)")
            lines.append(f"    output: {_fmt_val(p.output, names)}")
        if contract.clauses:
            lines.append("contract clauses:")
            for text in _format_pre_list(contract.clauses, names):
                lines.append(f"  {text}")
        if contract.hard_errors:
            lines.append("unconditional errors:")
            for e in contract.hard_errors:
                lines.append(f"  {e}")
    else:
        lines.append("preconditions:")
        pre_texts = _format_pre_list(contract.preconditions, names)
        if pre_texts:
            for text in pre_texts:
                lines.append(f"  {text}")
        else:
            lines.append("  (none)")
        lines.append(f"output: {_fmt_val(contract.output, names)}")
        if contract.hard_errors:
            lines.append("unconditional errors:")
            for e in contract.hard_errors:
                lines.append(f"  {e}")

    if contract.satisfiable is False:
        status = "unsatisfiable"
    elif contract.satisfiable is None:
        status = "unknown"
    else:
        status = "satisfiable"
    lines.append(f"status: {status}")

    if contract.example_inputs:
        lines.append("example inputs: " + ", ".join(str(s) for s in contract.example_inputs))
    return "\n".join(lines)


def contract_to_json(contract: Contract) -> dict[str, Any]:
    names = contract.var_names
    input_names = contract.input_names or tuple(f"x{i}" for i in range(len(contract.inputs)))
    return {
        "inputs": [
            {"name": name, "shape": _fmt_val(t, names)}
            for name, t in zip(input_names, contract.inputs, strict=True)
        ],
        "preconditions": [format_constraint(c, names) for c in contract.preconditions],
        "output": _fmt_val(contract.output, names),
        "satisfiable": contract.satisfiable,
        "example_inputs": (
            [list(s) for s in contract.example_inputs] if contract.example_inputs else None
        ),
        "hard_errors": [str(e) for e in contract.hard_errors],
        "paths": [
            {
                "condition": [format_constraint(c, names) for c in p.condition],
                "preconditions": [format_constraint(c, names) for c in p.preconditions],
                "output": _fmt_val(p.output, names),
            }
            for p in contract.paths
        ],
        "clauses": [format_constraint(c, names) for c in contract.clauses],
    }


def run_contract(
    target: str, input_shapes: list[str], as_json: bool, frontend: str = "auto"
) -> int:
    import json

    from rich.console import Console

    from shapefix.frontend.lift import build_spec
    from shapefix.frontend.loader import load_model, make_example_inputs
    from shapefix.frontend.trace import trace_module

    console = Console()
    if not input_shapes:
        console.print("[red]至少需要一个 --input-shape[/red]")
        return 2
    try:
        model = load_model(target)
    except Exception as exc:
        console.print(f"[red]{exc}[/red]")
        return 2

    example = make_example_inputs(input_shapes)
    spec = build_spec(input_shapes, example)

    use_ast = frontend == "ast"
    if frontend == "auto":
        from shapefix.frontend.ast_frontend import has_control_flow

        use_ast = has_control_flow(model)

    if use_ast:
        from shapefix.frontend.ast_frontend import infer_contract_ast

        contract = infer_contract_ast(model, spec)
    else:
        gm = trace_module(model, example)
        contract = infer_contract(gm, spec)

    if as_json:
        console.print_json(json.dumps(contract_to_json(contract), ensure_ascii=False))
    else:
        console.print(format_contract(contract))
    return 0 if contract.satisfiable is not False else 1
