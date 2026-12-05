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

from torch.fx import GraphModule

import shapefix.analysis.ops  # noqa: F401  # 导入即注册全部转移函数
from shapefix.analysis.errors import ShapeError
from shapefix.domain.value import AbsVal


def analyze_graph(
    gm: GraphModule,
    input_specs: list[tuple[str, ...]],
    *,
    collect_errors: bool = True,
) -> tuple[dict[str, AbsVal], list[ShapeError]]:
    raise NotImplementedError("W2: 拓扑序遍历并调用转移函数")


def run_analyze(target: str, input_shapes: list[str], as_json: bool) -> int:
    """CLI 入口的占位实现，W1 打通流水线后替换。"""
    from rich.console import Console

    console = Console()
    console.print(f"[yellow]TODO(W1):[/yellow] analyze {target!r} input={input_shapes!r}")
    console.print("当前仅完成工程骨架，分析流程待实现。")
    return 0
