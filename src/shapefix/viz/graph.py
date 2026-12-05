"""用 graphviz 渲染计算图，节点标注抽象形状与错误。"""

from __future__ import annotations

from pathlib import Path

from torch.fx import GraphModule


def render_graph(
    gm: GraphModule,
    env: dict[str, object] | None = None,
    errors: list[object] | None = None,
    out: str | Path = "out/graph",
) -> Path:
    """TODO(W5): 输出 ``.dot`` 与 ``.svg``，出错节点标红。"""
    raise NotImplementedError("W5")
