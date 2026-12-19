"""用 graphviz 渲染计算图，节点标注抽象形状与错误。

当前版本尚未实现图可视化。
"""

from __future__ import annotations

from pathlib import Path

from torch.fx import GraphModule


def render_graph(
    gm: GraphModule,
    env: dict[str, object] | None = None,
    errors: list[object] | None = None,
    out: str | Path = "out/graph",
) -> Path:
    """输出 ``.dot`` 与 ``.svg`` 并标记错误节点；当前未实现。"""
    raise NotImplementedError("计算图可视化当前未实现")
