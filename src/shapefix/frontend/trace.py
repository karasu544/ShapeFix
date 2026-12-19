"""fx 追踪与图提取。

设计决策
--------
主前端使用 ``torch.fx.symbolic_trace``：它把模块展开成 SSA 形式的计算图，节点按拓扑序排列，
因此抽象解释只需一次前向遍历，不需要不动点迭代。代价是数据相关控制流会被特化掉，
这一点写入局限性。

``ShapeProp`` 用来做正确性基线：在合法模型上，我们的符号分析在具体输入下特化后的结果
应当与 ``ShapeProp`` 逐节点一致。
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.fx import GraphModule, symbolic_trace


def trace_module(module: nn.Module, example_inputs: tuple[Any, ...]) -> GraphModule:
    """追踪模块，得到计算图。"""
    return symbolic_trace(module)


def node_shape_table(
    gm: GraphModule, example_inputs: tuple[Any, ...]
) -> dict[str, tuple[int, ...]]:
    """用 ``ShapeProp`` 得到逐节点具体形状，作为基线。"""
    from torch.fx.passes.shape_prop import ShapeProp

    ShapeProp(gm).propagate(*example_inputs)
    table: dict[str, tuple[int, ...]] = {}
    for node in gm.graph.nodes:
        meta = node.meta.get("tensor_meta")
        if meta is not None:
            table[node.name] = tuple(meta.shape)
    return table


def example_inputs_of(
    module: nn.Module, spec: list[tuple[str, ...]], nvars: int
) -> tuple[torch.Tensor, ...]:
    """按输入规格生成用于追踪的具体输入张量。

    当前追踪输入统一由 :func:`shapefix.frontend.loader.make_example_inputs`
    构造；本函数尚未实现，保留函数签名供后续接口使用。
    """
    raise NotImplementedError("当前请使用 shapefix.frontend.loader.make_example_inputs")
