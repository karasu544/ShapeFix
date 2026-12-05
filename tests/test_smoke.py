"""环境自检：依赖是否齐全、fx 追踪是否可用。"""

from __future__ import annotations

import torch
from torch import nn
from torch.fx import symbolic_trace
from torch.fx.passes.shape_prop import ShapeProp


class MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.fc2 = nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


def test_dependencies_importable() -> None:
    import graphviz  # noqa: F401
    import networkx  # noqa: F401
    import rich  # noqa: F401
    import yaml  # noqa: F401
    import z3  # noqa: F401

    assert torch.__version__


def test_fx_trace_and_shape_prop() -> None:
    gm = symbolic_trace(MLP())
    ShapeProp(gm).propagate(torch.randn(2, 8))

    shapes = {}
    for node in gm.graph.nodes:
        meta = node.meta.get("tensor_meta")
        if meta is not None:
            shapes[node.name] = tuple(meta.shape)

    assert shapes["fc1"] == (2, 16)
    assert shapes["fc2"] == (2, 4)
