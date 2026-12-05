"""示例模型：一个最小 MLP，用于快速试验 fx 追踪。"""

from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, in_features: int = 8, hidden: int = 16, out_features: int = 4) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden)
        self.fc2 = nn.Linear(hidden, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


class BadMLP(nn.Module):
    """故意写错的模型：fc2 的输入维度与 fc1 的输出不一致。"""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.fc2 = nn.Linear(32, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


if __name__ == "__main__":
    from torch.fx import symbolic_trace

    gm = symbolic_trace(MLP())
    print(gm.graph)
