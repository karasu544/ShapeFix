"""控制流前端示例。"""

from __future__ import annotations

import torch
from torch import nn


class IfModel(nn.Module):
    """按序列长度走不同分支。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] > 64:
            return x.view(x.size(0), 64)
        return x.view(x.size(0), -1)


class LoopModel(nn.Module):
    """静态 for 循环。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x
        for _ in range(2):
            y = y.view(y.size(0), -1)
        return y


class BranchOutput(nn.Module):
    """两条路径输出形状不同。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] > 4:
            return x.view(x.size(0), -1)
        return x.view(x.size(0), 64)


class AssertIf(nn.Module):
    """断言 + 条件分支。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        torch._assert(x.shape[0] == x.shape[1], "batch == seq")
        if x.shape[2] > 8:
            return x.view(x.size(0), -1)
        return x.view(x.size(0), 4)
