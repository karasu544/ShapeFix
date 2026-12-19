"""修复合成示例。"""

from __future__ import annotations

import torch
from torch import nn


class TwoBranchView(nn.Module):
    """两条分支的 view 目标都不满足目标输入。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] > 64:
            return x.view(x.size(0), 64)
        return x.view(x.size(0), 16)


class LoopView(nn.Module):
    """静态循环内的 view 目标错误；一处源码修改影响所有迭代。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x
        for _ in range(2):
            y = y.view(y.size(0), 16)
        return y
