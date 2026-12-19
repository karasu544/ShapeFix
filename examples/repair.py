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


class ConvModel(nn.Module):
    """通道数不匹配的卷积。"""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class BatchNormModel(nn.Module):
    """BatchNorm 的 num_features 不匹配。"""

    def __init__(self) -> None:
        super().__init__()
        self.bn = nn.BatchNorm2d(8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(x)


class LayerNormModel(nn.Module):
    """LayerNorm 的 normalized_shape 不匹配。"""

    def __init__(self) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x)


class EmbeddingModel(nn.Module):
    """Embedding 输出维度与后续 Linear 不匹配。"""

    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(10, 8)
        self.fc = nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.emb(x)
        return self.fc(y)


class EmbeddingOutModel(nn.Module):
    """Embedding 输出维度与期望输出不匹配。"""

    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(10, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.emb(x)


class FlattenLinear(nn.Module):
    """Linear 前需要 flatten 的模型。"""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(64, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class TransposeMatMul(nn.Module):
    """matmul 内维不匹配的模型。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x, x)


class TwoInputModel(nn.Module):
    """两个输入相加后进入 Linear。"""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.fc(x + y)


class BranchLinear(nn.Module):
    """两条分支都使用 Linear，但输入维度不同。"""

    def __init__(self) -> None:
        super().__init__()
        self.fc_big = nn.Linear(32, 2)
        self.fc_small = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] > 8:
            return self.fc_big(x)
        return self.fc_small(x)


class CustomBlock(nn.Module):
    """阶段一可内联的直线自定义子模块。"""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(8, 4)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc(x)
        return self.act(h)


class CustomModuleModel(nn.Module):
    """调用自定义子模块的模型。"""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = CustomBlock()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class HelperModel(nn.Module):
    """通过辅助方法转发计算。"""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(8, 4)

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_impl(x)
