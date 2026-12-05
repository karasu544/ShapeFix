"""形状错误的数据表示。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class ErrKind(StrEnum):
    """错误分类，编号用于报告与统计。"""

    RANK = "E1"  # 秩不匹配：matmul / cat / broadcast
    DIM = "E2"  # 维度不匹配：linear in_features、conv 通道数
    NUMEL = "E3"  # 元素数不守恒：reshape / view
    BROADCAST = "E4"  # 广播不兼容
    INDEX = "E5"  # 维度索引非法：permute / transpose
    DTYPE = "E6"  # dtype 不匹配
    DEVICE = "E7"  # device 不匹配


@dataclass
class ShapeError:
    """一个形状错误候选。

    ``constraint`` 保存 "前置条件不成立" 的约束（Z3 BoolRef 或自定义表达式），
    供 ``solver`` 判定可满足性并生成反例。
    """

    node: str
    op: str
    kind: ErrKind
    message: str
    constraint: Any | None = None
    blame: tuple[str, ...] = field(default_factory=tuple)

    def __str__(self) -> str:
        return f"[{self.kind.value}] {self.op} @ {self.node}: {self.message}"
