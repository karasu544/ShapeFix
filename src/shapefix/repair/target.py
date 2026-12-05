"""从错误的前置条件反解目标形状。

示例
----
- matmul：``a[-1] == b[-2]``，已知 ``b`` 可推出 ``a`` 的目标最后一维；
- cat：非拼接维需一致，可推出目标形状；
- 秩不匹配：目标秩由算子语义决定。

目标形状中的"可自由选择"的维度保留为符号，交给变换搜索。
"""

from __future__ import annotations

from shapefix.analysis.errors import ShapeError


def infer_target(error: ShapeError, operands: list[object]) -> object:
    """TODO(W4): 返回出错的输入应有的目标形状（可能含符号维）。"""
    raise NotImplementedError("W4")
