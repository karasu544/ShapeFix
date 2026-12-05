"""bug 注入：把一个正确模型改造成带形状错误的版本。

注入算子（对应报告中的 8 类）
------------------------------
1. 删除一个 ``unsqueeze`` / ``squeeze``
2. 交换 ``permute`` 的两个维度
3. 修改 ``reshape`` 的目标（保持元素总数不变或不等）
4. 修改 ``linear`` 的 ``in_features``
5. 修改卷积通道数
6. 修改 ``cat`` 的 dim
7. 删除一次 ``transpose``
8. 把 batch 维替换成错误变量
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any


class BugKind(StrEnum):
    DROP_UNSQUEEZE = "drop_unsqueeze"
    SWAP_PERMUTE = "swap_permute"
    WRONG_RESHAPE = "wrong_reshape"
    WRONG_IN_FEATURES = "wrong_in_features"
    WRONG_CHANNELS = "wrong_channels"
    WRONG_CAT_DIM = "wrong_cat_dim"
    DROP_TRANSPOSE = "drop_transpose"
    WRONG_BATCH = "wrong_batch"


BUG_KINDS: tuple[BugKind, ...] = tuple(BugKind)


def inject(module: Any, kind: BugKind, seed: int = 0) -> Any:
    """TODO(W5): 返回注入后的模型与"标准修复"的描述。"""
    raise NotImplementedError("W5")
