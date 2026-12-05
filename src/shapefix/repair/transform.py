"""形状变换图与目标导向搜索。

变换集合
--------
``unsqueeze(i)``、``squeeze(i)``、``permute(π)``、``transpose(i, j)``、
``reshape(target)``、``flatten(s, e)``、``expand(target)``。

搜索策略：以"当前形状 -> 目标形状"为目标做 BFS，深度上限默认 2，
按形状去重；每条路径是一串 ``Transform``，交给 ``rank`` 排序并由分析器验证。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Transform:
    kind: str
    args: tuple[Any, ...] = ()

    def __str__(self) -> str:
        inner = ", ".join(str(a) for a in self.args)
        return f"{self.kind}({inner})"


def search_transforms(
    src: tuple[object, ...],
    dst: tuple[object, ...],
    *,
    max_depth: int = 2,
) -> list[list[Transform]]:
    """TODO(W4): 返回从 src 到 dst 的所有变换序列（按长度、语义风险排序）。"""
    raise NotImplementedError("W4")
