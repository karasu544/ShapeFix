"""修复候选的排序。"""

from __future__ import annotations

from dataclasses import dataclass, field

from shapefix.repair.transform import Transform

# 语义风险：reshape 只改视图，permute 会改变元素排布，风险更高
SEMANTIC_RISK: dict[str, int] = {
    "unsqueeze": 1,
    "squeeze": 1,
    "flatten": 2,
    "reshape": 2,
    "expand": 3,
    "transpose": 3,
    "permute": 4,
}


@dataclass
class Candidate:
    transforms: list[Transform]
    cost: int = 0
    risk: int = 0
    downstream_errors: int = 0
    verified: bool = False
    note: str = ""
    score: float = field(default=0.0)


def rank_candidates(cands: list[Candidate]) -> list[Candidate]:
    """TODO(W4): 先验证（该节点与下游无新错误），再按 (cost, risk, downstream) 排序。"""
    raise NotImplementedError("W4")
