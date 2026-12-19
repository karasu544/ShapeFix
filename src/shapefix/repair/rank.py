"""修复候选的排序。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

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
    """一个修复候选：若干编辑的集合。"""

    edits: list[Any] = field(default_factory=list)
    cost: int = 0
    risk: int = 0
    downstream_errors: int = 0
    verified: bool = False
    note: str = ""
    score: float = 0.0

    def describe(self) -> str:
        return "; ".join(_describe_edit(edit) for edit in self.edits)


def _describe_edit(edit: Any) -> str:
    describe = getattr(edit, "describe", None)
    return describe() if callable(describe) else str(edit)


def rank_candidates(cands: list[Candidate]) -> list[Candidate]:
    """先验证，再按 (编辑数, 语义风险, 下游错误数) 排序。"""
    for candidate in cands:
        candidate.score = (
            (1000.0 if candidate.verified else 0.0)
            - 100.0 * candidate.cost
            - 10.0 * candidate.risk
            - candidate.downstream_errors
        )
    return sorted(
        cands,
        key=lambda c: (-c.score, c.cost, c.risk, c.downstream_errors),
    )
