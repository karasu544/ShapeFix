"""修复合成：目标形状推导、变换搜索、候选排序。"""

from shapefix.repair.rank import Candidate, rank_candidates
from shapefix.repair.target import infer_target
from shapefix.repair.transform import search_transforms

__all__ = ["infer_target", "search_transforms", "Candidate", "rank_candidates"]
