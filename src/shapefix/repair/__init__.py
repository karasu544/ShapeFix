"""修复合成：目标驱动、基于重新分析验证的候选搜索。"""

from shapefix.repair.edits import (
    Edit,
    ModuleEdit,
    ViewEdit,
    apply_edits,
    edits_conflict,
)
from shapefix.repair.rank import Candidate, rank_candidates
from shapefix.repair.synthesis import (
    RepairResult,
    TestDiagnosis,
    repair_model,
    run_repair,
)
from shapefix.repair.target import RepairSpec, ShapeTest, parse_shape
from shapefix.repair.transform import Transform, search_transforms

__all__ = [
    "Candidate",
    "Edit",
    "ModuleEdit",
    "RepairResult",
    "RepairSpec",
    "ShapeTest",
    "TestDiagnosis",
    "Transform",
    "ViewEdit",
    "apply_edits",
    "edits_conflict",
    "parse_shape",
    "rank_candidates",
    "repair_model",
    "run_repair",
    "search_transforms",
]
