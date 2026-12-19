"""修复合成：目标驱动、基于重新分析验证的候选搜索。"""

from shapefix.repair.edits import (
    AdapterEdit,
    CallArgOpEdit,
    Edit,
    GuardEdit,
    ModuleEdit,
    ViewEdit,
    apply_edits,
    edits_conflict,
)
from shapefix.repair.rank import Candidate, rank_candidates
from shapefix.repair.synthesis import (
    RepairResult,
    SymbolicDiagnosis,
    TestDiagnosis,
    repair_model,
    run_repair,
)
from shapefix.repair.target import (
    ExpectedOutput,
    RepairSpec,
    ShapeTest,
    SymbolicTarget,
    parse_shape,
)
from shapefix.repair.transform import Transform, search_transforms

__all__ = [
    "AdapterEdit",
    "CallArgOpEdit",
    "Candidate",
    "Edit",
    "ExpectedOutput",
    "GuardEdit",
    "ModuleEdit",
    "RepairResult",
    "RepairSpec",
    "ShapeTest",
    "SymbolicDiagnosis",
    "SymbolicTarget",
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
