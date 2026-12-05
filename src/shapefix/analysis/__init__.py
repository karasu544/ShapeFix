"""分析引擎：转移函数注册、前向传播、错误收集。"""

from shapefix.analysis.engine import analyze_graph, run_analyze
from shapefix.analysis.errors import ErrKind, ShapeError
from shapefix.analysis.registry import TRANSFER, register, transfer_for

__all__ = [
    "analyze_graph",
    "run_analyze",
    "ErrKind",
    "ShapeError",
    "TRANSFER",
    "register",
    "transfer_for",
]
