"""约束求解：Z3 编码、可满足性与蕴含检查；反例模块保留接口。"""

from shapefix.solver.counterexample import CounterExample, generate
from shapefix.solver.encode import encode_error, is_satisfiable

__all__ = ["CounterExample", "generate", "encode_error", "is_satisfiable"]
