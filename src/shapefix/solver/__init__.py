"""约束求解：Z3 编码与反例生成。"""

from shapefix.solver.counterexample import CounterExample, generate
from shapefix.solver.encode import encode_error, is_satisfiable

__all__ = ["CounterExample", "generate", "encode_error", "is_satisfiable"]
