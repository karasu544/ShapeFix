"""前端：fx 追踪与维度符号化。"""

from shapefix.frontend.lift import SymbolicSpec, build_spec, parse_shape_spec
from shapefix.frontend.trace import node_shape_table, trace_module

__all__ = [
    "SymbolicSpec",
    "build_spec",
    "parse_shape_spec",
    "trace_module",
    "node_shape_table",
]
