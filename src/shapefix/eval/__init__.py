"""评测：bug 注入与反例验证。"""

from shapefix.eval.inject import BUG_KINDS, inject
from shapefix.eval.validate import run_with_shapes

__all__ = ["BUG_KINDS", "inject", "run_with_shapes"]
