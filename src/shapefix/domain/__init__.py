"""抽象域：多项式维度、抽象值、具体化。"""

from shapefix.domain.poly import MAX_DEG, Poly
from shapefix.domain.value import BOT, TOP, AbsInt, AbsTensor, AbsVal, join

__all__ = [
    "MAX_DEG",
    "Poly",
    "BOT",
    "TOP",
    "AbsInt",
    "AbsTensor",
    "AbsVal",
    "join",
]
