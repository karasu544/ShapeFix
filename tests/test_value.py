"""抽象值格的测试（当前可运行的部分）。"""

from __future__ import annotations

from shapefix.domain.poly import Poly
from shapefix.domain.value import BOT, TOP, AbsInt, AbsTensor, join


def test_join_bottom_identity() -> None:
    v = AbsInt(Poly.const(1, 3))
    assert join(BOT, v) == v
    assert join(v, BOT) == v


def test_join_equal_keeps_value() -> None:
    v = AbsInt(Poly.const(1, 3))
    assert join(v, v) == v


def test_join_different_is_top() -> None:
    a = AbsInt(Poly.const(1, 3))
    b = AbsInt(Poly.const(1, 4))
    # 结构保留为 AbsInt，内部维度退化为 ⊤
    assert join(a, b) == AbsInt(TOP)


def test_join_tensor_pointwise() -> None:
    n = 1
    a = AbsTensor(shape=(Poly.const(n, 2), Poly.const(n, 3)))
    b = AbsTensor(shape=(Poly.const(n, 2), Poly.const(n, 3)))
    assert join(a, b) == a


def test_join_tensor_rank_mismatch() -> None:
    n = 1
    a = AbsTensor(shape=(Poly.const(n, 2),))
    b = AbsTensor(shape=(Poly.const(n, 2), Poly.const(n, 3)))
    assert join(a, b) is TOP
