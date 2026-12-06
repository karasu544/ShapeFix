"""多项式规范形的行为规格（W1 目标）。
它们同时充当实现说明：注意"结构相等即多项式相等"是整套分析的基础。
"""

from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from shapefix.domain.poly import Poly


def P(*terms: tuple[tuple[int, ...], int], nvars: int = 2) -> Poly:
    return Poly(nvars, dict(terms))


B = Poly.var(2, 0)
S = Poly.var(2, 1)


def test_zero_coefficient_is_dropped() -> None:
    p = Poly(2, {(1, 0): 1, (0, 0): 0})
    assert p.terms == {(1, 0): 1}


def test_like_terms_merge_via_add() -> None:
    assert B + S + B == 2 * B + S


def test_add() -> None:
    expected = P(((1, 0), 1), ((0, 1), 1))
    assert expected == B + S


def test_mul_is_commutative() -> None:
    assert B * S == S * B


def test_distributive() -> None:
    assert (B + S) * B == B * B + S * B


def test_structural_equality() -> None:
    expected = Poly(2, {(2, 0): 1})
    assert expected == B * B
    assert B * B != B


def test_evaluate() -> None:
    expr = 2 * B * S + 3 * B
    assert expr.evaluate((4, 5)) == 2 * 4 * 5 + 3 * 4


def test_div_exact() -> None:
    num = Poly(2, {(2, 1): 1})  # B^2*S
    den = Poly(2, {(1, 0): 1})  # B
    assert num.div_exact(den) == Poly(2, {(1, 1): 1})
    assert (num + Poly.const(2, 1)).div_exact(den) is None
    assert (B + 1).div_exact(B + 2) is None
    assert (B + S).div_exact(Poly.const(2, 2)) is None
    assert (B * S).div_exact(Poly.const(2, 2)) is None


@given(
    st.integers(min_value=-5, max_value=5),
    st.integers(min_value=-5, max_value=5),
)
def test_div_roundtrip(a: int, b: int) -> None:
    if a == 0 and b == 0:
        return
    n = 3
    q = Poly(n, {(1, 0, 1): a, (0, 2, 0): b})
    den = Poly(n, {(1, 0, 0): 1, (0, 1, 0): 1})  # B + S
    num = q * den
    assert num.div_exact(den) == q
