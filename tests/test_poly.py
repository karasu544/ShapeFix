"""多项式规范形的行为规格（W1 目标）。

这些测试目前全部 skip，实现 ``Poly`` 的运算后逐个去掉 skip 即可。
它们同时充当实现说明：注意"结构相等即多项式相等"是整套分析的基础。
"""

from __future__ import annotations

import pytest

from shapefix.domain.poly import Poly

pytestmark = [pytest.mark.spec, pytest.mark.skip(reason="W1: 待实现 Poly 运算")]


def P(*terms: tuple[tuple[int, ...], int], nvars: int = 2) -> Poly:
    return Poly(nvars, dict(terms))


B = Poly.var(2, 0)
S = Poly.var(2, 1)


def test_normalization_drops_zero_and_merges() -> None:
    # 用 dict(list) 绕过字面量重复键检查，但语义上仍会触发同类项合并
    p = Poly(2, dict([((1, 0), 1), ((0, 1), 1), ((0, 0), 0), ((1, 0), 2)]))
    assert p.terms == {(1, 0): 3, (0, 1): 1}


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
