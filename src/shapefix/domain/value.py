"""抽象值域：维度、张量、整数、元组。

格结构
------
- ``Dim``：平坦格 ``⊥ ⊑ p ⊑ ⊤``，不同多项式之间不可比；``p ⊔ q = p if p == q else ⊤``。
- ``AbsTensor``：逐维 join，dtype/device 相同则保留、不同则置 ``None``（未知）。
- ``⊤`` 表示"任意值"，用于算子规则无法精确建模的场合。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from shapefix.domain.poly import MAX_DEG, Poly


class _Top:
    __slots__ = ()
    _instance: _Top | None = None

    def __new__(cls) -> _Top:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "TOP"


class _Bot:
    __slots__ = ()
    _instance: _Bot | None = None

    def __new__(cls) -> _Bot:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "BOT"


TOP = _Top()
BOT = _Bot()

Dim = Poly | _Top | _Bot


def dim_join(a: Dim, b: Dim) -> Dim:
    """维度 join：相等保留，否则退化为 ⊤（含任一为 ⊤ 的情况）。"""
    if a is BOT:
        return b
    if b is BOT:
        return a
    if a == b:
        return a
    return TOP


def dim_add(a: Dim, b: Dim) -> Dim:
    if isinstance(a, _Bot) or isinstance(b, _Bot):
        return BOT
    if isinstance(a, _Top) or isinstance(b, _Top):
        return TOP
    result = a + b
    return result if result.degree() <= MAX_DEG else TOP


def dim_mul(a: Dim, b: Dim) -> Dim:
    if isinstance(a, _Bot) or isinstance(b, _Bot):
        return BOT
    if isinstance(a, _Top) or isinstance(b, _Top):
        return TOP
    result = a * b
    return result if result.degree() <= MAX_DEG else TOP


@dataclass(frozen=True)
class AbsTensor:
    shape: tuple[Dim, ...]
    dtype: str | None = None
    device: str | None = None

    @property
    def rank(self) -> int:
        return len(self.shape)

    def dim(self, i: int) -> Dim:
        return self.shape[i]

    def is_concrete(self) -> bool:
        return all(isinstance(d, Poly) and d.is_const() for d in self.shape)

    def concrete_shape(self) -> tuple[int, ...]:
        if not self.is_concrete():
            raise ValueError(f"shape is not concrete: {self.shape}")
        return tuple(d.const_value() for d in self.shape)  # type: ignore[union-attr]


@dataclass(frozen=True)
class AbsInt:
    value: Dim


@dataclass(frozen=True)
class AbsTuple:
    items: tuple[AbsVal, ...]


@dataclass(frozen=True)
class AbsBool:
    """符号布尔值：保存一个形状约束，供断言/分支推断使用。"""

    constraint: tuple[Any, ...] | None = None


AbsVal = AbsTensor | AbsInt | AbsTuple | AbsBool | None | _Top | _Bot


def join(a: AbsVal, b: AbsVal) -> AbsVal:
    """两个抽象值的最小上界。"""
    if a is BOT or b is BOT:
        return b if a is BOT else a
    if a is TOP or b is TOP:
        return TOP
    if isinstance(a, AbsTensor) and isinstance(b, AbsTensor):
        if a.rank != b.rank:
            return TOP
        return AbsTensor(
            shape=tuple(dim_join(x, y) for x, y in zip(a.shape, b.shape, strict=True)),
            dtype=a.dtype if a.dtype == b.dtype else None,
            device=a.device if a.device == b.device else None,
        )
    if isinstance(a, AbsInt) and isinstance(b, AbsInt):
        return AbsInt(dim_join(a.value, b.value))
    if isinstance(a, AbsTuple) and isinstance(b, AbsTuple):
        if len(a.items) != len(b.items):
            return TOP
        return AbsTuple(tuple(join(x, y) for x, y in zip(a.items, b.items, strict=True)))
    if a == b:
        return a
    return TOP
