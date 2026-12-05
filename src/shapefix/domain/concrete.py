"""具体形状与抽象形状之间的转换，以及形状的文本表示。"""

from __future__ import annotations

from shapefix.domain.poly import Poly
from shapefix.domain.value import AbsTensor, Dim


def concrete(
    nvars: int, shape: tuple[int, ...], dtype: str | None = None, device: str | None = None
) -> AbsTensor:
    """由具体形状构造抽象张量。"""
    return AbsTensor(
        shape=tuple(Poly.const(nvars, d) for d in shape),
        dtype=dtype,
        device=device,
    )


def format_dim(d: Dim) -> str:
    """把维度渲染成人类可读字符串，例如 ``2*v0``、``⊤``。"""
    if isinstance(d, Poly):
        return repr(d)
    return repr(d)


def format_shape(shape: tuple[Dim, ...]) -> str:
    return "(" + ", ".join(format_dim(d) for d in shape) + ")"
