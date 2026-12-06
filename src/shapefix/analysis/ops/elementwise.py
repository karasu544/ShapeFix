"""逐元素算子：形状不变，或按广播规则合并。"""

from __future__ import annotations

from typing import Any

from shapefix.analysis.ops._common import broadcast
from shapefix.analysis.registry import register
from shapefix.domain.value import TOP, AbsTensor, AbsVal


@register(
    "add",
    "sub",
    "mul",
    "div",
    "relu",
    "sigmoid",
    "tanh",
    "gelu",
    "silu",
    "dropout",
    "clone",
    "detach",
    "neg",
    "exp",
    "log",
)
def elementwise(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    tensors = [t for t in ins if isinstance(t, AbsTensor)]
    if not tensors:
        return [TOP]

    # 一元：relu / dropout / neg ...
    if len(tensors) == 1:
        x = tensors[0]
        return [AbsTensor(shape=x.shape, dtype=x.dtype, device=x.device)]

    # 二元：add / sub / mul / div，可能还带一个标量（标量不改变形状）
    shape = tensors[0].shape
    for t in tensors[1:]:
        shape = broadcast(shape, t.shape, ctx)

    return [
        AbsTensor(
            shape=shape,
            dtype=tensors[0].dtype,
            device=tensors[0].device,
        )
    ]
