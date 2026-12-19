"""逐元素算子：形状不变，或按广播规则合并。"""

from __future__ import annotations

from typing import Any

from shapefix.analysis.ops._common import broadcast
from shapefix.analysis.registry import register
from shapefix.domain.value import TOP, AbsInt, AbsTensor, AbsVal


@register(
    "add",
    "sub",
    "mul",
    "div",
    "truediv",
    "true_divide",
    "divide",
    "multiply",
    "subtract",
    "relu",
    "relu6",
    "leaky_relu",
    "gelu",
    "silu",
    "tanh",
    "sigmoid",
    "elu",
    "hardswish",
    "softplus",
    "softsign",
    "dropout",
    "clone",
    "detach",
    "neg",
    "absolute",
    "abs",
    "exp",
    "log",
    "log1p",
    "sqrt",
    "rsqrt",
    "reciprocal",
    "sin",
    "cos",
    "floor",
    "ceil",
    "round",
    "erf",
    "clamp",
    "masked_fill",
    "where",
    "addcmul",
    "addcdiv",
    "gt",
    "lt",
    "ge",
    "le",
    "eq",
    "ne",
    "pow",
)
def elementwise(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    tensors = [t for t in ins if isinstance(t, AbsTensor)]
    if not tensors:
        # 标量之间的比较/运算（如 torch._assert 里的 eq），形状分析不需要具体值
        return [AbsInt(TOP)]

    # 一元：relu / dropout / neg / clamp(min,max 为常量) ...
    if len(tensors) == 1:
        x = tensors[0]
        return [AbsTensor(shape=x.shape, dtype=x.dtype, device=x.device)]

    # 二元 / 三元：add / mul / where / addcmul ...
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


@register("prelu")
def prelu(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    """PReLU 的 weight 沿通道广播，输出形状与输入相同。"""
    x = ins[0] if ins and isinstance(ins[0], AbsTensor) else None
    if x is None:
        return [TOP]
    return [AbsTensor(shape=x.shape, dtype=x.dtype, device=x.device)]


@register("identity")
def identity(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = ins[0] if ins else TOP
    return [x]


@register("stochastic_depth")
def stochastic_depth(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    """torchvision.ops.stochastic_depth：形状不变。"""
    x = ins[0] if ins and isinstance(ins[0], AbsTensor) else None
    return [x] if x is not None else [TOP]


@register("_assert")
def torch_assert(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    """torch._assert 只做运行时断言，不产生张量。"""
    return [None]
