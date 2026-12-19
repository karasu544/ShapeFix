"""逐元素算子：形状不变，或按广播规则合并。"""

from __future__ import annotations

from typing import Any

from shapefix.analysis.ops._common import broadcast, op_name, to_dim
from shapefix.analysis.registry import register
from shapefix.domain.value import TOP, AbsBool, AbsInt, AbsTensor, AbsVal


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
        # 标量 / 维度值之间的比较：保留成符号布尔约束（供断言与契约推断）
        name = op_name(ctx)
        if name in {"eq", "ne", "lt", "le", "gt", "ge"} and len(args) >= 2:
            return [
                AbsBool(
                    constraint=(
                        name,
                        to_dim(args[0], ctx),
                        to_dim(args[1], ctx),
                    )
                )
            ]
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
    """torch._assert 不产生张量；在契约推断中把条件记成假设。"""
    cond = args[0] if args else None
    if isinstance(cond, AbsBool) and cond.constraint is not None:
        ctx.assumptions.append(cond.constraint)
    elif cond is False:
        ctx.assumptions.append(("false",))
    return [None]
