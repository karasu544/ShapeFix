"""卷积类算子。"""

from __future__ import annotations

from typing import Any

from shapefix.analysis.errors import ErrKind
from shapefix.analysis.ops._common import (
    check_dim_eq,
    dim_to_int,
    emit,
    int_tuple,
    spatial_out,
    to_int,
)
from shapefix.analysis.registry import register
from shapefix.domain.value import TOP, AbsTensor, AbsVal, Dim, dim_add, dim_mul


def _first(ins: list[AbsVal]) -> AbsTensor | None:
    return ins[0] if ins and isinstance(ins[0], AbsTensor) else None


@register("conv1d", "conv2d", "conv3d")
def conv(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    """检查输入通道数与权重通道数一致，计算空间维输出大小。"""
    x = _first(ins)
    if x is None:
        return [TOP]
    ndim = x.rank - 2
    if ndim not in (1, 2, 3):
        emit(ctx, ErrKind.RANK, f"卷积输入的秩 {x.rank} 不支持", op="conv")
        return [TOP]

    mod = ctx.module
    if mod is not None:
        in_ch_raw = getattr(mod, "in_channels", None)
        out_ch_raw = getattr(mod, "out_channels", None)
        kernel_raw = getattr(mod, "kernel_size", None)
        stride_raw = getattr(mod, "stride", 1)
        padding_raw = getattr(mod, "padding", 0)
        dilation_raw = getattr(mod, "dilation", 1)
        groups = to_int(getattr(mod, "groups", 1)) or 1
    else:
        weight = ins[1] if len(ins) > 1 and isinstance(ins[1], AbsTensor) else None
        if weight is None:
            return [TOP]
        groups = to_int(kwargs.get("groups", args[6] if len(args) > 6 else 1)) or 1
        out_ch_raw = weight.shape[0]
        in_ch_raw = dim_mul(weight.shape[1], ctx.const(groups))
        kernel_raw = tuple(dim_to_int(d) for d in weight.shape[2:])
        stride_raw = kwargs.get("stride", args[3] if len(args) > 3 else 1)
        padding_raw = kwargs.get("padding", args[4] if len(args) > 4 else 0)
        dilation_raw = kwargs.get("dilation", args[5] if len(args) > 5 else 1)

    in_ch_dim: Dim = ctx.const(in_ch_raw) if isinstance(in_ch_raw, int) else (in_ch_raw or TOP)
    out_ch_dim: Dim = ctx.const(out_ch_raw) if isinstance(out_ch_raw, int) else (out_ch_raw or TOP)
    check_dim_eq(
        ctx,
        x.shape[1],
        in_ch_dim,
        ErrKind.DIM,
        f"输入通道 {x.shape[1]} != 权重期望 {in_ch_dim}",
        op="conv",
    )

    if isinstance(kernel_raw, int):
        k_tuple: tuple[int, ...] = (kernel_raw,) * ndim
    elif isinstance(kernel_raw, (tuple, list)):
        vals = [to_int(v) for v in kernel_raw]
        k_tuple = tuple(v for v in vals if v is not None)
        if len(k_tuple) != ndim:
            return [AbsTensor((x.shape[0], out_ch_dim, *((TOP,) * ndim)), x.dtype, x.device)]
    else:
        return [AbsTensor((x.shape[0], out_ch_dim, *((TOP,) * ndim)), x.dtype, x.device)]

    same = False
    if isinstance(padding_raw, str):
        if padding_raw == "valid":
            p_tuple: tuple[int, ...] | None = (0,) * ndim
        elif padding_raw == "same":
            p_tuple = (0,) * ndim
            same = True
        else:
            return [AbsTensor((x.shape[0], out_ch_dim, *((TOP,) * ndim)), x.dtype, x.device)]
    else:
        p_tuple = int_tuple(padding_raw, ndim, 0)

    s_tuple = int_tuple(stride_raw, ndim, 1)
    d_tuple = int_tuple(dilation_raw, ndim, 1)

    out_sp: tuple[Dim, ...]
    if p_tuple is None or s_tuple is None or d_tuple is None:
        out_sp = (TOP,) * ndim
    elif same:
        out_sp = x.shape[2:]
    else:
        out_sp = tuple(
            spatial_out(x.shape[2 + i], k_tuple[i], s_tuple[i], p_tuple[i], d_tuple[i], ctx)
            for i in range(ndim)
        )

    return [AbsTensor((x.shape[0], out_ch_dim, *out_sp), x.dtype, x.device)]


def _transpose_out(dim: Dim, k: int, s: int, p: int, dil: int, opad: int, ctx: Any) -> Dim:
    c = dim_to_int(dim)
    if c is not None:
        return ctx.const((c - 1) * s - 2 * p + dil * (k - 1) + opad + 1)
    if s == 1 and p == 0 and opad == 0:
        return dim_add(dim, ctx.const(dil * (k - 1)))
    return TOP


@register("conv_transpose1d", "conv_transpose2d", "conv_transpose3d")
def conv_transpose(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    if x is None:
        return [TOP]
    ndim = x.rank - 2
    if ndim not in (1, 2, 3):
        emit(ctx, ErrKind.RANK, f"转置卷积输入的秩 {x.rank} 不支持", op="conv_transpose")
        return [TOP]

    mod = ctx.module
    if mod is not None:
        in_ch_raw = getattr(mod, "in_channels", None)
        out_ch_raw = getattr(mod, "out_channels", None)
        kernel_raw = getattr(mod, "kernel_size", None)
        stride_raw = getattr(mod, "stride", 1)
        padding_raw = getattr(mod, "padding", 0)
        opad_raw = getattr(mod, "output_padding", 0)
        dilation_raw = getattr(mod, "dilation", 1)
        groups = to_int(getattr(mod, "groups", 1)) or 1
    else:
        weight = ins[1] if len(ins) > 1 and isinstance(ins[1], AbsTensor) else None
        if weight is None:
            return [TOP]
        groups = to_int(kwargs.get("groups", args[6] if len(args) > 6 else 1)) or 1
        in_ch_raw = weight.shape[0]
        out_ch_raw = dim_mul(weight.shape[1], ctx.const(groups))
        kernel_raw = tuple(dim_to_int(d) for d in weight.shape[2:])
        stride_raw = kwargs.get("stride", args[3] if len(args) > 3 else 1)
        padding_raw = kwargs.get("padding", args[4] if len(args) > 4 else 0)
        opad_raw = kwargs.get("output_padding", args[5] if len(args) > 5 else 0)
        dilation_raw = kwargs.get("dilation", args[7] if len(args) > 7 else 1)

    in_ch_dim: Dim = ctx.const(in_ch_raw) if isinstance(in_ch_raw, int) else (in_ch_raw or TOP)
    out_ch_dim: Dim = ctx.const(out_ch_raw) if isinstance(out_ch_raw, int) else (out_ch_raw or TOP)
    check_dim_eq(
        ctx,
        x.shape[1],
        in_ch_dim,
        ErrKind.DIM,
        f"输入通道 {x.shape[1]} != 权重期望 {in_ch_dim}",
        op="conv_transpose",
    )

    if isinstance(kernel_raw, int):
        k_tuple: tuple[int, ...] = (kernel_raw,) * ndim
    elif isinstance(kernel_raw, (tuple, list)):
        vals = [to_int(v) for v in kernel_raw]
        k_tuple = tuple(v for v in vals if v is not None)
        if len(k_tuple) != ndim:
            return [AbsTensor((x.shape[0], out_ch_dim, *((TOP,) * ndim)), x.dtype, x.device)]
    else:
        return [AbsTensor((x.shape[0], out_ch_dim, *((TOP,) * ndim)), x.dtype, x.device)]

    s_tuple = int_tuple(stride_raw, ndim, 1)
    p_tuple = int_tuple(padding_raw, ndim, 0)
    opad_tuple = int_tuple(opad_raw, ndim, 0)
    d_tuple = int_tuple(dilation_raw, ndim, 1)
    out_sp: tuple[Dim, ...]
    if p_tuple is None or s_tuple is None or opad_tuple is None or d_tuple is None:
        out_sp = (TOP,) * ndim
    else:
        out_sp = tuple(
            _transpose_out(
                x.shape[2 + i], k_tuple[i], s_tuple[i], p_tuple[i], d_tuple[i], opad_tuple[i], ctx
            )
            for i in range(ndim)
        )
    return [AbsTensor((x.shape[0], out_ch_dim, *out_sp), x.dtype, x.device)]
