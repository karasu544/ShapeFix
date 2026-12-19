"""其它算子：embedding、类型转换、size/numel、getattr、interpolate、RNN。"""

from __future__ import annotations

import math
from typing import Any

from shapefix.analysis.ops._common import dim_to_int, op_name, prod, to_int
from shapefix.analysis.registry import register
from shapefix.domain.value import TOP, AbsInt, AbsTensor, AbsTuple, AbsVal, Dim, dim_mul


def _first(ins: list[AbsVal]) -> AbsTensor | None:
    return ins[0] if ins and isinstance(ins[0], AbsTensor) else None


@register("embedding")
def embedding(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    """``(*indices) -> (*indices, embedding_dim)``。"""
    idx = _first(ins)
    if idx is None:
        return [TOP]
    dim: Dim | None = None
    if ctx.module is not None:
        ed = getattr(ctx.module, "embedding_dim", None)
        if ed is not None:
            dim = ctx.const(int(ed))
    elif len(ins) > 1 and isinstance(ins[1], AbsTensor) and ins[1].rank == 2:
        dim = ins[1].shape[1]
    if dim is None:
        return [TOP]
    return [AbsTensor(idx.shape + (dim,), dtype=None, device=idx.device)]


@register("embedding_bag")
def embedding_bag(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    """EmbeddingBag 当前未实现，交由分析器标记为未知算子。"""
    raise NotImplementedError("embedding_bag 当前未实现")


@register(
    "to",
    "type_as",
    "float",
    "half",
    "int",
    "long",
    "double",
    "bfloat16",
    "bool",
    "byte",
)
def to_dtype(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    if x is None:
        return [TOP]
    name = op_name(ctx)
    dtype = x.dtype
    device = x.device

    mapping = {
        "float": "torch.float32",
        "double": "torch.float64",
        "half": "torch.float16",
        "bfloat16": "torch.bfloat16",
        "int": "torch.int32",
        "long": "torch.int64",
        "bool": "torch.bool",
        "byte": "torch.uint8",
    }
    if name in mapping:
        dtype = mapping[name]
    elif name == "type_as":
        if len(ins) > 1 and isinstance(ins[1], AbsTensor):
            dtype = ins[1].dtype
    elif name == "to":
        dtype_arg = kwargs.get("dtype")
        dev_arg = kwargs.get("device")
        if len(args) > 1:
            a1 = args[1]
            if dtype_arg is None and not isinstance(a1, AbsTensor):
                dtype_arg = a1
            if dev_arg is None and len(args) > 2 and not isinstance(a1, AbsTensor):
                dev_arg = a1
        if dtype_arg is not None and not isinstance(dtype_arg, AbsTensor):
            s = str(dtype_arg)
            if s.startswith("torch."):
                dtype = s
        if dev_arg is not None:
            s = str(dev_arg)
            if "cpu" in s or "cuda" in s:
                device = s
    return [AbsTensor(x.shape, dtype, device)]


@register("size")
def size(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    """``x.size(dim) -> int``；``x.size() -> tuple``。"""
    x = _first(ins)
    if x is None or x.rank == 0:
        return [TOP]
    if len(args) > 1 and isinstance(args[1], int):
        return [AbsInt(x.shape[args[1] % x.rank])]
    return [AbsTuple(tuple(AbsInt(d) for d in x.shape))]


@register("numel")
def numel(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    if x is None:
        return [TOP]
    return [AbsInt(prod(x.shape, ctx))]


@register("dim")
def dim(ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any) -> list[AbsVal]:
    x = _first(ins)
    if x is None:
        return [TOP]
    return [AbsInt(ctx.const(x.rank))]


@register("getattr")
def getattr_(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    # 目标可能是 AbsTensor，也可能是 AbsTuple（如 torch.max 返回的命名元组）
    if not args or len(args) < 2:
        return [TOP]
    obj = args[0]
    name = args[1]
    if not isinstance(name, str):
        return [TOP]
    if isinstance(obj, AbsTuple):
        if name == "values" and len(obj.items) >= 1:
            return [obj.items[0]]
        if name == "indices" and len(obj.items) >= 2:
            return [obj.items[1]]
        return [TOP]
    if not isinstance(obj, AbsTensor):
        return [TOP]
    if name == "shape":
        return [AbsTuple(tuple(AbsInt(d) for d in obj.shape))]
    if name == "ndim":
        return [AbsInt(ctx.const(obj.rank))]
    if name == "T":
        return [AbsTensor(tuple(reversed(obj.shape)), obj.dtype, obj.device)]
    if name == "mT":
        if obj.rank < 2:
            return [TOP]
        sh = list(obj.shape)
        sh[-1], sh[-2] = sh[-2], sh[-1]
        return [AbsTensor(tuple(sh), obj.dtype, obj.device)]
    if name == "real":
        return [obj]
    return [TOP]


@register("item")
def item(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    return [AbsInt(TOP)]


@register("interpolate")
def interpolate(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    x = _first(ins)
    if x is None:
        return [TOP]
    spatial_rank = x.rank - 2
    if spatial_rank < 1:
        return [TOP]

    size = kwargs.get("size")
    scale = kwargs.get("scale_factor")
    if len(args) > 1 and size is None:
        size = args[1]
    if len(args) > 2 and scale is None:
        scale = args[2]
    if ctx.module is not None:
        mod_size = getattr(ctx.module, "size", None)
        mod_scale = getattr(ctx.module, "scale_factor", None)
        if mod_size is not None:
            size = mod_size
        if mod_scale is not None:
            scale = mod_scale

    if size is not None:
        vals: list[int | None]
        if isinstance(size, (tuple, list)):
            vals = [to_int(v) for v in size]
        else:
            v = to_int(size)
            vals = [v] * spatial_rank if v is not None else [None] * spatial_rank
        if len(vals) != spatial_rank or any(v is None for v in vals):
            return [TOP]
        out_sp = tuple(ctx.const(int(v)) for v in vals if v is not None)
    elif scale is not None:
        scales: list[Any]
        scales = list(scale) if isinstance(scale, (tuple, list)) else [scale] * spatial_rank
        if len(scales) != spatial_rank:
            return [TOP]
        sp: list[Dim] = []
        for i, sc in enumerate(scales):
            c = dim_to_int(x.shape[2 + i])
            sc_int = to_int(sc)
            if c is not None:
                scf = float(sc) if isinstance(sc, (int, float)) else None
                if scf is None:
                    sp.append(TOP)
                else:
                    sp.append(ctx.const(int(math.floor(c * scf))))
            elif sc_int is not None:
                sp.append(dim_mul(x.shape[2 + i], ctx.const(sc_int)))
            else:
                sp.append(TOP)
        out_sp = tuple(sp)
    else:
        return [TOP]

    return [AbsTensor(x.shape[:2] + out_sp, x.dtype, x.device)]


@register("lstm", "gru", "rnn")
def rnn(ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any) -> list[AbsVal]:
    """RNN/LSTM/GRU 形状复杂，当前未建模，交由分析器标记为未知算子。"""
    raise NotImplementedError("RNN/LSTM/GRU 当前未实现")
