"""注意力类算子。"""

from __future__ import annotations

from typing import Any

from shapefix.analysis.errors import ErrKind
from shapefix.analysis.ops._common import broadcast, check_dim_eq, emit
from shapefix.analysis.registry import register
from shapefix.domain.value import TOP, AbsTensor, AbsTuple, AbsVal


@register("scaled_dot_product_attention")
def sdpa(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    """``(..., L, E)``、``(..., S, E)``、``(..., S, Ev)`` -> ``(..., L, Ev)``。"""
    if len(ins) < 3:
        return [TOP]
    q, k, v = ins[0], ins[1], ins[2]
    if not (isinstance(q, AbsTensor) and isinstance(k, AbsTensor) and isinstance(v, AbsTensor)):
        return [TOP]
    if q.rank < 2 or k.rank < 2 or v.rank < 2:
        emit(ctx, ErrKind.RANK, "SDPA 输入秩必须 >= 2", op="scaled_dot_product_attention")
        return [TOP]

    check_dim_eq(
        ctx,
        q.shape[-1],
        k.shape[-1],
        ErrKind.DIM,
        f"SDPA 的 E 维 {q.shape[-1]} != {k.shape[-1]}",
        op="scaled_dot_product_attention",
    )
    check_dim_eq(
        ctx,
        k.shape[-2],
        v.shape[-2],
        ErrKind.DIM,
        f"SDPA 的 S 维 {k.shape[-2]} != {v.shape[-2]}",
        op="scaled_dot_product_attention",
    )

    batch = broadcast(q.shape[:-2], k.shape[:-2], ctx)
    batch = broadcast(batch, v.shape[:-2], ctx)
    out = batch + (q.shape[-2], v.shape[-1])
    return [AbsTensor(out, q.dtype, q.device)]


@register("multi_head_attention_forward")
def mha(ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any) -> list[AbsVal]:
    """``nn.MultiheadAttention`` 的形状规则（batch_first / need_weights）。"""
    tensors = [t for t in ins if isinstance(t, AbsTensor)]
    if len(tensors) < 3:
        return [TOP]
    q, k, v = tensors[0], tensors[1], tensors[2]
    if q.rank < 3 or k.rank < 3 or v.rank < 3:
        emit(ctx, ErrKind.RANK, "MHA 输入秩必须 >= 3", op="multi_head_attention_forward")
        return [TOP]

    mod = ctx.module
    batch_first = bool(getattr(mod, "batch_first", False)) if mod is not None else False
    need_weights = kwargs.get("need_weights", True)
    if not isinstance(need_weights, bool):
        need_weights = True

    if batch_first:
        # q: (N, L, E), k/v: (N, S, E)
        check_dim_eq(
            ctx,
            q.shape[2],
            k.shape[2],
            ErrKind.DIM,
            "MHA 的 E 维不一致",
            op="multi_head_attention_forward",
        )
        check_dim_eq(
            ctx,
            k.shape[2],
            v.shape[2],
            ErrKind.DIM,
            "MHA 的 E 维不一致",
            op="multi_head_attention_forward",
        )
        check_dim_eq(
            ctx,
            q.shape[0],
            k.shape[0],
            ErrKind.DIM,
            "MHA 的 batch 维不一致",
            op="multi_head_attention_forward",
        )
        check_dim_eq(
            ctx,
            k.shape[0],
            v.shape[0],
            ErrKind.DIM,
            "MHA 的 batch 维不一致",
            op="multi_head_attention_forward",
        )
        check_dim_eq(
            ctx,
            k.shape[1],
            v.shape[1],
            ErrKind.DIM,
            "MHA 的 S 维不一致",
            op="multi_head_attention_forward",
        )
        n, tgt_len, s = q.shape[0], q.shape[1], k.shape[1]
    else:
        # q: (L, N, E), k/v: (S, N, E)
        check_dim_eq(
            ctx,
            q.shape[2],
            k.shape[2],
            ErrKind.DIM,
            "MHA 的 E 维不一致",
            op="multi_head_attention_forward",
        )
        check_dim_eq(
            ctx,
            k.shape[2],
            v.shape[2],
            ErrKind.DIM,
            "MHA 的 E 维不一致",
            op="multi_head_attention_forward",
        )
        check_dim_eq(
            ctx,
            q.shape[1],
            k.shape[1],
            ErrKind.DIM,
            "MHA 的 batch 维不一致",
            op="multi_head_attention_forward",
        )
        check_dim_eq(
            ctx,
            k.shape[1],
            v.shape[1],
            ErrKind.DIM,
            "MHA 的 batch 维不一致",
            op="multi_head_attention_forward",
        )
        check_dim_eq(
            ctx,
            k.shape[0],
            v.shape[0],
            ErrKind.DIM,
            "MHA 的 S 维不一致",
            op="multi_head_attention_forward",
        )
        n, tgt_len, s = q.shape[1], q.shape[0], k.shape[0]

    out = AbsTensor(q.shape, q.dtype, q.device)
    if not need_weights:
        return [AbsTuple((out, None))]
    weights = AbsTensor((n, tgt_len, s), q.dtype, q.device)
    return [AbsTuple((out, weights))]
