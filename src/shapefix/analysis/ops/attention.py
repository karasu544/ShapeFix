"""注意力类算子。"""

from __future__ import annotations

from typing import Any

from shapefix.analysis.registry import register
from shapefix.domain.value import AbsVal


@register("scaled_dot_product_attention")
def sdpa(
    ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any
) -> list[AbsVal]:
    """检查 ``(..., L, E)`` 与 ``(..., S, E)`` 的 E 相等。"""
    raise NotImplementedError("W2")


@register("multi_head_attention_forward")
def mha(ins: list[AbsVal], args: tuple[Any, ...], kwargs: dict[str, Any], ctx: Any) -> list[AbsVal]:
    """TODO(W2): 参数极多，先覆盖 batch-first 的常见路径。"""
    raise NotImplementedError("W2")
