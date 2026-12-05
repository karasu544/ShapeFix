"""算子转移函数注册表。

每个转移函数签名约定::

    fn(ins: list[AbsVal], args: tuple, kwargs: dict, ctx: AnalyzeContext) -> list[AbsVal]

``ins`` 是已经求值好的输入抽象值，``ctx`` 提供 ``nvars``、当前节点、错误收集等能力。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from shapefix.domain.value import AbsVal

TransferFn = Callable[..., list[AbsVal]]

TRANSFER: dict[str, TransferFn] = {}


def register(*names: str) -> Callable[[TransferFn], TransferFn]:
    """把同一个转移函数注册到多个 op 名下（如 ``aten::add`` 与 ``add``）。"""

    def decorator(fn: TransferFn) -> TransferFn:
        for name in names:
            if name in TRANSFER:
                raise ValueError(f"transfer for {name!r} already registered")
            TRANSFER[name] = fn
        return fn

    return decorator


def transfer_for(name: str) -> TransferFn:
    try:
        return TRANSFER[name]
    except KeyError:
        raise KeyError(f"no transfer function for {name!r}") from None


def normalize_op_name(target: Any) -> str:
    """把 fx 的 target 统一成字符串 op 名。

    TODO(W2): 处理 ``torch.ops.aten.add.Tensor``、``builtins.add``、``operator.add`` 等形态。
    """
    raise NotImplementedError
