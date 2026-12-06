"""算子转移函数注册表。

每个转移函数签名约定::

    fn(ins: list[AbsVal], args: tuple, kwargs: dict, ctx: AnalyzeContext) -> list[AbsVal]

``ins`` 是已经求值好的输入抽象值，``ctx`` 提供 ``nvars``、当前节点、错误收集等能力。
"""

from __future__ import annotations

from collections.abc import Callable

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


MODULE_OPS = {
    "Linear": "linear",
    "ReLU": "relu",
    "Dropout": "dropout",
    "Flatten": "flatten",
    "Conv2d": "conv2d",
    "BatchNorm2d": "batch_norm",
    "LayerNorm": "layer_norm",
    "MaxPool2d": "max_pool2d",
}


def normalize_op_name(node, gm) -> str:
    if node.op == "call_method":
        return node.target
    if node.op == "call_function":
        return getattr(node.target, "__name__", str(node.target))
    if node.op == "call_module":
        cls = type(gm.get_submodule(node.target)).__name__
        return MODULE_OPS.get(cls, cls)
    raise ValueError(f"unsupported node op: {node.op}")
