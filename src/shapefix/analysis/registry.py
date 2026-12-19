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
    "Identity": "identity",
    "ReLU": "relu",
    "ReLU6": "relu6",
    "LeakyReLU": "leaky_relu",
    "GELU": "gelu",
    "SiLU": "silu",
    "Tanh": "tanh",
    "Sigmoid": "sigmoid",
    "ELU": "elu",
    "Hardswish": "hardswish",
    "PReLU": "prelu",
    "Softmax": "softmax",
    "LogSoftmax": "log_softmax",
    "Dropout": "dropout",
    "Dropout2d": "dropout",
    "Dropout3d": "dropout",
    "Flatten": "flatten",
    "Conv1d": "conv1d",
    "Conv2d": "conv2d",
    "Conv3d": "conv3d",
    "ConvTranspose1d": "conv_transpose1d",
    "ConvTranspose2d": "conv_transpose2d",
    "ConvTranspose3d": "conv_transpose3d",
    "BatchNorm1d": "batch_norm",
    "BatchNorm2d": "batch_norm",
    "BatchNorm3d": "batch_norm",
    "LayerNorm": "layer_norm",
    "GroupNorm": "group_norm",
    "InstanceNorm1d": "instance_norm",
    "InstanceNorm2d": "instance_norm",
    "InstanceNorm3d": "instance_norm",
    "MaxPool1d": "max_pool1d",
    "MaxPool2d": "max_pool2d",
    "MaxPool3d": "max_pool3d",
    "AvgPool1d": "avg_pool1d",
    "AvgPool2d": "avg_pool2d",
    "AvgPool3d": "avg_pool3d",
    "AdaptiveAvgPool1d": "adaptive_avg_pool1d",
    "AdaptiveAvgPool2d": "adaptive_avg_pool2d",
    "AdaptiveAvgPool3d": "adaptive_avg_pool3d",
    "AdaptiveMaxPool1d": "adaptive_max_pool1d",
    "AdaptiveMaxPool2d": "adaptive_max_pool2d",
    "AdaptiveMaxPool3d": "adaptive_max_pool3d",
    "Embedding": "embedding",
    "EmbeddingBag": "embedding_bag",
    "Upsample": "interpolate",
    "MultiheadAttention": "multi_head_attention_forward",
    "LSTM": "lstm",
    "GRU": "gru",
    "RNN": "rnn",
}

OP_ALIASES = {
    "truediv": "div",
    "true_divide": "div",
    "divide": "div",
    "multiply": "mul",
    "subtract": "sub",
    "negative": "neg",
    "absolute": "abs",
    "concat": "cat",
    "constant_pad_nd": "pad",
    "iadd": "add",
    "isub": "sub",
    "imul": "mul",
    "itruediv": "div",
}


def normalize_op_name(node, gm) -> str:
    if node.op == "call_method":
        name = node.target
    elif node.op == "call_function":
        name = getattr(node.target, "__name__", str(node.target))
    elif node.op == "call_module":
        cls = type(gm.get_submodule(node.target)).__name__
        name = MODULE_OPS.get(cls, cls)
    else:
        raise ValueError(f"unsupported node op: {node.op}")

    name = OP_ALIASES.get(name, name)
    # 原地算子（add_ / relu_ / view_ ...）形状语义与原地版本相同
    if name not in TRANSFER and name.endswith("_"):
        base = name[:-1]
        base = OP_ALIASES.get(base, base)
        if base in TRANSFER:
            name = base
    return name
