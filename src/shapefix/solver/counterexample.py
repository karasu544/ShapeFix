"""反例：从 Z3 模型得到具体输入形状，并用真实 PyTorch 执行验证。"""

from __future__ import annotations

from dataclasses import dataclass, field

from shapefix.analysis.errors import ShapeError


@dataclass
class CounterExample:
    """一个具体反例。

    ``assignment`` 是形状变量的取值，例如 ``{"B": 1, "S": 128}``；
    ``shape`` 是据此算出的出错张量形状。
    """

    error: ShapeError
    assignment: dict[str, int] = field(default_factory=dict)
    shape: tuple[int, ...] | None = None
    verified: bool | None = None  # True=真实执行报错，False=没报错
    actual_error: str | None = None


def generate(
    error: ShapeError, var_names: list[str], *, minimize: bool = True
) -> CounterExample | None:
    """TODO(W3): 求解 -> 取模型 -> 映射为具体形状。不可满足返回 None。"""
    raise NotImplementedError("W3")


def verify(
    example: CounterExample, module: object, input_shapes: list[tuple[int, ...]]
) -> CounterExample:
    """TODO(W3): 用真实 PyTorch 执行，确认反例确实触发异常。"""
    raise NotImplementedError("W3")
