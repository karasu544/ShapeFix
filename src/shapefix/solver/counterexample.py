"""反例：从 Z3 模型得到具体输入形状，并用真实 PyTorch 执行验证。

当前版本未实现反例生成与验证；数据结构保留供后续或外部扩展使用。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from shapefix.analysis.errors import ShapeError


@dataclass
class CounterExample:
    """一个具体反例的数据结构（当前仅保留类型定义）。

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
    """从错误约束求解具体输入形状；当前未实现。"""
    raise NotImplementedError("反例生成当前未实现")


def verify(
    example: CounterExample, module: object, input_shapes: list[tuple[int, ...]]
) -> CounterExample:
    """用真实 PyTorch 执行确认反例；当前未实现。"""
    raise NotImplementedError("反例验证当前未实现")
