"""维度符号化：把追踪时得到的常量维度替换为形状变量。"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from shapefix.domain.poly import Poly
from shapefix.domain.value import AbsTensor


def parse_shape_spec(raw: list[str]) -> list[tuple[str, ...]]:
    """解析 ``--input-shape``。

    约定：形如 ``"B,3,224,224"``，其中纯数字是常量，其它标识符是符号维度名。
    返回每个输入的形状描述，例如 ``[("B", "3", "224", "224")]``。
    """
    specs: list[tuple[str, ...]] = []
    for item in raw:
        parts = tuple(p.strip() for p in item.split(",") if p.strip())
        if not parts:
            raise ValueError(f"empty input shape: {item!r}")
        specs.append(parts)
    return specs


@dataclass(frozen=True)
class SymbolicSpec:
    var_names: tuple[str, ...]
    inputs: tuple[AbsTensor, ...]

    @property
    def nvars(self) -> int:
        return len(self.var_names)


def build_spec(raw: list[str], example_inputs: tuple[torch.Tensor, ...]) -> SymbolicSpec:
    """构造符号入口状态"""
    specs = parse_shape_spec(raw)
    if len(specs) != len(example_inputs):
        raise ValueError(f"expected {len(example_inputs)} specs, got {len(specs)}")

    # 第一遍：按首次出现顺序编号
    index: dict[str, int] = {}
    for shape in specs:
        for token in shape:
            if token.isdigit():
                continue
            if not token.isidentifier():
                raise ValueError(f"invalid dimension token: {token!r}")
            index.setdefault(token, len(index))

    nvars = len(index)

    # 第二遍：构造抽象张量
    inputs: list[AbsTensor] = []
    for shape, example in zip(specs, example_inputs, strict=True):
        if len(shape) != example.dim():
            raise ValueError(f"spec {shape} has {len(shape)} dims, tensor has {example.dim()}")
        dims = tuple(
            Poly.const(nvars, int(t)) if t.isdigit() else Poly.var(nvars, index[t]) for t in shape
        )
        inputs.append(AbsTensor(shape=dims, dtype=str(example.dtype), device=str(example.device)))

    return SymbolicSpec(tuple(index), tuple(inputs))
