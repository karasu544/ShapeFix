"""维度符号化：把追踪时得到的常量维度替换为形状变量。"""

from __future__ import annotations

from torch.fx import GraphModule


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


def lift_symbolic(gm: GraphModule, spec: list[tuple[str, ...]]) -> tuple[GraphModule, list[str]]:
    """TODO(W1): 维护 shape 变量表，把 placeholder 的常量维度提升为符号。

    返回 (处理后的图, 形状变量名列表)。
    """
    raise NotImplementedError
