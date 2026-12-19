"""模型加载与示例输入构造。"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch
from torch import nn


def load_model(target: str) -> nn.Module:
    path_str, _, class_name = target.rpartition(":")
    if not path_str:
        raise ValueError("target 格式应为 文件:类名")
    path = Path(path_str)
    spec = importlib.util.spec_from_file_location("_shapefix_target", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"无法加载 {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    obj = getattr(module, class_name, None)
    if obj is None:
        raise ValueError(f"{path} 中没有 {class_name}")
    model = obj() if isinstance(obj, type) else obj
    if not isinstance(model, nn.Module):
        raise ValueError(f"{class_name} 不是 nn.Module")
    return model


def concrete_shape(raw: str, symbol_default: int = 2) -> tuple[int, ...]:
    out: list[int] = []
    for token in raw.split(","):
        token = token.strip()
        if token:
            out.append(int(token) if token.isdigit() else symbol_default)
    return tuple(out)


def make_example_inputs(
    input_shapes: list[str], symbol_default: int = 2
) -> tuple[torch.Tensor, ...]:
    return tuple(torch.randn(*concrete_shape(s, symbol_default)) for s in input_shapes)
