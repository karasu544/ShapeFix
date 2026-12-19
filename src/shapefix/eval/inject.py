"""bug 注入：把一个正确模型改造成带形状错误的版本。

当前已实现的注入类型
--------------------
- 修改 ``Linear.in_features``；
- 修改 ``Conv.in_channels``；
- 修改 ``view/reshape`` 的目标常量；
- 删除显式 ``matmul`` 参数上的 ``transpose``；
- 反转一个 ``if`` 条件。

``BugKind`` 中还保留 ``drop_unsqueeze``、``swap_permute``、``wrong_cat_dim``、
``wrong_batch`` 等后续注入类型；当前修复器还没有对应候选，调用这些类型会抛出
``NotImplementedError``。
"""

from __future__ import annotations

import ast
import copy
import inspect
import linecache
import textwrap
import types
from collections.abc import Callable
from enum import StrEnum
from typing import Any

import torch
from torch import nn


class BugKind(StrEnum):
    DROP_UNSQUEEZE = "drop_unsqueeze"
    SWAP_PERMUTE = "swap_permute"
    WRONG_RESHAPE = "wrong_reshape"
    WRONG_IN_FEATURES = "wrong_in_features"
    WRONG_CHANNELS = "wrong_channels"
    WRONG_CAT_DIM = "wrong_cat_dim"
    DROP_TRANSPOSE = "drop_transpose"
    WRONG_BATCH = "wrong_batch"
    WRONG_GUARD = "wrong_guard"


BUG_KINDS: tuple[BugKind, ...] = tuple(BugKind)

# 当前评测阶段实现的注入类型；其余类型保留在枚举中，后续再补。
SUPPORTED_BUG_KINDS: tuple[BugKind, ...] = (
    BugKind.WRONG_IN_FEATURES,
    BugKind.WRONG_CHANNELS,
    BugKind.WRONG_RESHAPE,
    BugKind.DROP_TRANSPOSE,
    BugKind.WRONG_GUARD,
)


def _replace_first(
    module: nn.Module,
    predicate: Callable[[nn.Module], bool],
    build: Callable[[nn.Module], nn.Module],
) -> bool:
    for name, child in module.named_modules():
        if not name or not predicate(child):
            continue
        if "." in name:
            parent_path, attr = name.rsplit(".", 1)
            parent = module.get_submodule(parent_path)
        else:
            parent = module
            attr = name
        setattr(parent, attr, build(child))
        return True
    return False


def _inject_linear(module: nn.Module, seed: int) -> nn.Module:
    new_module = copy.deepcopy(module)

    def build(child: nn.Module) -> nn.Module:
        assert isinstance(child, nn.Linear)
        wrong_in = child.in_features + max(1, child.in_features)
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            return nn.Linear(
                wrong_in,
                child.out_features,
                bias=child.bias is not None,
                device=child.weight.device,
                dtype=child.weight.dtype,
            )

    if not _replace_first(new_module, lambda child: isinstance(child, nn.Linear), build):
        raise NotImplementedError("模型中找不到 Linear，无法注入 WRONG_IN_FEATURES")
    return new_module


def _inject_conv(module: nn.Module, seed: int) -> nn.Module:
    new_module = copy.deepcopy(module)

    def build(child: nn.Module) -> nn.Module:
        assert isinstance(child, (nn.Conv1d, nn.Conv2d, nn.Conv3d))
        wrong_in = child.in_channels + max(1, child.groups)
        conv_cls: Any = type(child)
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            return conv_cls(
                wrong_in,
                child.out_channels,
                kernel_size=child.kernel_size,
                stride=child.stride,
                padding=child.padding,
                dilation=child.dilation,
                groups=child.groups,
                bias=child.bias is not None,
                padding_mode=child.padding_mode,
            )

    if not _replace_first(
        new_module,
        lambda child: isinstance(child, (nn.Conv1d, nn.Conv2d, nn.Conv3d)),
        build,
    ):
        raise NotImplementedError("模型中找不到 Conv，无法注入 WRONG_CHANNELS")
    return new_module


def _inject_forward(
    module: nn.Module,
    mutator: Callable[[ast.FunctionDef], bool],
    label: str,
    seed: int,
) -> nn.Module:
    func = getattr(module.forward, "__func__", module.forward)
    try:
        src = inspect.getsource(func)
    except (OSError, TypeError) as exc:
        raise NotImplementedError(f"无法读取 {label} 的 forward 源码") from exc
    tree = ast.parse(textwrap.dedent(src))
    fdef = next(
        (node for node in tree.body if isinstance(node, ast.FunctionDef)),
        None,
    )
    if fdef is None or not mutator(fdef):
        raise NotImplementedError(f"无法在 {label} 中注入对应错误")

    ast.fix_missing_locations(fdef)
    module_node = ast.Module(body=[fdef], type_ignores=[])
    new_src = ast.unparse(fdef)
    filename = f"<shapefix_inject_{label}_{id(module)}_{seed}>"
    code = compile(module_node, filename, "exec")
    namespace = dict(getattr(func, "__globals__", {}))
    exec(code, namespace)
    new_func = namespace[fdef.name]
    linecache.cache[filename] = (len(new_src), None, new_src.splitlines(True), filename)

    new_module = copy.deepcopy(module)
    new_module.forward = types.MethodType(new_func, new_module)
    return new_module


def _mutate_view_target(fdef: ast.FunctionDef) -> bool:
    for node in ast.walk(fdef):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        if not isinstance(node.func, ast.Attribute) or node.func.attr not in ("view", "reshape"):
            continue
        target = node.args[-1]
        value: int | None = None
        if (
            isinstance(target, ast.Constant)
            and isinstance(target.value, int)
            and not isinstance(target.value, bool)
        ):
            value = target.value
        elif (
            isinstance(target, ast.UnaryOp)
            and isinstance(target.op, ast.USub)
            and isinstance(target.operand, ast.Constant)
            and isinstance(target.operand.value, int)
        ):
            value = -target.operand.value
        if value is not None:
            node.args[-1] = ast.Constant(1 if value == -1 else value + 1)
            return True
    return False


def _mutate_drop_transpose(fdef: ast.FunctionDef) -> bool:
    for node in ast.walk(fdef):
        if not isinstance(node, ast.Call):
            continue
        if not (isinstance(node.func, ast.Attribute) and node.func.attr in ("matmul", "bmm", "mm")):
            continue
        for index, arg in enumerate(node.args):
            if (
                isinstance(arg, ast.Call)
                and isinstance(arg.func, ast.Attribute)
                and arg.func.attr == "transpose"
            ):
                node.args[index] = arg.func.value
                return True
    return False


def _mutate_guard(fdef: ast.FunctionDef) -> bool:
    for node in ast.walk(fdef):
        if isinstance(node, ast.If):
            node.test = ast.UnaryOp(op=ast.Not(), operand=node.test)
            return True
    return False


def inject(module: Any, kind: BugKind, seed: int = 0) -> Any:
    """返回注入后的模型副本。

    当前实现支持 Linear 输入维度、Conv 输入通道、view/reshape 目标、
    显式 matmul 参数上的 transpose 以及 if guard 的注入。
    """
    if kind == BugKind.WRONG_IN_FEATURES:
        return _inject_linear(module, seed)
    if kind == BugKind.WRONG_CHANNELS:
        return _inject_conv(module, seed)
    if kind == BugKind.WRONG_RESHAPE:
        return _inject_forward(module, _mutate_view_target, kind.value, seed)
    if kind == BugKind.DROP_TRANSPOSE:
        return _inject_forward(module, _mutate_drop_transpose, kind.value, seed)
    if kind == BugKind.WRONG_GUARD:
        return _inject_forward(module, _mutate_guard, kind.value, seed)
    raise NotImplementedError(f"暂不支持的 bug 注入类型: {kind}")
