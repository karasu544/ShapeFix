"""修复编辑：模块参数修改与源码中的形状修改。"""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass
from typing import Any

from torch import nn

# ---------------------------------------------------------------------------
# 编辑类型
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModuleEdit:
    """修改模块的维度参数，例如 ``Linear.in_features``。

    这类修改会改变参数形状，通常需要重新初始化/训练。
    """

    kind: str
    module_path: str
    new_value: int
    risk: int = 4

    def describe(self) -> str:
        attr = {
            "linear_in": "in_features",
            "linear_out": "out_features",
            "conv_in": "in_channels",
            "conv_out": "out_channels",
        }.get(self.kind, self.kind)
        return f"{self.module_path}.{attr} -> {self.new_value}"


@dataclass(frozen=True)
class ViewEdit:
    """修改 forward 中 view/reshape 的目标形状。"""

    lineno: int
    col_offset: int
    kind: str
    arg_path: tuple[int, ...] = ()
    new_value: int | None = None
    risk: int = 2

    def describe(self) -> str:
        where = f"forward:{self.lineno}"
        if self.kind == "constant_minus_one":
            return f"{where} view/reshape target constant -> -1"
        if self.kind == "constant_value":
            return f"{where} view/reshape target constant -> {self.new_value}"
        if self.kind == "batch_minus_one":
            return f"{where} view/reshape target -> (size(0), -1)"
        return f"{where} {self.kind}"


Edit = ModuleEdit | ViewEdit
# 兼容旧名称
Transform = Edit


# ---------------------------------------------------------------------------
# AST 定位与源码编辑
# ---------------------------------------------------------------------------


def find_call(fdef: ast.FunctionDef, lineno: int, col_offset: int) -> ast.Call | None:
    for node in ast.walk(fdef):
        if (
            isinstance(node, ast.Call)
            and getattr(node, "lineno", None) == lineno
            and getattr(node, "col_offset", None) == col_offset
        ):
            return node
    return None


def _target_dim_nodes(call: ast.Call) -> list[tuple[ast.expr, tuple[int, ...]]]:
    """返回方法调用 view/reshape 的目标维度节点与相对 call.args 的路径。"""
    if not isinstance(call.func, ast.Attribute) or call.func.attr not in ("view", "reshape"):
        raise ValueError("仅支持 tensor.view/reshape 方法调用")
    nodes = list(call.args)
    if len(nodes) == 1 and isinstance(nodes[0], (ast.Tuple, ast.List)):
        return [(el, (0, i)) for i, el in enumerate(nodes[0].elts)]
    return [(node, (i,)) for i, node in enumerate(nodes)]


def _apply_constant(call: ast.Call, path: tuple[int, ...], value: int) -> None:
    container: Any = call.args
    node: Any = None
    for depth, idx in enumerate(path):
        if depth == len(path) - 1:
            node = container[idx]
            container[idx] = ast.Constant(value=value)
            return
        node = container[idx]
        if isinstance(node, (ast.Tuple, ast.List)):
            container = node.elts
        else:
            raise ValueError("无法定位 view/reshape 目标常量")


def _apply_batch_minus_one(call: ast.Call) -> None:
    if not isinstance(call.func, ast.Attribute):
        raise ValueError("batch_minus_one 只支持方法调用")
    receiver = copy.deepcopy(call.func.value)
    size_call = ast.Call(
        func=ast.Attribute(value=receiver, attr="size", ctx=ast.Load()),
        args=[ast.Constant(value=0)],
        keywords=[],
    )
    neg_one = ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=1))
    call.args = [size_call, neg_one]


def _conflict(a: Edit, b: Edit) -> bool:
    if isinstance(a, ModuleEdit) and isinstance(b, ModuleEdit):
        return a.module_path == b.module_path and a.kind == b.kind and a.new_value != b.new_value
    if isinstance(a, ViewEdit) and isinstance(b, ViewEdit):
        if (a.lineno, a.col_offset) != (b.lineno, b.col_offset):
            return False
        if "batch_minus_one" in (a.kind, b.kind):
            return True
        if a.kind in ("constant_minus_one", "constant_value") and b.kind in (
            "constant_minus_one",
            "constant_value",
        ):
            return a.arg_path == b.arg_path and a.new_value != b.new_value
    return False


def edits_conflict(edits: list[Edit]) -> bool:
    for i, a in enumerate(edits):
        for b in edits[i + 1 :]:
            if _conflict(a, b):
                return True
    return False


def apply_view_edits(fdef: ast.FunctionDef, edits: list[ViewEdit]) -> ast.FunctionDef:
    """在 forward AST 上应用 view/reshape 目标修改。"""
    new_fdef = copy.deepcopy(fdef)
    by_site: dict[tuple[int, int], list[ViewEdit]] = {}
    for edit in edits:
        by_site.setdefault((edit.lineno, edit.col_offset), []).append(edit)

    for (lineno, col), site_edits in by_site.items():
        call = find_call(new_fdef, lineno, col)
        if call is None:
            raise ValueError(f"找不到 forward:{lineno}:{col} 的调用")
        if any(e.kind == "batch_minus_one" for e in site_edits):
            if len(site_edits) > 1:
                raise ValueError("batch_minus_one 不能与同位置其它修改组合")
            _apply_batch_minus_one(call)
            continue
        for edit in site_edits:
            if edit.kind == "constant_minus_one":
                _apply_constant(call, edit.arg_path, -1)
            elif edit.kind == "constant_value":
                if edit.new_value is None:
                    raise ValueError("constant_value 缺少新值")
                _apply_constant(call, edit.arg_path, edit.new_value)
            else:
                raise ValueError(f"未知的 ViewEdit kind: {edit.kind}")
    ast.fix_missing_locations(new_fdef)
    return new_fdef


# ---------------------------------------------------------------------------
# 模块编辑应用
# ---------------------------------------------------------------------------


def _new_module(module: nn.Module, in_value: int | None, out_value: int | None) -> nn.Module:
    if isinstance(module, nn.Linear):
        if in_value is not None:
            module.in_features = in_value
        if out_value is not None:
            module.out_features = out_value
        new_linear = nn.Linear(
            module.in_features, module.out_features, bias=module.bias is not None
        )
        return new_linear.to(device=module.weight.device, dtype=module.weight.dtype)
    if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        if in_value is not None:
            module.in_channels = in_value
        if out_value is not None:
            module.out_channels = out_value
        cls = type(module)
        kwargs: dict[str, Any] = {
            "in_channels": module.in_channels,
            "out_channels": module.out_channels,
            "kernel_size": module.kernel_size,
            "stride": module.stride,
            "padding": module.padding,
            "dilation": module.dilation,
            "groups": module.groups,
            "bias": module.bias is not None,
        }
        if hasattr(module, "padding_mode"):
            kwargs["padding_mode"] = module.padding_mode
        new_conv = cls(**kwargs)
        return new_conv.to(device=module.weight.device, dtype=module.weight.dtype)
    raise ValueError(f"暂不支持修改 {type(module).__name__} 的维度参数")


def _replace_submodule(root: nn.Module, path: str, new: nn.Module) -> None:
    parent_path, _, name = path.rpartition(".")
    parent = root.get_submodule(parent_path) if parent_path else root
    if isinstance(parent, (nn.ModuleList, nn.Sequential)) and name.isdigit():
        parent[int(name)] = new
    else:
        setattr(parent, name, new)


def apply_module_edits(model: nn.Module, edits: list[ModuleEdit]) -> nn.Module:
    """在模型副本上应用模块维度修改。"""
    new_model = copy.deepcopy(model)
    grouped: dict[str, dict[str, int]] = {}
    for edit in edits:
        grouped.setdefault(edit.module_path, {})[edit.kind] = edit.new_value
    for path, values in grouped.items():
        module = new_model.get_submodule(path)
        in_value = values.get("linear_in", values.get("conv_in"))
        out_value = values.get("linear_out", values.get("conv_out"))
        new_module = _new_module(module, in_value, out_value)
        _replace_submodule(new_model, path, new_module)
    return new_model


def apply_edits(
    model: nn.Module, fdef: ast.FunctionDef, edits: list[Edit]
) -> tuple[nn.Module, ast.FunctionDef]:
    module_edits = [e for e in edits if isinstance(e, ModuleEdit)]
    view_edits = [e for e in edits if isinstance(e, ViewEdit)]
    new_model = apply_module_edits(model, module_edits) if module_edits else model
    new_fdef = apply_view_edits(fdef, view_edits) if view_edits else fdef
    return new_model, new_fdef
