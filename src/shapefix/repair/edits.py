"""修复编辑：模块参数修改与源码中的形状修改。"""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass
from typing import Any

import torch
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
    new_value: int | tuple[int, ...]
    risk: int = 4

    def describe(self) -> str:
        attr = {
            "linear_in": "in_features",
            "linear_out": "out_features",
            "conv_in": "in_channels",
            "conv_out": "out_channels",
            "batchnorm_features": "num_features",
            "layernorm_shape": "normalized_shape",
            "embedding_dim": "embedding_dim",
        }.get(self.kind, self.kind)
        value = (
            "(" + ", ".join(str(v) for v in self.new_value) + ")"
            if isinstance(self.new_value, tuple)
            else str(self.new_value)
        )
        return f"{self.module_path}.{attr} -> {value}"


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


@dataclass(frozen=True)
class GuardEdit:
    """修改 ``if`` 条件（当前只支持取反，即谓词翻转）。"""

    lineno: int
    col_offset: int
    kind: str = "negate"
    risk: int = 5

    def describe(self) -> str:
        return (
            f"forward:{self.lineno} if condition -> not (...)"
            if self.kind == "negate"
            else f"forward:{self.lineno} if condition"
        )


@dataclass(frozen=True)
class AdapterEdit:
    """在模块调用前插入一个 adapter，保留原模块权重。"""

    lineno: int
    col_offset: int
    module_path: str
    adapter_name: str
    in_value: int
    out_value: int
    kind: str = "linear"
    risk: int = 3

    def describe(self) -> str:
        if self.kind == "linear":
            adapter = f"Linear({self.in_value}, {self.out_value}) adapter"
        else:
            adapter = f"{self.kind} 1x1 adapter ({self.in_value} -> {self.out_value})"
        return f"insert {adapter} before {self.module_path}"


@dataclass(frozen=True)
class CallArgOpEdit:
    """在某个调用参数前插入形状操作（flatten / transpose）。"""

    lineno: int
    col_offset: int
    arg_index: int
    op: str
    arg: int | None = None
    risk: int = 2

    def describe(self) -> str:
        where = f"forward:{self.lineno} arg {self.arg_index}"
        if self.op == "flatten":
            return f"{where} insert flatten({self.arg})"
        if self.op == "transpose_last2":
            return f"{where} insert transpose(-1, -2)"
        return f"{where} insert {self.op}"


Edit = ModuleEdit | ViewEdit | GuardEdit | AdapterEdit | CallArgOpEdit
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


def find_if(fdef: ast.FunctionDef, lineno: int, col_offset: int) -> ast.If | None:
    for node in ast.walk(fdef):
        if (
            isinstance(node, ast.If)
            and getattr(node, "lineno", None) == lineno
            and getattr(node, "col_offset", None) == col_offset
        ):
            return node
    return None


def apply_guard_edits(fdef: ast.FunctionDef, edits: list[GuardEdit]) -> ast.FunctionDef:
    new_fdef = copy.deepcopy(fdef)
    seen: set[tuple[int, int]] = set()
    for edit in edits:
        site = (edit.lineno, edit.col_offset)
        if site in seen:
            continue
        seen.add(site)
        node = find_if(new_fdef, edit.lineno, edit.col_offset)
        if node is None:
            raise ValueError(f"找不到 forward:{edit.lineno}:{edit.col_offset} 的 if")
        if edit.kind != "negate":
            raise ValueError(f"未知的 GuardEdit kind: {edit.kind}")
        node.test = ast.UnaryOp(op=ast.Not(), operand=node.test)
    ast.fix_missing_locations(new_fdef)
    return new_fdef


def apply_adapter_edits(fdef: ast.FunctionDef, edits: list[AdapterEdit]) -> ast.FunctionDef:
    new_fdef = copy.deepcopy(fdef)
    if not new_fdef.args.args:
        raise ValueError("forward 没有 self 参数")
    self_name = new_fdef.args.args[0].arg
    seen: set[tuple[int, int]] = set()
    for edit in edits:
        site = (edit.lineno, edit.col_offset)
        if site in seen:
            continue
        seen.add(site)
        call = find_call(new_fdef, edit.lineno, edit.col_offset)
        if call is None:
            raise ValueError(f"找不到 forward:{edit.lineno}:{edit.col_offset} 的调用")
        if not call.args:
            raise ValueError("adapter 只支持带位置参数的模块调用")
        original = call.args[0]
        adapter_call = ast.Call(
            func=ast.Attribute(
                value=ast.Name(id=self_name, ctx=ast.Load()),
                attr=edit.adapter_name,
                ctx=ast.Load(),
            ),
            args=[original],
            keywords=[],
        )
        call.args[0] = adapter_call
    ast.fix_missing_locations(new_fdef)
    return new_fdef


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


def apply_call_arg_edits(fdef: ast.FunctionDef, edits: list[CallArgOpEdit]) -> ast.FunctionDef:
    new_fdef = copy.deepcopy(fdef)
    by_site: dict[tuple[int, int], list[CallArgOpEdit]] = {}
    for edit in edits:
        by_site.setdefault((edit.lineno, edit.col_offset), []).append(edit)
    for (lineno, col), site_edits in by_site.items():
        call = find_call(new_fdef, lineno, col)
        if call is None:
            raise ValueError(f"找不到 forward:{lineno}:{col} 的调用")
        for edit in site_edits:
            if edit.arg_index >= len(call.args):
                raise ValueError(f"forward:{lineno}:{col} 没有参数 {edit.arg_index}")
            original = call.args[edit.arg_index]
            if edit.op == "flatten":
                start = edit.arg if edit.arg is not None else 1
                replacement = ast.Call(
                    func=ast.Attribute(value=original, attr="flatten", ctx=ast.Load()),
                    args=[ast.Constant(value=start)],
                    keywords=[],
                )
            elif edit.op == "transpose_last2":
                replacement = ast.Call(
                    func=ast.Attribute(value=original, attr="transpose", ctx=ast.Load()),
                    args=[
                        ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=1)),
                        ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=2)),
                    ],
                    keywords=[],
                )
            else:
                raise ValueError(f"未知的 CallArgOpEdit op: {edit.op}")
            call.args[edit.arg_index] = replacement
    ast.fix_missing_locations(new_fdef)
    return new_fdef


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
    if isinstance(a, GuardEdit) and isinstance(b, GuardEdit):
        return (a.lineno, a.col_offset) == (b.lineno, b.col_offset) and a.kind != b.kind
    if isinstance(a, AdapterEdit) and isinstance(b, AdapterEdit):
        if (a.lineno, a.col_offset) != (b.lineno, b.col_offset):
            return False
        return a != b
    if isinstance(a, CallArgOpEdit) and isinstance(b, CallArgOpEdit):
        if (a.lineno, a.col_offset) != (b.lineno, b.col_offset):
            return False
        if a.arg_index != b.arg_index:
            return False
        return a.op != b.op or a.arg != b.arg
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


def _ref_tensor(module: nn.Module) -> torch.Tensor | None:
    for attr in ("weight", "running_mean", "bias"):
        value = getattr(module, attr, None)
        if isinstance(value, torch.Tensor):
            return value
    return None


def _with_ref_module(module: nn.Module, new_module: nn.Module) -> nn.Module:
    ref = _ref_tensor(module)
    if ref is not None:
        return new_module.to(device=ref.device, dtype=ref.dtype)
    return new_module


def _new_module(module: nn.Module, values: dict[str, Any]) -> nn.Module:
    if isinstance(module, nn.Linear):
        in_features = values.get("linear_in", module.in_features)
        out_features = values.get("linear_out", module.out_features)
        new_linear = nn.Linear(
            int(in_features),
            int(out_features),
            bias=module.bias is not None,
        )
        return _with_ref_module(module, new_linear)
    if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        in_channels = values.get("conv_in", module.in_channels)
        out_channels = values.get("conv_out", module.out_channels)
        conv_cls = type(module)
        kwargs: dict[str, Any] = {
            "in_channels": int(in_channels),
            "out_channels": int(out_channels),
            "kernel_size": module.kernel_size,
            "stride": module.stride,
            "padding": module.padding,
            "dilation": module.dilation,
            "groups": module.groups,
            "bias": module.bias is not None,
        }
        if hasattr(module, "padding_mode"):
            kwargs["padding_mode"] = module.padding_mode
        new_conv = conv_cls(**kwargs)
        return _with_ref_module(module, new_conv)
    if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
        features = int(values.get("batchnorm_features", module.num_features))
        bn_cls = type(module)
        new_bn = bn_cls(
            num_features=features,
            eps=module.eps,
            momentum=module.momentum,
            affine=module.affine,
            track_running_stats=module.track_running_stats,
        )
        return _with_ref_module(module, new_bn)
    if isinstance(module, nn.LayerNorm):
        shape = values.get("layernorm_shape", tuple(module.normalized_shape))
        if isinstance(shape, int):
            shape = (shape,)
        shape = tuple(int(v) for v in shape)
        kwargs_ln: dict[str, Any] = {
            "eps": module.eps,
            "elementwise_affine": module.elementwise_affine,
        }
        if hasattr(module, "bias"):
            kwargs_ln["bias"] = module.bias is not None
        try:
            new_ln = nn.LayerNorm(shape, **kwargs_ln)
        except TypeError:
            kwargs_ln.pop("bias", None)
            new_ln = nn.LayerNorm(shape, **kwargs_ln)
        return _with_ref_module(module, new_ln)
    if isinstance(module, nn.Embedding):
        dim = int(values.get("embedding_dim", module.embedding_dim))
        new_emb = nn.Embedding(
            module.num_embeddings,
            dim,
            padding_idx=module.padding_idx,
            max_norm=module.max_norm,
            norm_type=module.norm_type,
            scale_grad_by_freq=module.scale_grad_by_freq,
            sparse=module.sparse,
        )
        return _with_ref_module(module, new_emb)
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
    _apply_module_edits_inplace(new_model, edits)
    return new_model


def _apply_module_edits_inplace(new_model: nn.Module, edits: list[ModuleEdit]) -> None:
    grouped: dict[str, dict[str, Any]] = {}
    for edit in edits:
        grouped.setdefault(edit.module_path, {})[edit.kind] = edit.new_value
    for path, values in grouped.items():
        module = new_model.get_submodule(path)
        new_module = _new_module(module, values)
        _replace_submodule(new_model, path, new_module)


def _apply_adapter_modules_inplace(new_model: nn.Module, edits: list[AdapterEdit]) -> None:
    for edit in edits:
        if edit.kind == "linear":
            adapter: nn.Module = nn.Linear(edit.in_value, edit.out_value, bias=False)
        elif edit.kind in ("conv1d", "conv2d", "conv3d"):
            conv_cls = {
                "conv1d": nn.Conv1d,
                "conv2d": nn.Conv2d,
                "conv3d": nn.Conv3d,
            }[edit.kind]
            adapter = conv_cls(edit.in_value, edit.out_value, kernel_size=1, bias=False)
        else:
            raise ValueError(f"未知 adapter kind: {edit.kind}")
        try:
            target = new_model.get_submodule(edit.module_path)
            weight = getattr(target, "weight", None)
            if isinstance(weight, torch.Tensor):
                adapter = adapter.to(device=weight.device, dtype=weight.dtype)
        except (AttributeError, RuntimeError):
            pass
        new_model.add_module(edit.adapter_name, adapter)


def apply_edits(
    model: nn.Module, fdef: ast.FunctionDef, edits: list[Edit]
) -> tuple[nn.Module, ast.FunctionDef]:
    module_edits = [e for e in edits if isinstance(e, ModuleEdit)]
    view_edits = [e for e in edits if isinstance(e, ViewEdit)]
    guard_edits = [e for e in edits if isinstance(e, GuardEdit)]
    adapter_edits = [e for e in edits if isinstance(e, AdapterEdit)]
    call_arg_edits = [e for e in edits if isinstance(e, CallArgOpEdit)]

    if module_edits or adapter_edits:
        new_model = copy.deepcopy(model)
        if module_edits:
            _apply_module_edits_inplace(new_model, module_edits)
        if adapter_edits:
            _apply_adapter_modules_inplace(new_model, adapter_edits)
    else:
        new_model = model

    new_fdef = fdef
    if view_edits:
        new_fdef = apply_view_edits(new_fdef, view_edits)
    if guard_edits:
        new_fdef = apply_guard_edits(new_fdef, guard_edits)
    if adapter_edits:
        new_fdef = apply_adapter_edits(new_fdef, adapter_edits)
    if call_arg_edits:
        new_fdef = apply_call_arg_edits(new_fdef, call_arg_edits)
    return new_model, new_fdef
