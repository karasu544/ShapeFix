"""算子端到端差分测试：符号分析结果与真实 PyTorch 输出形状对拍。"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.fx import Node

from shapefix.analysis.engine import analyze_graph
from shapefix.domain.poly import Poly
from shapefix.domain.value import TOP, AbsInt, AbsTensor, AbsTuple, AbsVal
from shapefix.frontend.lift import build_spec
from shapefix.frontend.trace import trace_module


def _sigma(
    var_names: tuple[str, ...], spec: list[str], example: tuple[torch.Tensor, ...]
) -> tuple[int, ...]:
    mapping: dict[str, int] = {}
    for raw, t in zip(spec, example, strict=True):
        for tok, d in zip(raw.split(","), t.shape, strict=True):
            tok = tok.strip()
            if not tok.isdigit():
                mapping[tok] = int(d)
    return tuple(mapping[n] for n in var_names)


def _concretize(value: AbsVal, sigma: tuple[int, ...]) -> Any:
    if value is TOP:
        return "TOP"
    if isinstance(value, AbsTensor):
        out = []
        for d in value.shape:
            if isinstance(d, Poly):
                out.append(d.evaluate(sigma))
            else:
                out.append("TOP")
        return tuple(out)
    if isinstance(value, AbsTuple):
        return tuple(_concretize(v, sigma) for v in value.items)
    if isinstance(value, tuple):
        return tuple(_concretize(v, sigma) for v in value)
    if isinstance(value, list):
        return tuple(_concretize(v, sigma) for v in value)
    if isinstance(value, AbsInt):
        if isinstance(value.value, Poly):
            return value.value.evaluate(sigma)
        return "TOP"
    return None


def _resolve(arg: Any, env: dict[str, AbsVal]) -> Any:
    if isinstance(arg, Node):
        return env[arg.name]
    if isinstance(arg, tuple):
        return tuple(_resolve(a, env) for a in arg)
    if isinstance(arg, list):
        return [_resolve(a, env) for a in arg]
    return arg


def _eager_shapes(v: Any) -> Any:
    if isinstance(v, torch.Tensor):
        return tuple(v.shape)
    if isinstance(v, tuple):
        return tuple(_eager_shapes(x) for x in v)
    return None


def _check(model: nn.Module, example: tuple[torch.Tensor, ...], spec: list[str]) -> None:
    gm = trace_module(model, example)
    sym = build_spec(spec, example)
    env, errors = analyze_graph(gm, sym)
    assert errors == [], errors

    sigma = _sigma(sym.var_names, spec, example)
    out_node = next(n for n in gm.graph.nodes if n.op == "output")
    got = _concretize(_resolve(out_node.args[0], env), sigma)

    with torch.no_grad():
        eager = model(*example)
    expected = _eager_shapes(eager)
    assert got == expected, f"got {got}, expected {expected}"


class CNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.bn = nn.BatchNorm2d(8)
        self.pool = nn.MaxPool2d(2)
        self.ap = nn.AdaptiveAvgPool2d(1)
        self.flat = nn.Flatten()
        self.fc = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        y = self.bn(y)
        y = self.pool(y)
        y = self.ap(y)
        y = self.flat(y)
        return self.fc(y)


def test_cnn() -> None:
    _check(CNN(), (torch.randn(2, 3, 8, 8),), ["B,3,8,8"])


class ConvStride(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, stride=2, padding=1)
        self.avg = nn.AvgPool2d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.avg(self.conv(x))


def test_conv_stride() -> None:
    _check(ConvStride(), (torch.randn(2, 3, 9, 9),), ["B,3,9,9"])


class NormDemo(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(8)
        self.gn = nn.GroupNorm(2, 8)
        self.emb = nn.Embedding(10, 8)

    def forward(self, x: torch.Tensor, ids: torch.Tensor) -> tuple[torch.Tensor, ...]:
        e = self.emb(ids)
        y = x + e
        y = self.ln(y)
        y = self.gn(y)
        s = torch.softmax(y, dim=-1)
        m = torch.max(s, dim=1)
        return m.values, s[:, 0], torch.stack([s, s], dim=0)


def test_norm_embedding_softmax() -> None:
    _check(
        NormDemo(),
        (torch.randn(2, 8), torch.randint(0, 10, (2,))),
        ["B,8", "B"],
    )


class ShapeOps(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = x.flatten(1)
        b = a.unsqueeze(1)
        c = b.squeeze(1)
        d = c.view(x.size(0), 4, 8)
        e = d.permute(0, 2, 1)
        f = e.transpose(1, 2)
        g = torch.cat([f, f], dim=2)
        h = g.chunk(2, dim=2)
        i = torch.narrow(h[0], 2, 0, 4)
        j = i.repeat(1, 1, 2)
        k = j.expand(-1, -1, 8)
        m = F.pad(k, (1, 1))
        return torch.stack([m, m], dim=1)


def test_shape_ops() -> None:
    _check(ShapeOps(), (torch.randn(2, 4, 8),), ["B,4,8"])


class ShapeAttrDemo(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        return x.view(b, -1)


def test_shape_attribute() -> None:
    _check(ShapeAttrDemo(), (torch.randn(2, 4, 8),), ["B,4,8"])


class ReduceDemo(nn.Module):
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return x.sum(dim=1), x.mean(dim=-1), x.argmax(dim=-1), x.amax(dim=1, keepdim=True)


def test_reductions() -> None:
    _check(ReduceDemo(), (torch.randn(2, 4, 3),), ["B,4,3"])


class AttnDemo(nn.Module):
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return F.scaled_dot_product_attention(q, k, v)


def test_sdpa() -> None:
    _check(
        AttnDemo(),
        (torch.randn(2, 2, 3, 8), torch.randn(2, 2, 5, 8), torch.randn(2, 2, 5, 8)),
        ["B,2,L,8", "B,2,S,8", "B,2,S,8"],
    )


class EinsumDemo(nn.Module):
    def forward(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bik,bkj->bij", q, k)


def test_einsum() -> None:
    _check(
        EinsumDemo(),
        (torch.randn(2, 2, 4), torch.randn(2, 4, 3)),
        ["B,2,K", "B,K,M"],
    )


class ConvTransposeDemo(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.ConvTranspose2d(3, 4, 3, stride=2, padding=1, output_padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


def test_conv_transpose() -> None:
    _check(ConvTransposeDemo(), (torch.randn(2, 3, 8, 8),), ["B,3,8,8"])


class ElemDemo(nn.Module):
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        z = torch.relu(x + y)
        z = torch.clamp(z, min=0.0, max=1.0)
        return torch.where(z > 0.5, z, z * 0.0)


def test_elementwise() -> None:
    _check(
        ElemDemo(),
        (torch.randn(2, 4, 8), torch.randn(2, 1, 8)),
        ["B,4,8", "B,1,8"],
    )


class UpsampleDemo(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(x).half()


def test_upsample_and_dtype() -> None:
    _check(UpsampleDemo(), (torch.randn(2, 3, 4, 4),), ["B,3,4,4"])


class SelectUnbindDemo(nn.Module):
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        s = torch.select(x, 1, 0).to(dtype=torch.float16)
        u = torch.unbind(x, dim=1)
        return s, u[0]


def test_select_unbind() -> None:
    _check(SelectUnbindDemo(), (torch.randn(2, 4, 8),), ["B,4,8"])


class MHADemo(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mha = nn.MultiheadAttention(8, 2, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.mha(x, x, x, need_weights=False)
        return out


def test_multihead_attention() -> None:
    _check(MHADemo(), (torch.randn(2, 5, 8),), ["B,L,8"])
