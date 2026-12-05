"""维度抽象域的多项式规范形。

取值域
------
    Dim ::= ⊥ | Poly | ⊤

``Poly`` 表示整系数多元多项式，变量为形状变量 ``v0..v(n-1)``（例如 v0=batch、v1=seq），
最大次数由 :data:`MAX_DEG` 在 **Dim 层**（见 ``value.py``）约束；``Poly`` 本身不截断。

规范形约定
----------
- ``terms`` 的键是指数元组，长度等于 ``nvars``，元素非负；
- 只保留系数非零的项；
- 同类项合并；
- 在上述约定下：**``terms`` 相等 <=> 多项式相等**。

因此，"matmul 内维相等"、"reshape 元素数守恒" 这类判断可以直接用 ``==``，不必调用 Z3；
Z3 只在需要生成具体反例（求满足约束的赋值）时使用。
"""

from __future__ import annotations

from dataclasses import dataclass, field

MAX_DEG = 3


@dataclass(frozen=True)
class Poly:
    """整系数多元多项式（规范形）。"""

    nvars: int
    terms: dict[tuple[int, ...], int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.nvars < 0:
            raise ValueError("nvars must be non-negative")

        merged: dict[tuple[int, ...], int] = {}
        for exp, coeff in self.terms.items():
            if len(exp) != self.nvars:
                raise ValueError(f"exponent {exp} does not match nvars={self.nvars}")
            if any(e < 0 for e in exp):
                raise ValueError(f"negative exponent in {exp}")
            if coeff == 0:
                continue
            merged[exp] = merged.get(exp, 0) + coeff

        clean = {exp: coeff for exp, coeff in merged.items() if coeff != 0}
        object.__setattr__(self, "terms", dict(sorted(clean.items())))

    # ---------- 构造 ----------

    @classmethod
    def const(cls, nvars: int, c: int) -> Poly:
        """常数多项式；``c == 0`` 时为零多项式。"""
        if c == 0:
            return cls(nvars, {})
        return cls(nvars, {(0,) * nvars: c})

    @classmethod
    def var(cls, nvars: int, i: int) -> Poly:
        """第 ``i`` 个形状变量 ``v_i``。"""
        if not 0 <= i < nvars:
            raise IndexError(f"variable index {i} out of range for nvars={nvars}")
        return cls(nvars, {tuple(1 if j == i else 0 for j in range(nvars)): 1})

    # ---------- 运算（TODO: W1） ----------

    def __add__(self, other: Poly) -> Poly:
        raise NotImplementedError("W1: 合并同类项")

    def __radd__(self, other: int) -> Poly:
        return self + Poly.const(self.nvars, other)

    def __neg__(self) -> Poly:
        raise NotImplementedError("W1")

    def __sub__(self, other: Poly) -> Poly:
        return self + (-other)

    def __mul__(self, other: Poly) -> Poly:
        raise NotImplementedError("W1: 指数相加、系数相乘")

    def __rmul__(self, other: int) -> Poly:
        return self * Poly.const(self.nvars, other)

    def __pow__(self, k: int) -> Poly:
        raise NotImplementedError("W1")

    def div_exact(self, other: Poly) -> Poly | None:
        """整系数多项式除法；不能整除时返回 ``None``（用于 reshape 的 ``-1`` 反解）。"""
        raise NotImplementedError("W1")

    # ---------- 查询 ----------

    def degree(self) -> int:
        return max((sum(exp) for exp in self.terms), default=0)

    def is_const(self) -> bool:
        return all(sum(exp) == 0 for exp in self.terms)

    def const_value(self) -> int:
        if not self.is_const():
            raise ValueError("not a constant polynomial")
        return self.terms.get((0,) * self.nvars, 0)

    def evaluate(self, sigma: tuple[int, ...]) -> int:
        """在赋值 ``sigma`` 下求值。"""
        if len(sigma) != self.nvars:
            raise ValueError("assignment length mismatch")
        total = 0
        for exp, coeff in self.terms.items():
            term = coeff
            for e, value in zip(exp, sigma, strict=True):
                term *= value**e
            total += term
        return total

    def __hash__(self) -> int:
        return hash((self.nvars, tuple(sorted(self.terms.items()))))

    def __repr__(self) -> str:
        if not self.terms:
            return "0"
        parts: list[str] = []
        for exp, coeff in sorted(self.terms.items(), reverse=True):
            factors = [f"v{i}" + (f"^{e}" if e > 1 else "") for i, e in enumerate(exp) if e]
            mono = "*".join(factors)
            if not mono:
                parts.append(f"{coeff}")
            elif coeff == 1:
                parts.append(mono)
            else:
                parts.append(f"{coeff}*{mono}")
        return " + ".join(parts).replace("+ -", "- ")
