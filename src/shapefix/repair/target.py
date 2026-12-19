"""修复规格与形状测试。"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ShapeTest:
    """一个具体形状测试：输入形状 + 可选的期望输出形状。"""

    input_shape: tuple[int, ...]
    expected_output: tuple[int, ...] | None = None
    name: str = ""

    def label(self) -> str:
        src = "(" + ", ".join(str(d) for d in self.input_shape) + ")"
        dst = (
            "(" + ", ".join(str(d) for d in self.expected_output) + ")"
            if self.expected_output is not None
            else "?"
        )
        return f"{self.name or 'test'}: {src} -> {dst}"


@dataclass
class RepairSpec:
    """修复任务的目标：一组形状测试与搜索预算。"""

    tests: list[ShapeTest] = field(default_factory=list)
    max_edits: int = 2
    max_candidates: int = 200


def parse_shape(raw: str) -> tuple[int, ...]:
    """解析具体形状字符串，例如 ``2,128,8``。"""
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("空形状")
    shape: list[int] = []
    for part in parts:
        try:
            shape.append(int(part))
        except ValueError as exc:
            raise ValueError(f"修复目标必须是具体整数形状，收到 {raw!r}") from exc
    return tuple(shape)


def format_shape(shape: tuple[int, ...]) -> str:
    return "(" + ", ".join(str(d) for d in shape) + ")"
