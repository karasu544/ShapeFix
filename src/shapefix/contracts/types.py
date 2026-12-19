"""契约推断的数据结构。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from shapefix.analysis.errors import ShapeError
from shapefix.domain.value import TOP, AbsTensor, AbsVal


@dataclass
class PathContract:
    """一条控制流路径上的契约片段。"""

    condition: list[Any] = field(default_factory=list)
    preconditions: list[Any] = field(default_factory=list)
    output: AbsVal = TOP


@dataclass
class Contract:
    var_names: tuple[str, ...]
    inputs: tuple[AbsTensor, ...]
    output: AbsVal = TOP
    preconditions: list[Any] = field(default_factory=list)
    hard_errors: list[ShapeError] = field(default_factory=list)
    satisfiable: bool | None = None
    example_inputs: tuple[tuple[int, ...], ...] | None = None
    input_names: tuple[str, ...] = ()
    paths: list[PathContract] = field(default_factory=list)
    clauses: list[Any] = field(default_factory=list)
