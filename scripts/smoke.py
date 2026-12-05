"""环境自检脚本：python scripts\\smoke.py"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import z3  # noqa: E402

from shapefix import __version__  # noqa: E402
from shapefix.frontend.trace import node_shape_table, trace_module  # noqa: E402


def main() -> int:
    print(f"shapefix {__version__}")
    print(f"python   {sys.version.split()[0]}")
    print(f"torch    {torch.__version__}")
    print(f"z3       {z3.get_version_string()}")

    from examples.mlp import MLP

    gm = trace_module(MLP(), (torch.randn(2, 8),))
    table = node_shape_table(gm, (torch.randn(2, 8),))

    print("\n节点形状（ShapeProp 基线）:")
    for node in gm.graph.nodes:
        if node.name in table:
            print(f"  {node.name:<16} {table[node.name]}")

    print("\nOK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
