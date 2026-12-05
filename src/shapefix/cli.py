"""命令行入口。"""

from __future__ import annotations

import argparse

from shapefix import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="shapefix", description="PyTorch 张量形状分析与修复")
    parser.add_argument("--version", action="version", version=f"shapefix {__version__}")

    sub = parser.add_subparsers(dest="command")

    analyze = sub.add_parser("analyze", help="分析一个模型或函数")
    analyze.add_argument("target", help="文件:类名，例如 examples/mlp.py:MLP")
    analyze.add_argument(
        "--input-shape",
        action="append",
        default=[],
        help="输入形状，例如 1,3,224,224；用 B/符号名表示符号维度",
    )
    analyze.add_argument("--json", action="store_true", help="以 JSON 输出")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "analyze":
        # 延迟导入：避免 --help 时加载 torch
        from shapefix.analysis.engine import run_analyze

        return run_analyze(args.target, args.input_shape, args.json)
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
