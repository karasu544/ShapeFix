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

    contract = sub.add_parser("contract", help="推断模型的形状契约")
    contract.add_argument("target", help="文件:类名，例如 examples/mlp.py:MLP")
    contract.add_argument(
        "--input-shape",
        action="append",
        default=[],
        help="输入形状，用符号名表示要推断的维度，例如 B,C,H,W",
    )
    contract.add_argument("--json", action="store_true", help="以 JSON 输出")
    contract.add_argument(
        "--frontend",
        choices=["auto", "fx", "ast"],
        default="auto",
        help="前端：auto 自动选择，fx 仅直线图，ast 支持 if/for 等控制流",
    )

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
    if args.command == "contract":
        from shapefix.contracts.infer import run_contract

        return run_contract(args.target, args.input_shape, args.json, frontend=args.frontend)
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
