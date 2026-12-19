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

    repair = sub.add_parser("repair", help="根据形状测试搜索修复")
    repair.add_argument("target", help="文件:类名，例如 examples/mlp.py:MLP")
    repair.add_argument(
        "--target-shape",
        action="append",
        default=[],
        help="目标输入形状：具体如 2,128,8，或符号如 B,S,H；"
        "多输入用分号分隔，可重复表示多个测试/目标",
    )
    repair.add_argument(
        "--expected-output",
        action="append",
        default=[],
        help="期望输出形状，与 --target-shape 按顺序对应；"
        '符号目标可用 "条件=>输出|条件=>输出" 写路径相关期望',
    )
    repair.add_argument(
        "--target-condition",
        action="append",
        default=[],
        help='符号目标条件，例如 "S > 64" 或 "D == 16"；可重复并与 --target-shape 按顺序对应',
    )
    repair.add_argument("--max-edits", type=int, default=2, help="最多组合多少个编辑")
    repair.add_argument("--json", action="store_true", help="以 JSON 输出")

    benchmark = sub.add_parser("eval", help="运行内置 bug 注入修复评测")
    benchmark.add_argument("--json", action="store_true", help="以 JSON 输出")
    benchmark.add_argument("--top-k", type=int, default=3, help="统计 top-k 修复率")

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
    if args.command == "repair":
        from shapefix.repair.synthesis import run_repair

        return run_repair(
            args.target,
            args.target_shape,
            args.expected_output,
            args.json,
            max_edits=args.max_edits,
            target_condition=args.target_condition,
        )
    if args.command == "eval":
        from shapefix.eval.benchmark import run_benchmark

        return run_benchmark(as_json=args.json, top_k=args.top_k)
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
