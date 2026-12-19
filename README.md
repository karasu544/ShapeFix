# ShapeFix

> 基于抽象解释与搜索的 PyTorch 张量形状错误检测与修复

ShapeFix 把 PyTorch 模型经 `torch.fx` 转为 SSA 形式的计算图，用多项式规范形表示符号维度，
在图上做前向抽象解释；支持在 assume 模式下推断模块的形状契约，保留形状错误检测能力，
并支持基于形状测试的目标导向修复合成。

项目报告见 [docs/report.md](docs/report.md)。

## 环境

- Python **>= 3.11**（开发和测试环境为 Python 3.13.2）
- 依赖由 `pyproject.toml` 声明，推荐使用项目内 `.venv`
- 目前仅在 CPU 版 PyTorch 环境中验证过

## 安装

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
# 需要真实模型评测依赖时
pip install -e ".[bench]"
```

Linux / macOS：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## 常用命令

```powershell
pytest                      # 全部测试
pytest -m "not slow"        # 跳过慢测试
ruff check src tests        # 静态检查
mypy                        # 类型检查
python scripts\smoke.py     # 环境自检
shapefix eval               # 运行内置修复评测
shapefix --help             # CLI
```

## 目录结构

```
shapefix/
├── src/shapefix/
│   ├── domain/        # 抽象域：多项式规范形、AbsVal、具体化
│   ├── frontend/      # fx 追踪、维度符号化、AST 路径分析
│   ├── analysis/      # 转移函数、引擎、错误表示
│   │   └── ops/       # 按类别划分的算子规则
│   ├── solver/        # Z3 编码与约束可满足性
│   ├── contracts/     # 形状契约推断
│   ├── repair/        # 修复规格、编辑、搜索与验证
│   ├── eval/          # bug 注入、真实执行验证与修复基准
│   └── cli.py
├── tests/             # 单元测试与修复评测测试
├── examples/          # 可运行的示例模型
├── benchmarks/        # 评测说明
├── scripts/           # 环境自检、批处理脚本
└── docs/              # 设计文档
```

## 形状契约推断

`shapefix contract` 在 assume 模式下运行分析：把输入维度符号化，收集每个算子的前置条件，
用 Z3 化简并判断可满足性，输出模块接受的输入形状以及输出形状。

```powershell
shapefix contract examples/mlp.py:MLP --input-shape B,D
```

```
inputs:
  x: (B, D)
preconditions:
  D == 8
output: (B, 4)
status: satisfiable
example inputs: (1, 8)
```

含义是该模块要求输入最后一维为 8，输出形状为 `(B, 4)`。`torch._assert` 中的形状条件也会
进入前置条件；约束不可满足时状态为 `unsatisfiable`，返回退出码 1。支持 `--json`。

对于含 `if` / `for` / `while` 的模型，自动切换到基于 Python AST 的路径敏感前端（也可用
`--frontend ast` 强制）：按路径记录分支条件，每条路径输出 `pc => pre` 形式的契约子句。

```powershell
shapefix contract examples/control_flow.py:IfModel --input-shape B,S,H
```

```
paths:
  path 1:
    condition: S > 64
    preconditions: S*H == 64
    output: (B, 64)
  path 2:
    condition: S <= 64
    preconditions: (none)
    output: (B, S*H)
contract clauses:
  S <= 64
```

含义：只有 `S <= 64` 的输入能安全通过；若 `S > 64`，`view(B, 64)` 还要求 `S*H == 64`，
但这两个条件与 `H >= 1` 矛盾，所以该路径被排除。

## 修复合成

`shapefix repair` 支持两类目标：

- **具体形状测试**：一个或多个输入形状 + 可选期望输出，可给多个，包括原本通过的测试；
- **符号目标**：一个或多个符号输入、目标条件（如 `D == 16`）、符号期望输出，或按路径给出期望输出；
- 支持**多个符号目标**，所有目标都必须满足。

修复引擎记录调用轨迹、数据/控制依赖、条件表达式来源、循环迭代上下文和输出来源，做动态反向切片，
生成候选修改，应用后重新分析全部目标路径；符号目标用 Z3 检查 `T ∧ pc => pre` 和输出蕴含。

```powershell
shapefix repair examples/mlp.py:MLP --target-shape 2,16 --expected-output 2,4
```

```
target tests:
  test1: (2, 16) -> (2, 4)  [FAIL]
status: repaired
candidates:
  1. insert Linear(16, 8) adapter before fc1  (cost=1, risk=3)
  2. fc1.in_features -> 16  (cost=1, risk=4)
```

符号目标：

```powershell
shapefix repair examples/mlp.py:MLP `
  --target-shape B,D --target-condition "D == 16" --expected-output B,4
```

多输入、多符号目标、按路径期望输出：

```powershell
# 多输入用分号分隔
shapefix repair examples/repair.py:TwoInputModel `
  --target-shape "B,D;B,D" --target-condition "D == 16" --expected-output B,4

# 按路径给出不同期望输出
shapefix repair examples/repair.py:BranchLinear `
  --target-shape B,D --target-condition "D == 16 or D == 8" `
  --expected-output "D > 8 => B,2 | D <= 8 => B,4"

# 多个符号目标
shapefix repair examples/control_flow.py:IfModel `
  --target-shape B,S,H --target-condition "S > 64" --expected-output B,S*H `
  --target-shape B,S,H --target-condition "S <= 64" --expected-output B,S*H
```

分支、多测试、动态切片和 guard 候选：

```powershell
shapefix repair examples/repair.py:TwoBranchView `
  --target-shape 2,128,8 --expected-output 2,1024 `
  --target-shape 2,4,8 --expected-output 2,32
```

当前候选类型：

- `Linear` 的 `in_features/out_features`、`ConvNd` 的 `in_channels/out_channels`、
  `BatchNorm` 的 `num_features`、`LayerNorm` 的 `normalized_shape`、`Embedding` 的 `embedding_dim`；
- `Linear` adapter 和 `ConvNd` 1×1 adapter 插入（保留原模块权重，新增参数）；
- `view/reshape` 的目标常量替换为 `-1`、替换为期望输出维度、或改成 `(size(0), -1)`；
- 在 `Linear` 前插入 `flatten(start)`，在 `matmul/bmm/mm` 前插入 `transpose(-1,-2)`；
- `if` 条件取反（谓词翻转，风险较高）；
- 组合编辑（默认最多 2 个编辑，迭代加深搜索）。

验证方式：对每个候选重新走 AST 分析，展开分支和静态循环，检查所有目标测试/所有符号目标；
符号目标用 Z3 验证所有目标可达路径。任何原本通过的测试被破坏、出现新错误或输出不符合期望，
候选都会被拒绝。候选按编辑数和语义风险排序。支持 `--json`、`--max-edits`、`--target-condition`。

自定义子模块和辅助方法：

```python
return self.encoder(x)          # 自定义 nn.Module
return self._forward_impl(x)    # 辅助方法
```

支持直线型自定义子模块和辅助方法的内联分析：
- 内层模块路径会带前缀，例如 `encoder.fc`，因此内层模块参数维度可以修改；
- 调用方的 `if` guard 候选仍可使用。

```powershell
shapefix repair examples/repair.py:CustomModuleModel --target-shape 2,16 --expected-output 2,4
# encoder.fc.in_features -> 16
```

详细介绍见 [docs/repair.md](docs/repair.md)。

## 评测

`shapefix eval` 会运行内置的 bug 注入修复评测：

```powershell
shapefix eval
shapefix eval --json
shapefix eval --top-k 3
```

当前主 benchmark 包含 20 个 case，覆盖 5 类当前支持的注入：

- `Linear.in_features`；
- `Conv.in_channels`；
- `view/reshape` 目标；
- 显式 `matmul` 参数上的 `transpose`；
- `if` guard 反转。

评测流程：

```
正确模型 -> 注入已知错误 -> shapefix repair
  -> 取出候选 edits -> 应用到模型副本
  -> 真实 PyTorch 执行 -> 检查异常和输出形状
  -> 统计 top-1/top-k、候选数、耗时
```

当前首批结果：

```
cases: 20
correct models pass: 20/20
injected failures: 20/20
buggy detection TPR: 20/20
correct-model false positives FPR: 0/20
shape-level repaired: 20/20
eager top-1: 20/20
eager top-3: 20/20
```

此外 `shapefix eval` 还会单独运行：

- 6 个 challenge case：其中 4 个需要 2 个编辑的 case 修复成功，2 个需要 3 个编辑的 case
  在默认 `max_edits=2` 下返回 `not_found`，top-1/top-3 均为 4/6；
- 4 个 boundary case：当前 4 个都按预期返回 `not_found`。

这些 suite 不计入主 top-1/top-k 分母。

详细 case 和指标见 [docs/eval.md](docs/eval.md)。

## 当前状态

| 模块 | 状态 |
|---|---|
| 多项式形状域、算子转移规则、fx 前端 | 已实现 |
| AST 路径敏感分析、静态 if/for/while | 已实现 |
| 自定义子模块/辅助方法受限内联 | 已实现 |
| 形状契约推断、示例输入与 JSON 输出 | 已实现 |
| 具体/符号目标修复、多目标、provenance 切片 | 已实现 |
| bug 注入与 eager 修复评测 | 已实现（主 benchmark 20 + challenge 6 + boundary 4） |

## 设计约定

1. **维度用多项式规范形表示**，结构相等即多项式相等，等式判断不依赖 Z3。
2. **所有张量共享同一组形状变量**，保留跨张量的维度相关性。
3. **Z3 只做兜底**：多项式相等先比规范形，冲突时才编码求解，并设超时。
4. **修复验证采用重新分析**：候选修改应用后重新推断契约；具体目标检查所有形状测试，
   符号目标用 Z3 检查目标可达路径；才会被认为是已验证候选。
5. 修复输出是**候选**而非答案，按语义风险排序，评测用 top-k 命中率。
6. **契约推断采用 assume 模式**：不报错，而是把每个前置条件记入约束存储，最后用 Z3 化简。
7. **修复用动态轨迹定位**：调用记录带数据依赖、`if/while` 条件来源、循环迭代和输出来源，
   支持反向切片和 guard 候选。
