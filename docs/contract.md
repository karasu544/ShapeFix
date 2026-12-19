# 形状契约推断

## 目标

给定一个 `torch.fx` 计算图，推断模块的**形状契约**：

```
输入形状 + 前置条件 -> 输出形状
```

前置条件是关于输入维度的约束，保证该模块沿着计算图执行时不会触发已建模的形状错误。

## 方法

采用 **assume 模式**：把输入维度符号化为形状变量，遍历计算图时：

- 所有常规转移函数照常运行，但发出的 `ShapeError` 不再只是错误，而是携带了对应算子
  的**前置条件**（如 `linear` 的 `last_dim == in_features`、`matmul` 的 `a[-1] == b[-2]`、
  `view` 的元素数守恒、`broadcast` 的可广播条件）；
- `torch._assert` 中的形状条件被记录为假设（`AbsBool` / `ctx.assumptions`）；
- 所有前置条件去重后用 Z3 求解：检查是否可满足，并给出一个满足赋值作为示例输入；
- 输出节点对应的抽象值就是后置条件（输出形状）。

### 约束形式

| 约束 | 含义 |
|---|---|
| `("eq", a, b)` | `a == b` |
| `("ne", a, b)` | `a != b` |
| `("lt", a, b)` / `("le", a, b)` / `("gt", a, b)` / `("ge", a, b)` | 比较 |
| `("broadcast", a, b)` | `a == b or a == 1 or b == 1` |
| `("false",)` | 不可满足 |

Z3 编码时所有形状变量附加 `v_i >= 1`。

### 化简

展示时对等式做基本化简：提出公共单项式、约去系数 gcd、把负项移到等式另一边，例如：

```
B*S*H == B*64   ->   S*H == 64
B - S           ->   B == S   （以 B - S == 0 表示）
```

原始约束仍用于 Z3 可满足性判断。

## 控制流

含 `if` / `for` / `while` 的模型由 AST 前端（`frontend/ast_frontend.py`）处理，默认自动选择：

```
shapefix contract target --input-shape B,S,H --frontend auto   # 默认
shapefix contract target --input-shape B,S,H --frontend ast    # 强制 AST
shapefix contract target --input-shape B,S,H --frontend fx     # 强制 fx，仅直线图
```

AST 前端是一个小的符号解释器：

- 支持 `if`、静态 `for`（`range(const)`、`for m in self.blocks`、`enumerate`）、
  具体计数器的 `while`、`break`/`continue`、`with`；
- 支持 `assert` 与 `torch._assert`，条件进入当前路径的前置条件；
- 表达式求值复用同一套算子转移函数（`nn.Linear`、`torch.*`、`F.*`、`x.view`、`x.size` 等）；
- 每个执行状态带 `pc`（路径条件）、`pre`（算子/断言前置条件）、`output`；
- `if` 遇到符号条件时按真/假分叉，并用 Z3 剪掉 `pc` 不可满足的路径。

对每个返回路径，最终契约是若干子句的合取：

```
┌ pc 不可满足：路径不可达，丢弃
├ pc ∧ pre 不可满足：该路径对满足 pc 的输入必然失败，加入 ¬pc
└ pre 非空：加入 pc ⇒ pre
```

因此 `IfModel` 的两个路径：

```
path 1: S > 64  =>  S*H == 64
path 2: S <= 64 =>  (无)
```

化简为 `S <= 64`（因为 `S > 64` 时 `S*H >= 65`，不可能等于 64）。路径输出形状不同时，
契约会分别列出每条路径的 `output`。

## 示例

```
$ shapefix contract examples/mlp.py:MLP --input-shape B,D

inputs:
  x: (B, D)
preconditions:
  D == 8
output: (B, 4)
status: satisfiable
example inputs: (1, 8)
```

```
$ shapefix contract examples/mlp.py:BadMLP --input-shape B,D

preconditions:
  D == 8
  16 == 32
status: unsatisfiable
```

对 `torchvision` 模型：

```
ResNet18: (B, C, H, W)  requires C == 3            output (B, 1000)
ViT-B/16: (B, C, H, W)  requires C == 3, H == 224, W == 224  output (B, 1000)
```

ViT 的 `H/W == 224` 来自模型中的 `torch._assert`；ResNet 的 `C == 3` 来自第一个
`Conv2d` 的通道约束。

## 已知限制

1. **前端范围**：fx 前端只支持直线代码；控制流由 AST 前端处理，但 AST 只支持部分 Python
   语法，不递归分析自定义子模块/辅助函数（如 `self._forward_impl(x)`、`self.block(x)`）。
   这类调用会退化为 `TOP` 或报 unsupported。
2. **动态循环**：`range` 的边界是符号值、或条件含符号的 `while` 暂不支持；静态 `for` 直接
   展开，具体计数器的 `while` 可执行，但一般需要循环不变量/widening 的循环还没有。
3. **空间维精度**：卷积/池化输出含 floor 除法，符号空间维且 `stride > 1` 时退化为 `TOP`，
   因此相关的空间约束可能缺失。`stride == 1` 时可以用线性表达式继续传播。
4. **结构错误**：rank 不匹配、维度索引越界、`view` 多个 `-1` 等没有输入维度约束的错误被标记为
   `unconditional errors`，契约直接不可满足。
5. **`view` 的 `-1`**：只有当反解是多项式时才能精确传播，否则该维退化为 `TOP`。
6. **非线性约束**：度数为 4、多变量的多项式等式/不等式交给 Z3，可能返回 `unknown`。
7. **非最弱前置条件**：收集的是分析器建模到的前置条件；简化是启发式的，不保证最弱。
8. **示例输入**：由 Z3 模型给出的示例形状不自动执行验证；测试中对简单模型做了 eager 验证。
9. **语法覆盖**：`try/except`、推导式、生成器、`*args/**kwargs`、`for/while` 的 `else`
   分支等暂不支持；控制流只用于契约推断，`shapefix analyze` 仍是 fx 检查模式。
