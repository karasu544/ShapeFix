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

1. **只支持直线代码**：基于 `torch.fx`，控制流在 trace 时被特化；暂不支持 `if`/`loop`。
2. **空间维精度**：卷积/池化输出含 floor 除法，符号空间维且 `stride > 1` 时退化为 `TOP`，
   因此相关的空间约束可能缺失。`stride == 1` 时可以用线性表达式继续传播。
3. **结构错误**：rank 不匹配、维度索引越界、`view` 多个 `-1` 等没有输入维度约束的错误被标记为
   `unconditional errors`，契约直接不可满足。
4. **`view` 的 `-1`**：只有当反解是多项式时才能精确传播，否则该维退化为 `TOP`。
5. **非线性约束**：度数为 4、多变量的多项式等式/不等式交给 Z3，可能返回 `unknown`。
6. **非最弱前置条件**：收集的是分析器建模到的前置条件；简化是启发式的，不保证最弱。
7. **示例输入**：由 Z3 模型给出的示例形状不自动执行验证；测试中对简单模型做了 eager 验证。
