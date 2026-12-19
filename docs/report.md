# ShapeFix 项目报告

> 基于抽象解释、约束求解与搜索的 PyTorch 张量形状错误检测与修复

## 摘要

张量形状错误是 PyTorch 模型开发和调试中常见的一类问题。PyTorch 运行时通常在出错算子处抛出异常，
但根因可能位于若干层之前的形状变换、模块参数或控制流条件中。ShapeFix 的目标是：

1. 对模型进行路径敏感的形状抽象分析；
2. 推断模块的形状契约，而不仅仅是对单个具体输入报错；
3. 在给定具体形状测试或符号目标时，自动生成形状修复候选；
4. 用重新分析和独立 PyTorch 执行验证候选。

当前实现包含 fx 直线图前端、AST 路径敏感前端、多项式形状抽象域、Z3 约束求解、形状契约推断、
动态依赖切片、目标导向修复合成，以及 30 个 bug 注入评测 case。测试套件共 83 个测试。

## 1. 背景与问题

PyTorch 模型的形状错误通常表现为：

- `Linear` 的最后一维与 `in_features` 不匹配；
- 卷积通道数与输入不匹配；
- `view/reshape` 的元素数不守恒；
- `matmul` 内维不匹配；
- 广播失败；
- 条件分支选错导致输出形状错误；
- 模块参数配置和实际输入维度不一致。

运行时错误往往只告诉开发者“哪个算子失败了”，但不会回答：

- 这个模型接受哪些输入形状？
- 错误是由哪一层引入的？
- 哪个条件、哪个模块参数或哪个 `view` 目标应该修改？
- 修改后是否仍然满足其他测试？

ShapeFix 尝试将形状分析、契约推断和修复合成组合起来。它与只做一次形状传播的工具不同，
更关注“分析结果的用途”：即接受域、错误解释和候选修复。

## 2. 系统概览

整体流程为：

```
Python 模型
  ├─ torch.fx 前端（直线图）
  └─ AST 前端（if/for/while 路径敏感分析）
        ├─ 抽象解释 / 错误约束
        ├─ 形状契约推断
        └─ 轨迹与动态依赖
              └─ 目标规格
                    └─ 候选修复生成
                          └─ 重新分析验证
```

主要模块：

| 模块 | 作用 |
|---|---|
| `domain` | 多项式维度、抽象值、约束和具体形状 |
| `frontend` | fx 追踪、维度符号化、AST 路径分析 |
| `analysis` | 算子转移函数、抽象解释引擎、错误表示 |
| `solver` | Z3 编码、可满足性和蕴含检查 |
| `contracts` | 形状契约推断与路径契约 |
| `repair` | 修复目标、编辑、搜索、切片和验证 |
| `eval` | bug 注入、真实执行验证和修复 benchmark |
| `cli` | `analyze`、`contract`、`repair`、`eval` 命令 |

### 2.1 整体工作流程

本节先给出端到端工作流程概览，后续第 3–6 节再展开抽象域、前端、契约和修复细节。

ShapeFix 的端到端流程可以分为输入、前端选择、符号化、抽象解释、契约/诊断、修复搜索和独立评测几个阶段。

| 阶段 | 输入 | 关键动作 | 输出 |
|---|---|---|---|
| 1. 加载模型 | `file:Class` | 导入源文件并实例化模型 | `nn.Module` |
| 2. 选择前端 | 命令和模型结构 | fx / AST / 自动选择 | 计算图或 AST 执行轨迹 |
| 3. 维度符号化 | 形状字符串 | 分配共享形状变量，构造 `SymbolicSpec` | 符号输入形状 |
| 4. 抽象解释 | 图或 AST + 符号输入 | 正向传播、收集错误/前置条件、路径分叉 | 形状表、路径和约束 |
| 5. 结果消费 | 诊断或目标规格 | 输出契约、定位候选和修复搜索 | 契约、候选或评测结果 |

具体过程如下。

#### 准备：模型和输入

用户通过 CLI 指定模型类和形状，例如：

```powershell
shapefix contract examples/mlp.py:MLP --input-shape B,D
shapefix repair examples/mlp.py:MLP --target-shape 2,16 --expected-output 2,4
```

`load_model` 负责加载 `文件:类名` 并实例化模型。输入形状可以是具体整数（如 `2,16`），
也可以是符号（如 `B,D`）。同一命令中的所有张量共享形状变量，因此不同输入之间的维度关系
会被保留。

#### 第 1 步：选择前端

不同命令的前端路径略有区别：

- `shapefix analyze`：使用 fx 前端做直线图检查；
- `shapefix contract`：`auto` 模式下检查模型是否包含 `if/for/while`，有控制流时使用 AST，
  否则使用 fx；也可以用 `--frontend ast/fx` 强制；
- `shapefix repair`：使用 AST 前端，以便进行路径敏感分析、失败定位和源码编辑；
- `shapefix eval`：复用 `repair` 流程，并在其外部增加真实 PyTorch 执行验证。

fx 前端得到 SSA 图；AST 前端则构造一个小的符号解释器，支持分支和静态循环。
AST 解释器还维护 `env`、`pc`、`pre`、调用轨迹、循环栈和输出来源，因此同一个变量在不同路径
或不同循环迭代中可以具有不同抽象形状。这使它不仅是流敏感的，而且是路径敏感的。

#### 第 2 步：符号化

输入形状字符串被解析成符号维度。例如 `(B, S, H)` 会分配共享变量 `B`、`S`、`H`；
具体维度直接作为常量。fx 前端还需要用 `make_example_inputs` 生成追踪输入（符号维度取默认值 2），
AST 前端则把抽象输入绑定到函数参数、模块对象的 `self` 以及默认参数。

#### 第 3 步：前向抽象解释

对于模型中的每个操作：

1. 解析算子名和参数；
2. 找到转移函数；
3. 根据输入抽象形状计算输出形状；
4. 检查算子前置条件；
5. 记录错误约束、假设、未知算子或调用记录。

在 assume 模式下，`Linear`、`Conv`、`view`、`matmul` 等算子不立即终止分析，而是把失败条件记录到
约束集合中。这样，后续可以推断“哪些输入能让模型通过”，而不是只对一个输入报错。

对于 AST 路径：

- 遇到 `if` 时，分别克隆当前状态到 true/false 路径；
- 将条件加入路径条件 `pc`；
- 用 Z3 检查路径可行性，剪掉不可满足路径；
- 对静态循环展开迭代并记录循环上下文；
- 每次算子调用记录 `data_deps`、`control_origins`、`loop_stack` 等信息。

#### 第 4 步：契约或修复诊断

在 `contract` 模式中，路径收集完成后执行：

- 约束去重；
- 用 Z3 判断可满足性；
- 对不可行路径、必然失败路径和正常路径生成契约子句；
- 输出每条路径的 `condition`、`preconditions`、`output`；
- 在可满足时给出示例输入。

示例：

```text
inputs: x: (B, D)
preconditions: D == 8
output: (B, 4)
status: satisfiable
example inputs: (1, 8)
```

在 `repair` 模式中，具体测试会先按每个测试的形状构造 `SymbolicSpec`，反复调用 AST 分析并检查：

- 是否存在前置条件错误；
- 是否存在硬错误；
- 是否存在未建模算子；
- 输出形状是否与期望匹配。

符号目标则直接解析目标条件、期望输出或按路径期望，并在目标条件约束下检查每条目标可达路径。

#### 第 5 步：定位和动态切片

对失败的测试/目标路径，修复器确定起始位置：

- 前置条件失败的调用记录；
- 输出不匹配时 `return` 的 `output_deps`。

然后执行 `dynamic_backward_slice`：

```
从失败调用或输出来源出发
  -> 沿 data_deps 反向
  -> 沿 control_origins.deps 追溯条件中使用的形状计算
  -> 收集循环上下文
```

切片结果用于限制候选位置。输出不匹配时优先从输出来源反向切片；如果找不到输出来源，再回退到
路径上的调用集合。

#### 第 6 步：候选生成

针对切片中的调用生成候选：

- 模块维度修改：`Linear`、`Conv`、`BatchNorm`、`LayerNorm`、`Embedding`；
- 生产者/消费者方向修改；
- `Linear`/`Conv` adapter；
- `view/reshape` 目标修改；
- `Linear` 前插入 `flatten`；
- 显式 `matmul/bmm/mm` 前插入 `transpose`；
- `if` 条件取反；
- 多个候选的组合。

每个候选带有语义风险值。风险越高，越靠后。例如 `view` 修改风险低于模块参数修改，
后者低于 guard 修改。

#### 第 7 步：搜索和验证

修复器使用迭代加深搜索：

```
for depth in 1..max_edits:
    枚举 depth 个候选的组合
    跳过位置冲突的组合
    应用候选到模型副本和 AST
    重新分析所有测试/符号目标
    如果全部通过，保留为已验证候选
```

默认：

- 最多 2 个编辑；
- 最多 200 个候选；
- 最多 500 次候选验证；
- 按编辑数、语义风险和下游错误数排序。

验证候选时会重新运行 AST 分析器，而不是信任候选生成器自己的判断；具体测试检查所有形状测试，
符号目标检查目标条件下的所有可达路径。

#### 第 8 步：结果输出

修复结果包含：

- `status`：`repaired`、`already_satisfied`、`not_found` 等；
- 每个候选的编辑描述；
- 编辑数 `cost` 和语义风险 `risk`；
- 搜索次数；
- 可选 JSON 输出。

`repair` 返回的是候选，不直接修改源文件。候选描述了修改哪个模块参数、插入什么 adapter、
修改哪个 `view` 目标或翻转哪个 `if` 条件。

### 2.2 一个完整的修复例子

以 `MLP` 为例：

```python
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.fc2 = nn.Linear(16, 4)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))
```

目标测试为输入 `(2,16)`、期望输出 `(2,4)`：

1. 具体测试被转换成 `SymbolicSpec`；
2. AST 分析执行 `fc1` 时发现最后一维 16 与 `in_features=8` 不匹配；
3. 记录 `fc1` 错误，继续传播后续节点；
4. 切片从 `fc1` 错误记录反向定位，并保留相关数据/控制依赖；
5. 生成候选：
   - 在 `fc1` 前插入 `Linear(16,8)` adapter；
   - 将 `fc1.in_features` 改为 16；
6. 两个候选分别应用后重新分析所有测试，均通过形状验证；
7. 按风险排序，adapter 风险 3，模块参数修改风险 4。

命令输出会是：

```
status: repaired
candidates:
  1. insert Linear(16, 8) adapter before fc1  (cost=1, risk=3)
  2. fc1.in_features -> 16  (cost=1, risk=4)
```



### 2.3 评测工作流程

`shapefix eval` 与 `repair` 分离，流程为：

```
构造正确模型
  -> 注入已知错误
  -> 运行 shapefix repair
  -> 取出候选 edits
  -> apply_edits 到模型副本
  -> 真实 PyTorch 执行所有测试
  -> 统计 TPR/FPR 和 top-1/top-k
```

评测的独立性与 `repair` 的内部验证形成互补：

- `repair` 内部验证基于形状分析和 Z3；
- `eval` 额外使用真实 PyTorch 执行，检查候选在具体输入上是否真的可运行；
- 评测还包含不参与主 top-k 分母的 challenge suite 和 boundary suite。

## 3. 抽象域与形状分析

### 3.1 多项式形状域

输入维度用符号变量表示，维度表达式使用整系数多项式规范形，最大次数为 4。
形状变量在所有张量之间共享，因此可以保留跨层维度相关性，例如：

```
matmul:   a[-1] == b[-2]
view:     prod(input_shape) == prod(target_shape)
linear:   x[-1] == in_features
```

抽象值包括：

- `AbsTensor`：张量的形状、dtype 和 device；
- `AbsInt`：维度整数或符号表达式；
- `AbsTuple`：形状元组；
- `AbsBool`：形状约束或路径条件。

维度域采用平坦格：

```
⊥  ⊑  多项式  ⊑  ⊤
```

约束种类包括 `eq`、`ne`、`lt`、`le`、`gt`、`ge`、`broadcast`、`false` 以及逻辑组合。

当多项式结构相等可以直接判定时，不调用 Z3；需要判定约束可满足性、蕴含或冲突时再交给 Z3。

### 3.2 前端

- **fx 前端**：对直线模型使用 `torch.fx.symbolic_trace` 得到 SSA 图，再执行前向抽象解释；
- **AST 前端**：对包含 `if`、`for`、`while` 的模型使用基于 Python AST 的路径敏感解释器；
- AST 前端维护：
  - 当前环境；
  - 路径条件 `pc`；
  - 前置条件 `pre`；
  - 当前路径的调用记录；
  - 循环上下文；
  - 输出来源。

对于静态可展开的 `if`/`for`/`while`，前端分别生成路径或展开迭代；不可行的符号路径会被 Z3 剪枝。

### 3.3 受限自定义内联

AST 前端支持直线型自定义子模块和辅助方法的内联，例如：

```
self.encoder(x)
self._forward_impl(x)
```

被内联函数需要是直线代码：没有分支、循环或嵌套函数，并只有一个位于末尾的 `return`。
内联后：

- 内层模块路径会带前缀，例如 `encoder.fc`；
- `CallRecord.inlined` 和 `ControlOrigin.inlined` 标记内联来源；
- 内层模块的参数维度修改可以生成 `ModuleEdit`；
- 调用方的 `if` guard 候选仍然保留。

## 4. 形状契约推断

`shapefix contract` 在 assume 模式下执行分析：

- 正常传播形状；
- 将算子的前置条件收集为约束；
- 用 Z3 检查约束可满足性；
- 输出：
  - 输入形状；
  - 前置条件；
  - 输出形状；
  - 状态：`satisfiable` / `unsatisfiable` / unknown；
  - 示例输入。

例如 `MLP`：

```
inputs: x: (B, D)
preconditions: D == 8
output: (B, 4)
status: satisfiable
example inputs: (1, 8)
```

对于控制流模型，每条路径输出条件、前置条件和输出：

```
path 1:
  condition: S > 64
  preconditions: S*H == 64
  output: (B, 64)
path 2:
  condition: S <= 64
  preconditions: (none)
  output: (B, S*H)
```

路径不可行、路径必然失败或路径前置条件会被整理为契约子句。
在 `IfModel` 中，`S > 64` 时 `view(B,64)` 需要 `S*H == 64`，与 `S > 64` 和正整数维度冲突，
因此最终通过条件为 `S <= 64`。

## 5. 轨迹、provenance 与切片

每次调用记录 `CallRecord` 包含：

- `op`、模块路径、输入/输出形状和错误约束；
- `data_deps`：输入形状或值的来源；
- `control_origins`：当前路径经过的 `if/while`，其中 `ControlOrigin.deps` 记录条件表达式的数据来源；
- `loop_stack`：循环类型和迭代号；
- `inlined`：是否来自受限内联；
- 源码行列号。

每条最终路径的 `PathTrace` 还包含 `output_deps`，记录 `return` 输出值来自哪些调用。

形状算术、比较、属性访问和 `getitem` 的来源会传播到相关值上。
`dynamic_backward_slice` 从失败调用或输出来源出发：

```
沿 data_deps 反向
  -> 沿 control_origins.deps 追溯条件来源
  -> 收集切片中的循环上下文
```

修复时：

- 前置条件失败：从出错调用反向切片；
- 输出不匹配：从 `output_deps` 反向切片；
- 两者同时存在时取并集；
- 控制来源中的 `if` 进入 guard 候选。

## 6. 修复合成

### 6.1 修复目标

支持两类目标：

1. 具体形状测试 `ShapeTest`：一个或多个输入形状，以及可选期望输出；
2. 符号目标 `SymbolicTarget`：符号输入、目标条件、符号期望输出或按路径给出的期望输出。

目标还可以包含多个具体测试、多个符号目标或多个输入。修复时所有目标都必须满足。
具体形状测试与符号目标不能在同一 `RepairSpec` 中混合使用。

### 6.2 候选编辑

当前候选包括：

- `Linear` 的 `in_features/out_features`；
- `Conv1d/2d/3d` 的 `in_channels/out_channels`；
- `BatchNorm` 的 `num_features`；
- `LayerNorm` 的 `normalized_shape`；
- `Embedding` 的 `embedding_dim`；
- `Linear` adapter 和 `Conv` 1×1 adapter；
- `view/reshape` 的目标常量改为 `-1` 或期望维度；
- 在 `Linear` 前插入 `flatten(start)`；
- 在显式 `matmul/bmm/mm` 前插入 `transpose(-1,-2)`；
- `if` 条件取反；
- 多个编辑的组合。

候选按编辑数、语义风险排序。当前排序使用编辑数、风险值和下游错误数等字段。

### 6.3 搜索与验证

默认参数：

- 最多 2 个编辑；
- 最多 200 个候选；
- 最多 500 次候选验证。

搜索采用迭代加深：

```
先尝试 1 个编辑
再尝试 2 个编辑
找到已验证候选后停止更深搜索
```

候选应用后，修复器重新执行 AST 分析和 Z3 验证：

- 具体目标：检查所有形状测试；
- 符号目标：检查所有目标可达路径上的前置条件和输出；
- 原本通过的测试不能被破坏；
- 出现新错误或未知算子的候选会被拒绝。

修复输出是候选而非唯一正确答案。

### 6.4 自定义内联下的修复范围

内联模块内部的 `Linear/Conv` 等模块参数可以被修改，例如：

```
encoder.fc.in_features -> 16
```

但当前不会在内联函数内部生成 `view/guard/adapter/flatten/transpose` 源码编辑，
因为那需要修改子模块的另一个函数体。调用方的 `if` guard 仍可作为候选。

## 7. 评测设计

评测位于 `shapefix eval`，目标不是只检查形状分析器自己的结论，而是用真实 PyTorch 执行做独立验证。

### 7.1 Bug 注入

当前实现五类注入：

| 类型 | 做法 |
|---|---|
| `wrong_in_features` | 替换第一个 `Linear`，修改 `in_features` |
| `wrong_channels` | 替换第一个 `Conv`，修改 `in_channels` |
| `wrong_reshape` | 修改 `view/reshape` 目标常量 |
| `drop_transpose` | 删除 `matmul` 参数上的 `transpose` |
| `wrong_guard` | 反转一个 `if` 条件 |

### 7.2 评测流程

每个主 benchmark case：

1. 构造正确模型；
2. 注入一个形状错误；
3. 运行 `shapefix repair`；
4. 把每个候选 edit 应用到模型副本；
5. 用真实 PyTorch 执行所有测试；
6. 统计 TPR/FPR、形状修复、eager top-1/top-k、候选数和耗时。

其中：

- **TPR**：注入模型被形状诊断判为失败的比例；
- **FPR**：正确模型被形状诊断误报的比例；
- **eager top-k**：前 k 个候选中至少有一个真实执行通过，并且所有测试满足。

### 7.3 三组 suite

| suite | 数量 | 目的 |
|---|---:|---|
| 主 benchmark | 20 | 能力对齐的单 bug 基线 |
| challenge suite | 6 | 需要多个编辑的挑战用例 |
| boundary suite | 4 | 当前能力边界之外的用例 |

主 benchmark 覆盖五类 bug，每类 4 个 case。Challenge case 不计入主 top-k 分母，boundary case
单独展示行为边界。

## 8. 评测结果

### 8.1 主 benchmark

```text
cases: 20
correct models pass: 20/20
injected failures: 20/20
buggy detection TPR: 20/20
correct-model false positives FPR: 0/20
shape repaired: 20/20
eager top-1: 20/20
eager top-3: 20/20
mean repair time: 约 0.02s
```

主 benchmark 覆盖：

- Linear：两层、深层 MLP 和多输入模型；
- Conv：`Conv1d/Conv2d/Conv3d`；
- view/reshape：2D/3D/4D 输入；
- transpose：不同形状和两个参数位置；
- guard：不同阈值和复合条件。

### 8.2 Challenge suite

| case | 预期 | 结果 |
|---|---|---|
| `two_linear_bugs` | `repaired` | `repaired` |
| `three_linear_bugs` | `not_found` | `not_found` |
| `two_branch_bugs` | `repaired` | `repaired` |
| `two_conv_bugs` | `repaired` | `repaired` |
| `three_conv_bugs` | `not_found` | `not_found` |
| `two_view_bugs` | `repaired` | `repaired` |

```text
challenge cases: 6
repaired: 4
top1: 4/6
top3: 4/6
handled: 6/6
statuses: {'repaired': 4, 'not_found': 2}
```

两个需要 3 个编辑的 case 超过默认 `max_edits=2`，因此返回 `not_found`。
这组结果与主 benchmark 的 20/20 形成对照，展示了搜索深度和组合编辑的限制。

### 8.3 Boundary suite

| case | 预期 | 实际 |
|---|---|---|
| `custom_branch` | `not_found` | `not_found` |
| `inner_view` | `not_found` | `not_found` |
| `missing_unsqueeze` | `not_found` | `not_found` |
| `unsupported_rnn` | `not_found` | `not_found` |

```text
boundary cases: 4
handled as expected: 4/4
breakdown: {'not_found': 4}
```

### 8.4 测试与代码质量

- 83 个 pytest 测试通过；
- ruff 检查通过；
- mypy 检查通过；
- CLI 的 `analyze`、`contract`、`repair`、`eval` 均可运行。

## 9. 与 PyTorch 内置分析的关系

PyTorch 内置的 fx ShapeProp、FakeTensor/meta、`torch.export`、`torch.compile` 等机制主要用于
形状传播、图捕获、动态形状和编译执行。ShapeFix 与它们的关系是补充而非替代：

| 能力 | PyTorch 内置分析 | ShapeFix |
|---|---|---|
| 形状传播与执行 | 强，覆盖真实模型和算子 | 支持抽象解释和部分算子集合 |
| 显式形状契约 | 不直接提供 `D == 8` 这类接受域契约 | 支持前置条件和路径契约 |
| 故障定位 | 运行时异常和栈 | 调用级前置条件、provenance 和动态切片 |
| 自动修复 | 不提供修复候选 | 支持目标导向候选生成和验证 |
| 自定义控制流内联 | 由编译器/追踪机制处理 | 当前支持受限的直线内联 |

内置工具在真实模型覆盖、动态形状、性能和编译器集成方面更成熟；ShapeFix 的重点是
形状契约、错误解释和修复合成。

## 10. 局限性与威胁

### 10.1 评测本身的局限

- 主 benchmark 只有 20 个 case，且与当前修复能力对齐；
- 30 个 case 全部来自合成模型，没有真实大规模模型或公开缺陷集；
- 注入方式只有 5 类，没有覆盖 `permute`、`unsqueeze/squeeze`、`cat` 等形状变换；
- 没有真实数值语义验证，eager 只检查异常和形状；
- 没有系统性的消融实验和基线对比；
- 正确模型上的 FPR 在当前小样本上是 0，但不能因此推断总体误报率；
- 评测没有覆盖多输出、dtype/device、动态循环和复杂自定义模块。

### 10.2 分析与修复能力局限

- 形状域使用最大次数 4 的多项式，不能表达所有非线性或带 floor 除法的空间维关系；
- 静态循环可以展开，动态循环和循环边界修改不支持；
- 符号 `while` 条件不支持；
- AST 前端只覆盖 Python 子集，不支持 `try/except`、推导式、`*args/**kwargs` 等；
- 自定义模块和辅助方法只支持直线代码内联，且内部源码编辑受限；
- 修复候选不包括 `permute/unsqueeze/squeeze/expand` 插入；
- guard 候选只能整体取反，不能修改条件中的比较符、阈值或逻辑组合；
- 符号目标下模块维度只有在约束唯一确定时才能转换成具体常量；
- 默认搜索最多 2 个编辑，三个编辑的挑战 case 会失败；
- 候选搜索有候选数和验证次数上限，不是完备搜索；
- 修复结果仍是候选，不写回源码。

### 10.3 语义和工程质量威胁

- 模块参数修改会重建模块并重新初始化权重；
- adapter 增加新的随机参数，不保留原始数值行为；
- 修复验证本身是形状分析级别，eager 验证在独立 benchmark 中执行；
- 未实现 eager 验证接入 `repair` 主流程；
- `eval` 只捕获测试异常和输出形状，不检查数值正确性；
- 当前没有源码补丁生成和自动写回。

## 11. 未来工作

可以优先考虑：

1. 支持 `permute/unsqueeze/squeeze/expand` 的候选生成和形状变换 BFS；
2. 支持条件表达式内部的比较符、阈值和逻辑组合修改；
3. 支持自定义模块/辅助方法中的路径敏感内联；
4. 增加动态循环的抽象解释或明确的循环不变量处理；
5. 将 eager 验证作为 `repair` 的可选验证步骤；
6. 生成源码级 patch，并支持写回；
7. 扩大 benchmark 到真实模型和更多缺陷类型；
8. 增加误报分析、消融实验和与其他工具的对比。

## 12. 总结

ShapeFix 当前已经形成：

```
抽象域与算子分析
  -> 路径敏感契约推断
  -> provenance 与动态切片
  -> 修复目标与候选生成
  -> 组合搜索和重新分析验证
  -> 独立 eager benchmark
```

它在当前支持范围内可以完成形状检查、契约推断、错误定位和自动修复，并通过 20 个主 benchmark
case、6 个 challenge case 和 4 个 boundary case 展示了能力与边界。主要限制集中在真实模型覆盖、
形状变换候选的完整性、动态控制流、源码写回和更大规模的系统评测上。

## 13. 运行环境与依赖

### 13.1 已验证环境

当前实现和评测在以下环境中验证：

- 操作系统：Windows
- Python：3.13.2
- PyTorch：2.15.0+cpu
- z3-solver：5.5.0
- numpy：2.5.5
- rich：15.0.0

项目要求 Python >= 3.11。安装说明同时提供了 Windows 和 Linux/macOS 的虚拟环境命令；
当前 30 个评测 case 和耗时数据均在 CPU 环境中产生，未在 GPU 上进行验证。

### 13.2 依赖

核心运行依赖：

- `torch >= 2.3`
- `z3-solver >= 4.12`
- `numpy >= 1.26`
- `rich >= 13.0`

开发与测试依赖：

- `pytest`
- `hypothesis`
- `ruff`
- `mypy`
- `sympy`

完整依赖列表，包括项目声明中的其它运行和可选依赖，见根目录的 `pyproject.toml`。

### 13.3 安装

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Linux / macOS：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## 14. 复现

```powershell
pytest
ruff check src tests
mypy
shapefix eval
shapefix eval --json
```

单独运行功能示例：

```powershell
shapefix contract examples/mlp.py:MLP --input-shape B,D
shapefix repair examples/mlp.py:MLP --target-shape 2,16 --expected-output 2,4
```

报告中的评测耗时受机器和当前负载影响，结果数值以 `shapefix eval` 的实际输出为准。
