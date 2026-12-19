# 修复合成

## 目标

修复器支持两种目标。

### 1. 具体形状测试

```python
ShapeTest(input_shapes=((2, 16),), expected_output=(2, 4))
# 单输入简写仍可用：
ShapeTest((2, 16), (2, 4))
```

- 每个测试可以包含多个输入形状，按顺序对应 forward 的参数；
- 输入和期望输出都是具体整数元组；
- 可以给多个测试，包括原本通过的测试。原本通过的测试相当于课件里的“通过测试”，
  用来做灵活性（flexibility）检查。

CLI 用分号分隔多个输入：

```powershell
shapefix repair examples/repair.py:TwoInputModel `
  --target-shape "2,16;2,16" --expected-output 2,4
```

### 2. 符号目标

```python
SymbolicTarget(
    inputs=(("B", "D"),),
    condition="D == 16",
    expected_tokens=("B", "4"),
)
```

多输入：

```python
SymbolicTarget(
    inputs=(("B", "D"), ("B", "D")),
    condition="D == 16",
    expected_tokens=("B", "4"),
)
```

按路径给出不同期望输出：

```python
SymbolicTarget(
    inputs=(("B", "D"),),
    condition="D == 16 or D == 8",
    expected_cases=(
        ExpectedOutput("D > 8", ("B", "2")),
        ExpectedOutput("D <= 8", ("B", "4")),
    ),
)
```

CLI：

```powershell
shapefix repair examples/mlp.py:MLP `
  --target-shape B,D --target-condition "D == 16" --expected-output B,4

# 多输入
shapefix repair examples/repair.py:TwoInputModel `
  --target-shape "B,D;B,D" --target-condition "D == 16" --expected-output B,4

# 按路径期望输出
shapefix repair examples/repair.py:BranchLinear `
  --target-shape B,D --target-condition "D == 16 or D == 8" `
  --expected-output "D > 8 => B,2 | D <= 8 => B,4"

# 多个符号目标
shapefix repair examples/control_flow.py:IfModel `
  --target-shape B,S,H --target-condition "S > 64" --expected-output B,S*H `
  --target-shape B,S,H --target-condition "S <= 64" --expected-output B,S*H
```

- 输入维度可以是符号变量，`condition` 是额外的目标条件；
- 期望输出可以是符号表达式，例如 `B,S*H`；
- `expected_cases` 中的每个 case 有条件和期望输出；路径只有在**至少一个适用的 case**
  的输出被 Z3 验证成立时才算通过；如果目标有期望输出但没有任何 case 适用，则判定失败；
- 多个符号目标写在 `RepairSpec.symbolics` 中，所有目标都必须满足；
- 验证检查：

```
对每个目标的每条目标可达路径 p：
    T ∧ pc_p  =>  pre_p
    对至少一个适用的期望输出 O：
        T ∧ pc_p  =>  output_p == O
```

这里的 `=>` 用 Z3 检查不可满足性。

## 流程

```
分析目标
  -> 得到每条路径的 Contract、轨迹 CallRecord、路径条件 pc
  -> 找出目标可达且失败的路径
  -> 从失败调用/输出反向切片，定位数据来源、if/while 条件和循环迭代
  -> 生成候选 edits（模块维度 / view / guard / adapter / shape op）
  -> 按编辑数迭代加深
  -> 应用候选，重新分析所有目标路径（重新展开分支和静态循环）
  -> 用形状分析或 Z3 蕴含验证
  -> 按 cost / risk 排序输出
```

## 动态依赖与切片

每次算子调用 `CallRecord` 记录：

- `record_id`：本次调用的唯一编号；
- `data_deps`：输入形状/张量值来自哪些先前调用；
- `control_origins`：当前路径经过了哪些 `if/while`，以及条件表达式的数据来源 `deps`；
- `loop_stack`：当前所在的循环和迭代号；
- 源码行列号。

除此之外：

- 形状算术、比较、取负、属性访问（`x.shape`、`x.ndim`、`T` 等）会把底层来源传播到结果上；
- `size`、`shape[i]` 等调用进入调用轨迹；
- 每条路径有 `output_deps`，记录 `return` 的输出值来自哪些调用。

`dynamic_backward_slice(records, start_ids)`：

```
从失败的调用 / 输出来源出发
  -> 沿 data_deps 反向求可达调用
  -> 沿 control_origins.deps 继续反向追溯条件表达式来源
  -> 收集切片中的循环上下文（loop_stack）
```

候选生成时：

- 前置条件失败：从出错调用反向切片；
- 输出不匹配：从 `return` 的 `output_deps` 反向切片；如果输出没有可追踪来源，则退回路径上的全部调用；
- 控制来源中的 `if` 进入 guard 候选（取反条件，即谓词翻转）。

当前仍然不是完整程序切片：没有为赋值、返回、表达式、分支/循环条件建立统一的语句级事件节点；
循环上下文已记录但候选生成还不会针对单个迭代生成不同的源码编辑；条件表达式内部的常量/比较符也不能直接作为候选。

## 自定义模块与辅助方法的受限内联

当前受限内联支持分析以下调用：

```python
return self.encoder(x)
return self._forward_impl(x)
```

条件：

- `self.encoder` 是自定义 `nn.Module`，其 `forward` 是用户 Python 代码；
- `self._forward_impl` 是用户定义的辅助方法；
- 被内联函数必须是直线代码：没有 `if/for/while/IfExp/try/raise/yield/lambda/嵌套函数`；
- 只有一个 `return`，且位于函数体最后；
- 参数支持位置参数、关键字参数和默认值，不支持 `*args/**kwargs`；
- 递归、内联层级过深会拒绝。

内联后：

- 记录的 `module_path` 带前缀，例如自定义模块内部的 `linear` 变成 `encoder.fc`；
- `CallRecord.inlined=True`，`ControlOrigin.inlined=True` 用于区分内联来源；
- 内层模块的参数维度修改仍可生成，例如 `encoder.fc.in_features`；
- 调用方 `if` 产生的 guard 候选仍然保留；
- 内层模块的 module path 可以继续被 `ModuleEdit` 使用。

当前受限内联不支持：

- 自定义模块/辅助方法内部的分支、循环、多个 return、路径敏感展开；
- 自定义模块/辅助方法内部的 `view`、guard、`flatten/transpose`、adapter 等源码编辑；
- `torch`/`torchvision` 内置模块或方法的展开；
- 独立函数、闭包、递归函数；
- 动态循环和循环边界修改。

含分支/循环的自定义模块当前退回为未建模算子；含分支/循环的辅助方法报 unsupported。
示例：

```powershell
shapefix repair examples/repair.py:CustomModuleModel `
  --target-shape 2,16 --expected-output 2,4
# encoder.fc.in_features -> 16

shapefix repair examples/repair.py:HelperModel `
  --target-shape 2,16 --expected-output 2,4
# fc.in_features -> 16
```

## 候选类型

### 模块维度修改（风险 4）

- `Linear`：`in_features` / `out_features`；
- `Conv1d/2d/3d`：`in_channels` / `out_channels`；
- `BatchNorm1d/2d/3d`：`num_features`；
- `LayerNorm`：`normalized_shape`；
- `Embedding`：`embedding_dim`；
- 支持消费者改输入和生产者改输出两个方向（包括 Embedding 输出维度、Conv 输出通道）；
- 输出不匹配时尝试最后一个 `Linear/Conv/Embedding` 的输出维度。

### `view/reshape` 目标修改（风险 2–3）

- 常量改为 `-1`；
- 常量改为期望输出对应维度（仅当该维度在当前路径下是唯一确定值时）；
- 整个目标改成 `(size(0), -1)`。

静态循环体内的一处源码修改会作用于所有迭代，验证时重新展开循环。

### guard 修改（风险 5）

根据控制来源把 `if` 条件取反。例如：

```python
if S > 64:       # 改成 if not (S > 64):
```

这是课件中谓词翻转的简化版。只有当修改后所有目标测试/目标路径都通过时才保留。

### adapter 插入（风险 3）

对 `Linear` 的 `in_features` 不匹配，插入一个 `Linear(d, in_features)` adapter；
对 `ConvNd` 的 `in_channels` 不匹配，插入一个 1×1 的 `ConvNd(d, in_channels)` adapter。

- 不修改原有模块的权重形状；
- 新增一个可训练层；
- 例如 `MLP` 目标 `(2,16) -> (2,4)` 会同时给出：
  - `insert Linear(16, 8) adapter before fc1`
  - `fc1.in_features -> 16`
- Conv 示例：`insert conv2d 1x1 adapter (4 -> 3) before conv`

### 调用参数形状操作（风险 2–3）

- `flatten(start_dim)`：在 Linear 调用前把高维输入展平；当从某个维度起、后面各维乘积等于
  `in_features` 时生成；
- `transpose(-1, -2)`：在 `matmul/bmm/mm` 调用前转置某个操作数；当转置后内维匹配时生成。

例如：

```python
# 输入 (2, 8, 8)，fc 需要 64 维
self.fc(x)                   # 改为 self.fc(x.flatten(1))

# 输入 (2, 8, 4)，需要 x @ x
torch.matmul(x, x)           # 改为 torch.matmul(x, x.transpose(-1, -2))
```

## 搜索与验证

- 先尝试 1 个编辑，再尝试 2 个（`--max-edits` 可调）；
- 组合中冲突的编辑会跳过；
- 每个候选在模型副本和 forward AST 副本上重新分析；
- 验证内容包括：
  - 所有目标路径没有错误、未知算子、硬错误；
  - 具体目标：前置条件成立、输出匹配、原本通过的测试仍通过；
  - 符号目标：对所有目标可达路径，Z3 确认 `T ∧ pc => pre` 和输出蕴含；
  - 静态循环每一轮迭代重新检查；
  - 分支按修改后的形状重新判定；
- 搜索预算 500 次候选验证。

排序：

```
已验证 > 编辑数少 > 语义风险低 > 下游错误少
```

## 示例

### 具体目标：`MLP`

```powershell
shapefix repair examples/mlp.py:MLP --target-shape 2,16 --expected-output 2,4
```

当前候选：

```
insert Linear(16, 8) adapter before fc1
fc1.in_features -> 16
```

### 输出不匹配

```powershell
shapefix repair examples/mlp.py:MLP --target-shape 2,8 --expected-output 2,8
# fc2.out_features -> 8
```

### `BadMLP` 的两个方向

```
fc2.in_features -> 16
fc1.out_features -> 32
```

### 符号目标：`IfModel`

```powershell
shapefix repair examples/control_flow.py:IfModel --target-shape B,S,H --expected-output B,S*H
```

结果：

```
forward:3 view/reshape target constant -> -1
```

即把 `view(B, 64)` 改成 `view(B, -1)`，Z3 验证对所有 `B,S,H` 都满足
`T ∧ pc => pre` 且输出等于 `B*S*H`。

### 符号目标 + 条件：`MLP`

```powershell
shapefix repair examples/mlp.py:MLP --target-shape B,D --target-condition "D == 16" --expected-output B,4
```

候选：

```
insert Linear(16, 8) adapter before fc1
fc1.in_features -> 16
```

### 分支与 guard

`IfModel` 具体目标 `(2,128,8)->(2,1024)` 在没有其他通过测试时，候选还包括：

```
forward:2 if condition -> not (...)
```

它的风险高于 view 修改，排序靠后。

## 已知限制

1. **候选类型**：没有 `permute/unsqueeze/squeeze/expand` 插入；没有多层 adapter、投影层搜索；
   没有 BatchNorm/LayerNorm 以外的归一化模块参数。
2. **动态切片仍非完整**：没有统一的语句/表达式事件节点，赋值/返回/表达式本身不进入依赖图；
   循环条件和迭代号已经记录，但候选生成还不会按单个迭代生成不同源码编辑；
   条件表达式内部的常量/比较符不能直接作为候选；输出不匹配在找不到 `output_deps` 时退回全部调用。
3. **符号目标候选推导有限**：模块维度/期望维度只有在目标条件下唯一确定时才能成为具体常量；
   符号输出主要靠 `view` 修改，不能自动推导一般符号表达式的新模块参数。
4. **目标规格限制**：期望输出是单个张量形状，不支持多输出 tensor tuple；目标条件
   只支持 `+ - *`、整数幂、比较和 `and/or/not`，不支持 `//`、`%` 和带符号的任意复杂表达式；
   输入张量的顺序必须与 forward 参数一致。
5. **循环**：静态循环展开验证；动态循环和循环边界修改不支持。
6. **控制流**：guard 只支持对 `if` 条件整体取反；不支持改比较符、改阈值、改循环条件。
7. **模块修改会改变权重形状**；adapter 保留原模块权重但新增参数。候选不做权重迁移或训练。
8. **不写回源文件**：只在内存副本上验证，CLI 输出编辑描述，不生成源码 patch。
9. **修复候选验证本身是形状分析验证**，不在 `repair` 流程内执行 eager；独立评测命令
   `shapefix eval` 会额外用真实 PyTorch 执行候选做交叉验证。遇到未知算子会判定候选不通过。
10. **搜索不完备**：候选集、编辑数和候选验证次数都有上限；`not_found` 只表示范围内没找到。
11. **自定义子模块/辅助方法仅支持受限直线内联**：要求无分支/循环、单 return；
    只支持内层模块参数修改，不支持内部 view/guard/adapter；库模块/方法、独立函数、递归和动态循环不支持。
12. **未实现**：频谱/分支覆盖可疑度排序、Delta Debugging/ProbDD 编辑集最小化、
    算法式调试的交互消歧。
