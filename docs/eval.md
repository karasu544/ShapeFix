# 修复评测

评测脚本位于 `shapefix.eval.benchmark`，通过以下命令运行：

```powershell
shapefix eval
shapefix eval --json
shapefix eval --top-k 3
```

## 当前评测范围

本批评测只覆盖当前修复器已经支持的五类错误。每个 case 都是：

1. 实例化正确模型；
2. 注入一个已知形状错误；
3. 运行 `shapefix repair`；
4. 把每个候选 edit 真正应用到模型副本；
5. 用真实 PyTorch 执行模型，检查无异常且输出形状符合目标；
6. 统计 top-1/top-k 与耗时。

因此，评测中的“修复成功”不是只相信形状分析器自己的结论，而是经过了一次独立的 PyTorch 执行检查。

### 支持的注入类型

| 注入类型 | 做法 |
|---|---|
| `wrong_in_features` | 替换第一个 `Linear`，把 `in_features` 改大 |
| `wrong_channels` | 替换第一个 `Conv`，把 `in_channels` 改错 |
| `wrong_reshape` | 修改 `view/reshape` 的目标常量 |
| `drop_transpose` | 删除 `matmul` 某个参数上的 `transpose` |
| `wrong_guard` | 反转一个 `if` 条件 |

`eval/inject.py` 中仍保留原计划的 8 类枚举，其余 4 类（`drop_unsqueeze`、`swap_permute`、`wrong_cat_dim`、`wrong_batch`）当前没有对应注入器，因为修复器还没有相应候选。

## 当前 case

| case | bug 类型 | 目标测试 |
|---|---|---|
| `linear_mlp_a` | `wrong_in_features` | `(2,8) -> (2,4)` |
| `linear_mlp_b` | `wrong_in_features` | `(3,12) -> (3,5)` |
| `conv_a` | `wrong_channels` | `(2,3,8,8) -> (2,8,8,8)` |
| `conv_b` | `wrong_channels` | `(2,6,6,6) -> (2,4,6,6)` |
| `view_a` | `wrong_reshape` | `(2,8,7)->(2,56)` + 通过测试 |
| `view_b` | `wrong_reshape` | `(2,4,7)->(2,28)` + 通过测试 |
| `transpose_arg1` | `drop_transpose` | `(2,8,4)->(2,8,8)` + 通过测试 |
| `transpose_arg0` | `drop_transpose` | `(2,8,4)->(2,4,4)` + 通过测试 |
| `guard_a` | `wrong_guard` | `(2,16)->(2,2)` + `(2,8)->(2,4)` |
| `guard_b` | `wrong_guard` | `(2,12)->(2,3)` + `(2,4)->(2,6)` |

## 当前结果

运行 `shapefix eval` 得到的首批结果为：

```
cases: 10
correct models pass: 10/10
injected failures: 10/10
shape-level repaired: 10/10
eager top-1: 10/10
eager top-3: 10/10
mean repair time: 约 0.026s
```

当前每个 case：

- 正确模型全部通过测试；
- 注入后全部能触发失败；
- 修复器全部生成已通过形状分析的候选；
- 前 1 个候选经真实 PyTorch 执行全部满足测试；
- 因此 top-1 / top-3 在这个小基准上都是 10/10。

## 指标含义

- **correct models pass**：确保 bench case 的正确模型本身有效；
- **injected failures**：确保注入确实制造了失败；
- **shape repaired**：`shapefix repair` 返回 `status=repaired`；
- **eager verified**：候选 edit 应用到模型后，真实 PyTorch 执行满足所有测试；
- **top-1 / top-k**：按候选排序取前 1 / 前 k 个，是否至少有一个真实执行通过。

## 当前评测限制

- 只有 10 个小模型 case，规模很小；
- 只覆盖当前支持的 5 类 bug；
- Linear/Conv 的输入维度 bug 没有额外的“原本通过”测试，因为改错输入维度后不存在同时被正确模型和错误模型接受的公共输入；
- 注入后新建错误模块会随机初始化权重，但本评测只检查形状，不检查数值；
- 不包含真实大规模模型、动态控制流、多输出、dtype/device 场景；
- 尚未统计误报率（正确模型上的错误报告）和消融实验；
- 仍不写回源码，eager 验证是在内存模型副本上进行的。

后续如果补上 `permute/unsqueeze/cat` 等候选，可以扩大评测 bug 类型；当前先以“能力对齐的四类 + guard”作为第一版基线。
