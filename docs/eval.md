# 修复评测

评测脚本位于 `shapefix.eval.benchmark`，通过以下命令运行：

```powershell
shapefix eval
shapefix eval --json
shapefix eval --top-k 3
```

## 当前评测范围

本批评测覆盖以下五类错误。每个 case 都是：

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
| `linear_deep` | `wrong_in_features` | `(2,16)->(2,8)` |
| `linear_two_input` | `wrong_in_features` | `(2,8);(2,8)->(2,4)` |
| `conv1d_a` | `wrong_channels` | `(2,3,8)->(2,4,8)` |
| `conv3d_a` | `wrong_channels` | `(2,3,4,4,4)->(2,4,4,4,4)` |
| `view_c` | `wrong_reshape` | `(2,4,8,8)->(2,256)` + 通过测试 |
| `view_d` | `wrong_reshape` | `(2,8,7)->(2,8,7)` + 通过测试 |
| `transpose_arg1_wide` | `drop_transpose` | `(2,6,8)->(2,6,6)` + 通过测试 |
| `transpose_arg0_wide` | `drop_transpose` | `(2,4,8)->(2,8,8)` + 通过测试 |
| `guard_c` | `wrong_guard` | `(2,24)->(2,5)` + `(2,12)->(2,2)` |
| `guard_d` | `wrong_guard` | `(2,12)->(2,3)` + `(2,8)->(2,4)` |

## 主 benchmark 当前结果

运行 `shapefix eval` 得到的首批结果为：

```
cases: 20
correct models pass: 20/20
injected failures: 20/20
buggy detection TPR: 20/20
correct-model false positives FPR: 0/20
shape-level repaired: 20/20
eager top-1: 20/20
eager top-3: 20/20
mean repair time: 约 0.02s
```

当前每个 case：

- 正确模型全部通过测试；
- 注入后全部能触发失败；
- `repair_model` 的形状诊断能检出全部注入错误，且在正确模型上不报错；
- 修复器全部生成已通过形状分析的候选；
- 前 1 个候选经真实 PyTorch 执行全部满足测试；
- 因此 top-1 / top-3 在这个小基准上都是 10/10。

## 挑战用例

挑战用例仍然使用当前支持的候选类型，但需要多个编辑：

| case | 预期 | 说明 |
|---|---|---|
| `two_linear_bugs` | `repaired` | 两个 Linear 的 `in_features` 同时错误，需要 2 个编辑 |
| `three_linear_bugs` | `not_found` | 三个 Linear 同时错误，超出默认 `max_edits=2` |
| `two_branch_bugs` | `repaired` | 两个分支各有一个 Linear 错误，需要 2 个编辑 |
| `two_conv_bugs` | `repaired` | 两个 Conv2d 的 `in_channels` 同时错误，需要 2 个编辑 |
| `three_conv_bugs` | `not_found` | 三个 Conv2d 同时错误，超出默认 `max_edits=2` |
| `two_view_bugs` | `repaired` | 两个 view 目标同时错误，需要 2 个编辑 |

当前结果：

```
challenge cases: 6
repaired: 4
top1: 4
top3: 4
statuses: {'repaired': 4, 'not_found': 2}
```

这组结果与主 benchmark 的 10/10 对照，展示了单 bug 基线与多编辑挑战之间的差距。

## 边界用例

`shapefix eval` 还会单独运行一组边界 case，记录当前能力边界之外的行为：

| case | 预期状态 | 说明 |
|---|---|---|
| `custom_branch` | `not_found` | 自定义模块内部控制流未展开 |
| `inner_view` | `not_found` | 内联模块内部 view 不生成源码编辑 |
| `missing_unsqueeze` | `not_found` | 缺少 squeeze/unsqueeze 候选 |
| `unsupported_rnn` | `not_found` | RNN 算子未建模 |

当前结果：

```
boundary cases: 4
handled as expected: 4
breakdown: {'not_found': 4}
```

边界 case 不计入上面的 top-1/top-k 分母，用来单独展示工具的行为边界。

## 指标含义

- **correct models pass**：确保 bench case 的正确模型本身有效；
- **injected failures**：确保注入确实制造了失败；
- **TPR / FPR**：注入模型被形状诊断检出的比例，以及正确模型被误报的比例；
- **shape repaired**：`shapefix repair` 返回 `status=repaired`；
- **eager verified**：候选 edit 应用到模型后，真实 PyTorch 执行满足所有测试；
- **top-1 / top-k**：按候选排序取前 1 / 前 k 个，是否至少有一个真实执行通过。
