# Benchmark

目前内置的 bug 注入修复评测位于 `shapefix.eval.benchmark`，直接运行：

```powershell
shapefix eval
shapefix eval --json
shapefix eval --top-k 3
```

当前第一批 case、注入类型、指标和限制见 [docs/eval.md](../docs/eval.md)。

`shapefix.eval.inject` 已实现五类注入：

- `wrong_in_features`
- `wrong_channels`
- `wrong_reshape`
- `drop_transpose`
- `wrong_guard`

原计划中的 `drop_unsqueeze`、`swap_permute`、`wrong_cat_dim`、`wrong_batch` 还未实现，
因为当前修复器还没有对应候选；它们保留在 `BugKind` 枚举中供后续扩展。
