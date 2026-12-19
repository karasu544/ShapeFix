# Benchmark

目前内置的 bug 注入修复评测位于 `shapefix.eval.benchmark`，直接运行：

```powershell
shapefix eval
shapefix eval --json
shapefix eval --top-k 3
```

当前 case、注入类型和指标见 [docs/eval.md](../docs/eval.md)。

`shapefix.eval.inject` 包含五类注入：

- `wrong_in_features`
- `wrong_channels`
- `wrong_reshape`
- `drop_transpose`
- `wrong_guard`
