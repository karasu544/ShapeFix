# ShapeFix

> 基于抽象解释与搜索的 PyTorch 张量形状错误检测与修复

ShapeFix 把 PyTorch 模型经 `torch.fx` 转为 SSA 形式的计算图，用多项式规范形表示符号维度，
在图上做前向抽象解释；发现形状错误后用 Z3 生成可执行的具体反例，再用目标导向的变换搜索
合成候选修复。

## 环境

- Python **3.13.2**，虚拟环境位于 `.venv/`
- 该 venv 基于 `D:\新建文件夹\python.exe`，**请勿移动或删除该目录**，否则 venv 会失效
- 包索引已指向清华镜像（配置在 `.venv\pip.ini`）

## 安装

```powershell
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
# 需要真实模型做评测时
pip install -e ".[bench]"
```

## 常用命令

```powershell
pytest                      # 全部测试
pytest -m "not slow"        # 跳过慢测试
ruff check src tests        # 静态检查
mypy                        # 类型检查
python scripts\smoke.py     # 环境自检
shapefix --help             # CLI
```

## 目录结构

```
shapefix/
├── src/shapefix/
│   ├── domain/        # 抽象域：多项式规范形、AbsVal、具体化
│   ├── frontend/      # fx 追踪、维度符号化
│   ├── analysis/      # 转移函数、引擎、错误表示
│   │   └── ops/       # 按类别划分的算子规则
│   ├── solver/        # Z3 编码与反例生成
│   ├── repair/        # 目标形状推导、变换搜索、排序
│   ├── eval/          # bug 注入、反例验证、基准
│   ├── viz/           # 可视化
│   └── cli.py
├── tests/             # 差分测试为主
├── examples/          # 可运行的示例模型
├── benchmarks/        # 模型清单与注入脚本产出的用例
├── scripts/           # 环境自检、批处理脚本
└── docs/              # proposal、设计文档
```

## 里程碑

| 周 | 目标 |
|---|---|
| W1 | 多项式域 + fx 前端 + 5 个算子，跑通最小闭环 |
| W2 | 40 个算子 + 错误检测 |
| W3 | Z3 反例 + 真实执行验证 + 假阳性过滤 |
| W4 | 修复合成 |
| W5 | 评测、消融、真实案例 |
| W6 | 报告与 demo |

## 设计约定

1. **维度用多项式规范形表示**，结构相等即多项式相等，等式判断不依赖 Z3。
2. **所有张量共享同一组形状变量**，保留跨张量的维度相关性。
3. **Z3 只做兜底**：多项式相等先比规范形，冲突时才编码求解，并设超时。
4. **反例必须经过真实 PyTorch 执行验证**，反例有效率是核心指标之一。
5. 修复输出是**候选**而非答案，按语义风险排序，评测用 top-k 命中率。
