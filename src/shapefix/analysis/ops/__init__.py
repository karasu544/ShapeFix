"""按算子类别划分的转移函数。

每个子模块通过 :func:`shapefix.analysis.registry.register` 注册到全局表。
导入本包即触发全部注册。
"""

from shapefix.analysis.ops import (  # noqa: F401
    attention,
    conv,
    elementwise,
    linear,
    misc,
    norm,
    pool,
    reduction,
    shape,
)
