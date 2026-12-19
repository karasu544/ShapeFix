"""动态依赖与反向切片辅助。"""

from __future__ import annotations

from dataclasses import dataclass

from shapefix.frontend.ast_frontend import CallRecord, ControlOrigin, LoopContext


@dataclass
class DynamicSlice:
    """从失败点反向可达的调用记录、控制来源和循环上下文。"""

    records: list[CallRecord]
    control_origins: list[ControlOrigin]
    loop_contexts: list[LoopContext]


def dynamic_backward_slice(records: list[CallRecord], start_record_ids: set[int]) -> DynamicSlice:
    """沿数据/控制依赖从失败调用反向求动态切片。"""
    by_id = {record.record_id: record for record in records}
    selected: dict[int, CallRecord] = {}
    stack = list(start_record_ids)
    while stack:
        rid = stack.pop()
        if rid in selected:
            continue
        record = by_id.get(rid)
        if record is None:
            continue
        selected[rid] = record
        stack.extend(record.data_deps)
        for origin in record.control_origins:
            stack.extend(origin.deps)
    ordered = sorted(selected.values(), key=lambda record: record.record_id)
    origins: list[ControlOrigin] = []
    seen: set[tuple[int, int, str | None, tuple[int, ...], bool]] = set()
    loop_contexts: list[LoopContext] = []
    seen_loops: set[tuple[str, int, int, int]] = set()
    for record in ordered:
        for origin in record.control_origins:
            control_key = (
                origin.lineno,
                origin.col_offset,
                origin.branch,
                origin.deps,
                origin.inlined,
            )
            if control_key not in seen:
                seen.add(control_key)
                origins.append(origin)
        for context in record.loop_stack:
            loop_key = (context.kind, context.lineno, context.col_offset, context.iteration)
            if loop_key not in seen_loops:
                seen_loops.add(loop_key)
                loop_contexts.append(context)
    return DynamicSlice(
        records=ordered,
        control_origins=origins,
        loop_contexts=loop_contexts,
    )
