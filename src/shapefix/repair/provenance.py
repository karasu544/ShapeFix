"""动态依赖与反向切片辅助。"""

from __future__ import annotations

from dataclasses import dataclass

from shapefix.frontend.ast_frontend import CallRecord, ControlOrigin


@dataclass
class DynamicSlice:
    """从失败点反向可达的调用记录，以及相关的 if 控制来源。"""

    records: list[CallRecord]
    control_origins: list[ControlOrigin]


def dynamic_backward_slice(records: list[CallRecord], start_record_ids: set[int]) -> DynamicSlice:
    """沿数据依赖从失败调用反向求动态切片。"""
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
    ordered = sorted(selected.values(), key=lambda record: record.record_id)
    origins: list[ControlOrigin] = []
    seen: set[tuple[int, int, str | None]] = set()
    for record in ordered:
        for origin in record.control_origins:
            key = (origin.lineno, origin.col_offset, origin.branch)
            if key not in seen:
                seen.add(key)
                origins.append(origin)
    return DynamicSlice(records=ordered, control_origins=origins)
