"""Replay a trace with changed durations, and measure slack.

Dependencies are inferred from timing: a span is assumed to wait for every earlier
sibling that had ended when it started. The time between that point and the start
is the parent's own work. This can overstate dependencies between independent
chains, which makes predicted savings conservative.
"""

import heapq
from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import replace

from agentnitro.core.model import TOLERANCE_NS, Span, Trace


def replay(
    trace: Trace,
    factors: Mapping[str, float] | None = None,
    start_with: Mapping[str, str] | None = None,
) -> Trace:
    """Return the trace as it would have run.

    Args:
        trace: The observed run.
        factors: Span ID to a multiplier on that span's own time (0.5 is twice as fast).
        start_with: Span ID to an earlier sibling it should start together with.
    """
    factors = factors or {}
    start_with = start_with or {}
    durations: dict[str, int] = {}
    offsets: dict[str, int] = {}

    for span_id in reversed(trace.order):
        span = trace.spans[span_id]
        factor = factors.get(span_id, 1.0)
        ready_old, ready_new = span.start_ns, 0
        done_old, done_new = span.start_ns, 0
        running: list[tuple[int, int, int]] = []
        for index, child in enumerate(trace.children_of(span_id)):
            while running and running[0][0] <= child.start_ns + TOLERANCE_NS:
                old, _, new = heapq.heappop(running)
                ready_old, ready_new = max(ready_old, old), max(ready_new, new)
            leader = start_with.get(child.span_id)
            if leader is not None:
                offset = offsets[leader]
            else:
                offset = ready_new + _scale(child.start_ns - ready_old, factor)
            offsets[child.span_id] = offset
            end_new = offset + durations[child.span_id]
            heapq.heappush(running, (child.end_ns, index, end_new))
            if trace.waited_on(child, span):
                done_old, done_new = max(done_old, child.end_ns), max(done_new, end_new)
        durations[span_id] = max(0, done_new + _scale(span.end_ns - done_old, factor))

    spans: dict[str, Span] = {}
    starts = {trace.root_id: trace.root.start_ns}
    for span_id in trace.order:
        start = starts[span_id]
        spans[span_id] = replace(
            trace.spans[span_id], start_ns=start, end_ns=start + durations[span_id]
        )
        for child_id in trace.children.get(span_id, ()):
            starts[child_id] = start + offsets[child_id]
    return replace(trace, spans=spans)


def slack(trace: Trace) -> dict[str, int | None]:
    """How much longer each span could take without delaying the run.

    ``None`` means nothing waits for the span (background work).
    """
    result: dict[str, int | None] = {trace.root_id: 0}
    for span_id in trace.order:
        parent = trace.spans[span_id]
        kids = trace.children_of(span_id)
        if not kids:
            continue
        outer = result[span_id]
        starts = [k.start_ns for k in kids]
        waited = [k.end_ns for k in kids if trace.waited_on(k, parent)]
        done = max([parent.start_ns, *waited])
        ready = _ready_times(kids, parent.start_ns)

        # limits[i]: latest end allowed by siblings i, i+1, ... that wait for an earlier span.
        limits: list[int | None] = [None] * (len(kids) + 1)
        for index in range(len(kids) - 1, -1, -1):
            child = kids[index]
            first = max(index + 1, bisect_left(starts, child.end_ns - TOLERANCE_NS))
            limit = limits[first]
            if outer is not None and trace.waited_on(child, parent):
                limit = _earliest(limit, done + outer)
            own = None if limit is None else max(0, limit - child.end_ns)
            result[child.span_id] = own
            through = None if own is None else ready[index] + own
            limits[index] = _earliest(limits[index + 1], through)
    return result


def _ready_times(kids: list[Span], start_ns: int) -> list[int]:
    ready = start_ns
    times: list[int] = []
    running: list[int] = []
    for child in kids:
        while running and running[0] <= child.start_ns + TOLERANCE_NS:
            ready = max(ready, heapq.heappop(running))
        times.append(ready)
        heapq.heappush(running, child.end_ns)
    return times


def _earliest(a: int | None, b: int | None) -> int | None:
    if a is None or b is None:
        return b if a is None else a
    return min(a, b)


def _scale(gap_ns: int, factor: float) -> int:
    return gap_ns if factor == 1.0 or gap_ns <= 0 else round(gap_ns * factor)
