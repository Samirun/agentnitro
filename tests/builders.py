"""Build small traces for tests."""

import random
from typing import Any

from agentnitro.core import Kind, Span, Trace, build_trace

SECOND = 1_000_000_000


def span(
    span_id: str,
    start: float,
    end: float,
    parent: str | None = "root",
    kind: Kind = Kind.TOOL,
    **more: Any,
) -> Span:
    """A span with times in seconds, named after its ID unless told otherwise."""
    more.setdefault("name", span_id)
    return Span(
        span_id=span_id,
        trace_id=more.pop("trace_id", "t"),
        parent_id=parent,
        start_ns=round(start * SECOND),
        end_ns=round(end * SECOND),
        kind=kind,
        **more,
    )


def root(end: float, start: float = 0) -> Span:
    """The root span."""
    return span("root", start, end, parent=None, kind=Kind.CHAIN)


def twelve_second_trace() -> Trace:
    """Orchestrator 1s, six parallel agents, aggregator 1s, validation 2s."""
    workers = [span(f"agent{i}", 1, 1 + d) for i, d in enumerate((2, 4, 3, 8, 2, 1))]
    return build_trace(
        [
            root(12),
            span("orchestrator", 0, 1),
            *workers,
            span("aggregator", 9, 10),
            span("validation", 10, 12),
        ]
    )


def random_trace(seed: int) -> Trace:
    """A random tree, including overlaps, background spans and clock jitter."""
    rng = random.Random(seed)
    spans = [root(100)]
    for index in range(rng.randint(1, 40)):
        parent = rng.choice(spans)
        low, high = parent.start_ns / SECOND, parent.end_ns / SECOND
        start, end = sorted(rng.uniform(low, high) for _ in range(2))
        siblings = [s for s in spans if s.parent_id == parent.span_id]
        if siblings and rng.random() < 0.5:
            start = rng.choice(siblings).end_ns / SECOND + rng.choice([0, 0.0005, -0.0005])
            end = max(end, start)
        if rng.random() < 0.1:
            end += rng.uniform(0, 20)
        spans.append(span(f"s{index}", start, end, parent.span_id))
    return build_trace(spans)
