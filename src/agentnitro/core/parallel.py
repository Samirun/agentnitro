"""Find steps that ran one after another but may be independent."""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from agentnitro.core.model import Kind, Span, Trace
from agentnitro.core.replay import replay

CANDIDATE_KINDS = frozenset({Kind.TOOL, Kind.RETRIEVAL, Kind.EMBEDDING})
INPUT_KEYS = ("input.value", "gen_ai.tool.call.arguments", "traceloop.entity.input")
OUTPUT_KEYS = ("output.value", "gen_ai.tool.call.result", "traceloop.entity.output")
_MIN_VALUE_LENGTH = 4


@dataclass(frozen=True)
class ParallelCandidate:
    """Sibling calls that ran back to back with no dependency seen between them."""

    names: tuple[str, ...]
    saving_ns: int
    #: True when inputs and outputs were recorded and share no values.
    data_checked: bool


def parallel_candidates(trace: Trace) -> list[ParallelCandidate]:
    """Return candidates that would shorten this run, biggest saving first."""
    found: list[ParallelCandidate] = []
    for span_id in trace.order:
        for group in _groups(trace.children_of(span_id)):
            leader = group[0].span_id
            faster = replay(trace, start_with={s.span_id: leader for s in group[1:]})
            saving = trace.root.duration_ns - faster.root.duration_ns
            if saving > 0:
                checked = all(
                    _value(s, INPUT_KEYS) is not None and _value(s, OUTPUT_KEYS) is not None
                    for s in group
                )
                found.append(ParallelCandidate(tuple(s.name for s in group), saving, checked))
    return sorted(found, key=lambda c: (-c.saving_ns, c.names))


def _groups(kids: list[Span]) -> Iterator[list[Span]]:
    group: list[Span] = []
    for child in kids:
        if child.kind in CANDIDATE_KINDS and all(_independent(s, child) for s in group):
            group.append(child)
            continue
        if len(group) > 1:
            yield group
        group = [child] if child.kind in CANDIDATE_KINDS else []
    if len(group) > 1:
        yield group


def _independent(earlier: Span, later: Span) -> bool:
    if later.start_ns < earlier.end_ns or earlier.span_id in later.links:
        return False
    if earlier.error and earlier.name == later.name:
        return False  # a retry
    output, given = _value(earlier, OUTPUT_KEYS), _value(later, INPUT_KEYS)
    if output is None or given is None:
        return True
    text = given if isinstance(given, str) else json.dumps(given, ensure_ascii=False)
    return not any(value in text for value in _leaves(output))


def _value(span: Span, keys: tuple[str, ...]) -> Any:
    return next((span.attributes[k] for k in keys if k in span.attributes), None)


def _leaves(value: Any) -> Iterator[str]:
    """Scalar values in an output, including JSON held in a string."""
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, list | tuple):
            stack.extend(item)
        elif isinstance(item, str):
            try:
                parsed = json.loads(item)
            except (ValueError, RecursionError):
                parsed = item
            if isinstance(parsed, dict | list):
                stack.append(parsed)
            elif len(item) >= _MIN_VALUE_LENGTH:
                yield item
        elif isinstance(item, int | float) and len(str(item)) >= _MIN_VALUE_LENGTH:
            yield str(item)
