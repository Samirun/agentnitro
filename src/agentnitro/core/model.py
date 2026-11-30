"""Span and trace data model."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

#: Clock jitter allowed when deciding whether one span ended before another started.
TOLERANCE_NS = 1_000_000

VIRTUAL_ROOT_ID = "(trace)"


class TraceError(ValueError):
    """The input is not a usable trace."""


class Kind(str, Enum):
    """What a span spends its time on."""

    LLM = "llm"
    RETRIEVAL = "retrieval"
    EMBEDDING = "embedding"
    RERANK = "rerank"
    TOOL = "tool"
    QUEUE = "queue"
    AGENT = "agent"
    CHAIN = "chain"
    OTHER = "other"
    UNTRACED = "untraced"


#: Kinds that only wrap other work, so time not covered by children is unexplained.
CONTAINER_KINDS = frozenset({Kind.AGENT, Kind.CHAIN, Kind.OTHER})


@dataclass(frozen=True)
class Span:
    """One timed operation."""

    span_id: str
    trace_id: str
    parent_id: str | None
    name: str
    start_ns: int
    end_ns: int
    kind: Kind = Kind.OTHER
    agent: str | None = None
    error: bool = False
    links: tuple[str, ...] = ()
    attributes: Mapping[str, Any] = field(default_factory=dict)

    @property
    def duration_ns(self) -> int:
        """Wall-clock duration."""
        return self.end_ns - self.start_ns


@dataclass(frozen=True, order=True)
class Step:
    """Spans that count as the same piece of work across a run and across runs."""

    agent: str
    name: str
    kind: Kind

    @property
    def label(self) -> str:
        """Human-readable name."""
        if not self.agent or self.agent == self.name:
            return self.name
        return f"{self.agent} → {self.name}"


@dataclass(frozen=True)
class Trace:
    """One run, as a tree of spans under a single root."""

    trace_id: str
    root_id: str
    spans: Mapping[str, Span]
    children: Mapping[str, tuple[str, ...]]
    order: tuple[str, ...]
    agents: Mapping[str, str]
    warnings: tuple[str, ...] = ()

    @property
    def root(self) -> Span:
        """The span that covers the whole run."""
        return self.spans[self.root_id]

    def children_of(self, span_id: str) -> list[Span]:
        """Direct children, by start time."""
        kids = [self.spans[child] for child in self.children.get(span_id, ())]
        return sorted(kids, key=lambda s: (s.start_ns, s.end_ns, s.span_id))

    def waited_on(self, child: Span, parent: Span) -> bool:
        """Whether the parent was still open when the child ended."""
        return child.end_ns <= parent.end_ns + TOLERANCE_NS

    def step(self, span: Span) -> Step:
        """The step a span's own time belongs to."""
        kind = span.kind
        if kind in CONTAINER_KINDS and self.children.get(span.span_id):
            kind = Kind.UNTRACED
        return Step(self.agents[span.span_id], span.name, kind)


def build_traces(spans: Iterable[Span]) -> list[Trace]:
    """Group spans by trace ID and build one tree per run, ordered by start time."""
    grouped: dict[str, list[Span]] = {}
    for span in spans:
        grouped.setdefault(span.trace_id, []).append(span)
    traces = [build_trace(group) for group in grouped.values()]
    return sorted(traces, key=lambda t: (t.root.start_ns, t.trace_id))


def build_trace(spans: Iterable[Span]) -> Trace:
    """Build the tree for spans that share a trace ID."""
    warnings: list[str] = []
    by_id: dict[str, Span] = {}
    duplicates = 0
    for span in spans:
        if span.end_ns < span.start_ns:
            warnings.append(f"skipped span {span.name!r}: it ends before it starts")
        elif span.span_id in by_id:
            duplicates += 1
        else:
            by_id[span.span_id] = span
    if not by_id:
        raise TraceError("no usable spans in trace")
    if duplicates:
        warnings.append(f"ignored {duplicates} span(s) with a repeated ID")

    roots: list[str] = []
    children: dict[str, list[str]] = {}
    orphans = 0
    for span in by_id.values():
        if span.parent_id is not None and span.parent_id in by_id:
            children.setdefault(span.parent_id, []).append(span.span_id)
        else:
            roots.append(span.span_id)
            orphans += span.parent_id is not None
    if orphans:
        warnings.append(f"{orphans} span(s) have a parent that is not in the file")

    order = _preorder(roots, children)
    if len(order) < len(by_id):
        reachable = set(order)
        dropped = len(by_id) - len(order)
        warnings.append(f"skipped {dropped} span(s) whose parents form a loop")
        by_id = {key: value for key, value in by_id.items() if key in reachable}
        children = {key: value for key, value in children.items() if key in reachable}
    if not by_id:
        raise TraceError("span parents form a loop, so the trace has no root")

    if len(roots) == 1:
        root_id = roots[0]
    else:
        root_id = VIRTUAL_ROOT_ID
        tops = [by_id[r] for r in roots]
        by_id[root_id] = Span(
            span_id=root_id,
            trace_id=tops[0].trace_id,
            parent_id=None,
            name="(no single root span)",
            start_ns=min(s.start_ns for s in tops),
            end_ns=max(s.end_ns for s in tops),
        )
        children[root_id] = roots
        order = [root_id, *order]

    agents: dict[str, str] = {}
    background = 0
    parent_of = {child: parent for parent, kids in children.items() for child in kids}
    for span_id in order:
        span = by_id[span_id]
        parent_id = parent_of.get(span_id)
        inherited = agents[parent_id] if parent_id is not None else ""
        own = span.agent or (span.name if span.kind is Kind.AGENT else "")
        agents[span_id] = own or inherited
        if parent_id is not None:
            background += span.end_ns > by_id[parent_id].end_ns + TOLERANCE_NS
    if background:
        warnings.append(
            f"{background} span(s) outlive their parent and are treated as background work"
        )

    return Trace(
        trace_id=by_id[root_id].trace_id,
        root_id=root_id,
        spans=by_id,
        children={key: tuple(value) for key, value in children.items()},
        order=tuple(order),
        agents=agents,
        warnings=tuple(warnings),
    )


def _preorder(roots: list[str], children: Mapping[str, list[str]]) -> list[str]:
    order: list[str] = []
    stack = list(reversed(roots))
    while stack:
        span_id = stack.pop()
        order.append(span_id)
        stack.extend(reversed(children.get(span_id, [])))
    return order
