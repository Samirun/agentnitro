"""Critical path: the chain of work that sets the end-to-end time."""

from dataclasses import dataclass

from agentnitro.core.model import TOLERANCE_NS, Span, Trace


@dataclass(frozen=True)
class Segment:
    """A stretch of the critical path spent in one span's own work."""

    span_id: str
    start_ns: int
    end_ns: int

    @property
    def duration_ns(self) -> int:
        """Length of the stretch."""
        return self.end_ns - self.start_ns


def critical_path(trace: Trace) -> list[Segment]:
    """Return the critical path in time order.

    Walks back from the end of each span to the child that finished last, then to
    the child that finished last before that one started. Segments never overlap
    and add up exactly to the root span's duration.
    """
    root = trace.root
    segments: list[Segment] = []
    windows: list[tuple[Span, int, int]] = [(root, root.start_ns, root.end_ns)]
    while windows:
        span, low, high = windows.pop()
        cursor = high
        kids = trace.children_of(span.span_id)
        for child in sorted(kids, key=lambda s: (s.end_ns, s.start_ns, s.span_id), reverse=True):
            if child.end_ns > cursor + TOLERANCE_NS or child.start_ns >= cursor:
                continue
            child_low, child_high = max(child.start_ns, low), min(child.end_ns, cursor)
            if child_high <= child_low:
                continue
            if cursor > child_high:
                segments.append(Segment(span.span_id, child_high, cursor))
            windows.append((child, child_low, child_high))
            cursor = child_low
        if cursor > low:
            segments.append(Segment(span.span_id, low, cursor))
    return sorted(segments, key=lambda s: s.start_ns)
