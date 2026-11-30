"""OpenTelemetry OTLP JSON."""

from collections.abc import Iterator, Mapping
from typing import Any

from agentnitro.adapters.classify import agent_of, classify
from agentnitro.core.model import Span, TraceError

_ERROR_CODES = frozenset({2, "2", "STATUS_CODE_ERROR"})


def matches(document: Any) -> bool:
    """Whether the document is OTLP JSON."""
    return isinstance(document, dict) and (
        "resourceSpans" in document or "resource_spans" in document
    )


def parse(document: Any) -> Iterator[Span | None]:
    """Yield spans, with ``None`` for each one that never finished."""
    for resource in _list(document, "resourceSpans", "resource_spans"):
        for scope in _list(resource, "scopeSpans", "scope_spans", "instrumentationLibrarySpans"):
            for raw in _list(scope, "spans"):
                yield _span(raw)


def _span(raw: Mapping[str, Any]) -> Span | None:
    try:
        end_ns = int(_get(raw, "endTimeUnixNano", "end_time_unix_nano") or 0)
        if end_ns == 0:
            return None
        attributes = _attributes(raw.get("attributes"))
        name = str(raw.get("name", "(unnamed)"))
        status = raw.get("status") or {}
        return Span(
            span_id=str(_required(raw, "spanId", "span_id")),
            trace_id=str(_required(raw, "traceId", "trace_id")),
            parent_id=_get(raw, "parentSpanId", "parent_span_id") or None,
            name=name,
            start_ns=int(_required(raw, "startTimeUnixNano", "start_time_unix_nano")),
            end_ns=end_ns,
            kind=classify(name, attributes),
            agent=agent_of(attributes),
            error=status.get("code") in _ERROR_CODES,
            links=tuple(
                str(link_id)
                for link in raw.get("links") or []
                if (link_id := _get(link, "spanId", "span_id"))
            ),
            attributes=attributes,
        )
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise TraceError(f"malformed OTLP span: {error!r}") from error


def _attributes(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    return {item["key"]: _any_value(item.get("value")) for item in raw or []}


def _any_value(value: Any) -> Any:
    if not isinstance(value, dict) or not value:
        return None
    kind, inner = next(iter(value.items()))
    kind = kind.replace("_", "").lower()
    if kind == "intvalue":
        return int(inner)
    if kind == "arrayvalue":
        return [_any_value(v) for v in inner.get("values") or []]
    if kind == "kvlistvalue":
        return {v["key"]: _any_value(v.get("value")) for v in inner.get("values") or []}
    return inner


def _get(raw: Mapping[str, Any], *keys: str) -> Any:
    return next((raw[k] for k in keys if k in raw), None)


def _required(raw: Mapping[str, Any], *keys: str) -> Any:
    value = _get(raw, *keys)
    if value in (None, ""):
        raise ValueError(f"missing {keys[0]}")
    return value


def _list(raw: Any, *keys: str) -> list[Any]:
    value = _get(raw, *keys) if isinstance(raw, dict) else None
    if value is None:
        return []
    if not isinstance(value, list):
        raise TraceError(f"malformed OTLP: {keys[0]} is not a list")
    return value
