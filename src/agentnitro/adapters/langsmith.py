"""LangSmith run export: a JSON list of runs, or one run per line."""

from collections.abc import Iterator, Mapping
from datetime import datetime, timedelta, timezone
from typing import Any

from agentnitro.adapters.classify import kind_of
from agentnitro.core.model import Kind, Span, TraceError

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def matches(document: Any) -> bool:
    """Whether the document is a LangSmith run or a list of them."""
    runs = _runs(document)
    return bool(runs) and all(isinstance(r, dict) and "run_type" in r for r in runs)


def parse(document: Any) -> Iterator[Span | None]:
    """Yield spans, with ``None`` for each run that never finished."""
    for run in _runs(document):
        yield _span(run)


def _runs(document: Any) -> list[Any]:
    if isinstance(document, dict):
        document = document.get("runs", [document])
    return document if isinstance(document, list) else []


def _span(run: Mapping[str, Any]) -> Span | None:
    if not run.get("end_time"):
        return None
    try:
        metadata = (run.get("extra") or {}).get("metadata") or {}
        start_ns = _nanoseconds(run["start_time"])
        usage = _usage(run.get("outputs"))
        first_ns = _first_token_ns(run)
        attributes = {
            "input.value": run.get("inputs"),
            "output.value": run.get("outputs"),
            "gen_ai.usage.input_tokens": run.get("prompt_tokens") or usage.get("input_tokens"),
            "gen_ai.usage.output_tokens": run.get("completion_tokens")
            or usage.get("output_tokens"),
            "gen_ai.response.time_to_first_chunk": None
            if first_ns is None
            else (first_ns - start_ns) / 1e9,
        }
        return Span(
            span_id=str(run["id"]),
            trace_id=str(run.get("trace_id") or run["id"]),
            parent_id=run.get("parent_run_id") or None,
            name=str(run.get("name", "(unnamed)")),
            start_ns=start_ns,
            end_ns=_nanoseconds(run["end_time"]),
            kind=kind_of(run["run_type"]) or Kind.OTHER,
            agent=metadata.get("langgraph_node"),
            error=bool(run.get("error")),
            attributes={k: v for k, v in attributes.items() if v is not None},
        )
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise TraceError(f"malformed LangSmith run: {error!r}") from error


def _usage(outputs: Any) -> Mapping[str, Any]:
    """Token counts as LangChain nests them in a model run's outputs."""
    if not isinstance(outputs, dict):
        return {}
    item = outputs.get("generations")
    while isinstance(item, list) and item:
        item = item[0]
    message = item.get("message") if isinstance(item, dict) else None
    fields = message.get("kwargs", message) if isinstance(message, dict) else None
    for holder in (outputs, fields):
        usage = holder.get("usage_metadata") if isinstance(holder, dict) else None
        if isinstance(usage, dict):
            return usage
    return {}


def _first_token_ns(run: Mapping[str, Any]) -> int | None:
    if run.get("first_token_time"):
        return _nanoseconds(run["first_token_time"])
    for event in run.get("events") or []:
        if event.get("name") == "new_token":
            return _nanoseconds(event["time"])
    return None


def _nanoseconds(text: str) -> int:
    # Python 3.10 only accepts 3 or 6 fractional digits and no "Z".
    text = text.replace("Z", "+00:00")
    head, dot, rest = text.partition(".")
    if dot:
        digits = len(rest) - len(rest.lstrip("0123456789"))
        text = f"{head}.{rest[:digits][:6].ljust(6, '0')}{rest[digits:]}"
    moment = datetime.fromisoformat(text)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return (moment - _EPOCH) // timedelta(microseconds=1) * 1000
