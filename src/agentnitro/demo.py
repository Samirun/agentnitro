"""A synthetic multi-agent trace for ``agentnitro demo``."""

from typing import Any

from agentnitro.adapters import otlp
from agentnitro.core.model import Trace, build_traces

_SECOND = 1_000_000_000
#: How much longer the analysis agent's LLM call takes in each run, in seconds.
_EXTRA = (0.0, 0.4, -0.3, 0.8, 0.1)


def demo_document() -> dict[str, Any]:
    """Return the demo runs as an OTLP JSON document."""
    spans = [span for run, extra in enumerate(_EXTRA) for span in _run(run, extra)]
    return {"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}


def demo_traces() -> list[Trace]:
    """Return the demo runs."""
    return build_traces(s for s in otlp.parse(demo_document()) if s is not None)


def _run(run: int, extra: float) -> list[dict[str, Any]]:
    trace_id = f"demo-{run + 1}"
    origin = 1_700_000_000 * _SECOND + run * 60 * _SECOND
    spans: list[dict[str, Any]] = []

    def add(name: str, kind: str, start: float, end: float, parent: str = "", **more: Any) -> str:
        span_id = f"{trace_id}-{len(spans)}"
        attributes = {"openinference.span.kind": kind, **more}
        spans.append(
            {
                "traceId": trace_id,
                "spanId": span_id,
                "parentSpanId": parent,
                "name": name,
                "startTimeUnixNano": str(origin + round(start * _SECOND)),
                "endTimeUnixNano": str(origin + round(end * _SECOND)),
                "attributes": [
                    {"key": k, "value": {"intValue" if isinstance(v, int) else "stringValue": v}}
                    for k, v in attributes.items()
                ],
            }
        )
        return span_id

    done = 9 + extra
    tokens = {"llm.token_count.prompt": 3200, "llm.token_count.completion": 400}
    root = add("support_request", "CHAIN", 0, done + 3)
    plan = add("orchestrator", "AGENT", 0, 1, root)
    add("plan", "LLM", 0, 1, plan, **tokens)
    research = add("research_agent", "AGENT", 1, 5, root)
    add("vector_search", "RETRIEVER", 1, 3, research)
    add("rerank", "RERANKER", 3, 5, research)
    tools = add("tool_agent", "AGENT", 1, 4, root)
    for index, name in enumerate(("get_orders", "get_account", "get_tickets")):
        add(name, "TOOL", 1 + index, 2 + index, tools)
    analysis = add("analysis_agent", "AGENT", 1, done, root)
    for index, name in enumerate(("load_history", "load_policy")):
        add(
            name,
            "TOOL",
            1 + index * 1.5,
            2.5 + index * 1.5,
            analysis,
            **{"input.value": f'{{"key": "{name}"}}', "output.value": f'"{name} contents"'},
        )
    add("reason", "LLM", 4, done, analysis, **tokens)
    aggregate = add("aggregator", "AGENT", done, done + 1, root)
    add("merge", "LLM", done, done + 1, aggregate, **tokens)
    check = add("validation", "AGENT", done + 1, done + 3, root)
    add("check_policy", "LLM", done + 1, done + 3, check, **tokens)
    return spans
