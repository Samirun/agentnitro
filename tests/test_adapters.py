import json
from pathlib import Path
from typing import Any

import pytest

from agentnitro.adapters import load, parse
from agentnitro.adapters.classify import agent_of, classify
from agentnitro.core import Kind, TraceError


def otlp(**changes: Any) -> dict[str, Any]:
    raw = {
        "traceId": "t",
        "spanId": "s",
        "name": "chat",
        "startTimeUnixNano": "1000",
        "endTimeUnixNano": "2000",
        **changes,
    }
    return {"resourceSpans": [{"scopeSpans": [{"spans": [raw]}]}]}


def langsmith(**changes: Any) -> dict[str, Any]:
    return {
        "id": "r",
        "trace_id": "t",
        "name": "ChatModel",
        "run_type": "llm",
        "start_time": "2026-01-01T00:00:00.5Z",
        "end_time": "2026-01-01T00:00:02.123456+00:00",
        **changes,
    }


def test_otlp_span() -> None:
    attributes = [
        {"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}},
        {"key": "gen_ai.agent.name", "value": {"stringValue": "researcher"}},
        {"key": "gen_ai.usage.input_tokens", "value": {"intValue": "12"}},
        {"key": "tags", "value": {"arrayValue": {"values": [{"boolValue": True}]}}},
        {
            "key": "map",
            "value": {"kvlistValue": {"values": [{"key": "k", "value": {"doubleValue": 1.5}}]}},
        },
        {"key": "empty", "value": {}},
    ]
    document = otlp(
        attributes=attributes, parentSpanId="", status={"code": 2}, links=[{"spanId": "z"}]
    )
    ((span,), unfinished) = parse(json.dumps(document))

    assert unfinished == 0
    assert (span.kind, span.agent, span.parent_id) == (Kind.LLM, "researcher", None)
    assert (span.duration_ns, span.error, span.links) == (1000, True, ("z",))
    assert span.attributes["gen_ai.usage.input_tokens"] == 12
    assert span.attributes["tags"] == [True]
    assert span.attributes["map"] == {"k": 1.5}
    assert span.attributes["empty"] is None


def test_langsmith_run() -> None:
    run = langsmith(extra={"metadata": {"langgraph_node": "writer"}}, prompt_tokens=7, error="boom")
    ((span,), _) = parse(json.dumps([run]))

    assert (span.kind, span.agent, span.error) == (Kind.LLM, "writer", True)
    assert span.duration_ns == 1_623_456_000
    assert span.attributes["gen_ai.usage.input_tokens"] == 7


def test_langsmith_times_without_zone_are_utc() -> None:
    ((span,), _) = parse(json.dumps({"runs": [langsmith(end_time="2026-01-01T00:00:01")]}))

    assert span.duration_ns == 500_000_000


def test_json_lines_and_unfinished_spans() -> None:
    text = "\n".join(json.dumps(d) for d in (otlp(), otlp(endTimeUnixNano="0")))
    spans, unfinished = parse(text)

    assert (len(spans), unfinished) == (1, 1)
    assert parse(json.dumps([langsmith(end_time=None)])) == ([], 1)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "{",
        "{\n}\n}",
        "[]",
        "3",
        "{}",
        '[{"a": 1}]',
        json.dumps({"resourceSpans": {}}),
        json.dumps(otlp(spanId="")),
        json.dumps(otlp(startTimeUnixNano="soon")),
        json.dumps(otlp(attributes=[1])),
        json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": [1]}]}]}),
        json.dumps([langsmith(start_time="soon")]),
        json.dumps([langsmith(start_time=5)]),
    ],
)
def test_bad_input_is_a_trace_error(text: str) -> None:
    with pytest.raises(TraceError):
        parse(text)


def test_load_folder_merges_files_of_one_trace(tmp_path: Path) -> None:
    (tmp_path / "a.json").write_text(json.dumps(otlp()))
    (tmp_path / "b.jsonl").write_text(json.dumps(otlp(spanId="c", parentSpanId="s")))
    (tmp_path / "notes.txt").write_text("ignored")
    traces, warnings = load([tmp_path])

    assert len(traces) == 1
    assert len(traces[0].spans) == 2
    assert warnings == []


def test_load_errors_name_the_file(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(TraceError, match=r"bad\.json"):
        load([bad])
    bad.write_text(json.dumps(otlp(endTimeUnixNano=0)))
    with pytest.raises(TraceError, match="no finished spans"):
        load([bad])
    with pytest.raises(TraceError, match="no such file"):
        load([tmp_path / "missing.json"])
    bad.unlink()
    with pytest.raises(TraceError, match=r"no \.json"):
        load([tmp_path])


@pytest.mark.parametrize(
    ("name", "attributes", "kind"),
    [
        ("x", {"openinference.span.kind": "RETRIEVER"}, Kind.RETRIEVAL),
        ("x", {"traceloop.span.kind": "workflow"}, Kind.CHAIN),
        ("x", {"langsmith.span.kind": "tool"}, Kind.TOOL),
        ("x", {"gen_ai.operation.name": "embeddings"}, Kind.EMBEDDING),
        ("x", {"agentnitro.span.kind": "queue", "gen_ai.operation.name": "chat"}, Kind.QUEUE),
        ("cohere_rerank", {}, Kind.RERANK),
        ("rate_limit_wait", {}, Kind.QUEUE),
        ("GET /users", {"gen_ai.operation.name": 3}, Kind.OTHER),
    ],
)
def test_classify(name: str, attributes: dict[str, Any], kind: Kind) -> None:
    assert classify(name, attributes) is kind


def test_agent_name() -> None:
    assert agent_of({"langsmith.metadata.langgraph_node": "plan"}) == "plan"
    assert agent_of({"agent.name": ""}) is None
    assert agent_of({"metadata": '{"langgraph_node": "plan"}'}) == "plan"
    for metadata in ("{", "[]", '{"langgraph_node": 3}', None):
        assert agent_of({"metadata": metadata}) is None


@pytest.mark.parametrize(
    "outputs",
    [
        {"usage_metadata": {"input_tokens": 7, "output_tokens": 3}},
        {"generations": [{"message": {"usage_metadata": {"input_tokens": 7}}}]},
        {"generations": [[{"message": {"kwargs": {"usage_metadata": {"input_tokens": 7}}}}]]},
    ],
)
def test_langsmith_token_locations(outputs: dict[str, Any]) -> None:
    ((span,), _) = parse(json.dumps([langsmith(outputs=outputs, prompt_tokens=0)]))

    assert span.attributes["gen_ai.usage.input_tokens"] == 7


@pytest.mark.parametrize("outputs", [None, [], {"generations": [[]]}, {"generations": [{}]}])
def test_langsmith_without_tokens(outputs: Any) -> None:
    run = langsmith(outputs=outputs, first_token_time="2026-01-01T00:00:01Z")
    ((span,), _) = parse(json.dumps([run]))

    assert "gen_ai.usage.input_tokens" not in span.attributes
    assert span.attributes["gen_ai.response.time_to_first_chunk"] == 0.5
