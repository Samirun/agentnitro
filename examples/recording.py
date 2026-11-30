"""Run a LangGraph app and save its traces as OTLP JSON and as LangSmith runs."""

import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

os.environ["LANGSMITH_TRACING"] = os.environ["LANGCHAIN_TRACING_V2"] = "false"

from google.protobuf.json_format import MessageToDict
from langchain_core.tracers.run_collector import RunCollectorCallbackHandler
from openinference.instrumentation.langchain import LangChainInstrumentor
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter


def record(app: Any, inputs: Iterable[Any], out: Path, name: str) -> list[Any]:
    """Invoke the app once per input, save the traces and return the results."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    LangChainInstrumentor().instrument(tracer_provider=provider)
    collector = RunCollectorCallbackHandler()
    results = [app.invoke(value, {"callbacks": [collector]}) for value in inputs]

    spans = MessageToDict(encode_spans(exporter.get_finished_spans()))
    for resource in spans["resourceSpans"]:
        resource.pop("resource", None)
    runs = [row for run in collector.traced_runs for row in _rows(run)]
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.otlp.json").write_text(json.dumps(spans) + "\n")
    (out / f"{name}.langsmith.json").write_text(json.dumps(runs) + "\n")
    return results


def _rows(run: Any) -> list[dict[str, Any]]:
    """Flatten a run tree into LangSmith export rows, without details of this machine."""
    raw = run.model_dump(exclude={"child_runs"}, warnings=False)
    row = json.loads(json.dumps(raw, default=str))
    row = {k: v for k, v in row.items() if k not in {"serialized", "attachments"}}
    row["extra"] = {"metadata": (row.get("extra") or {}).get("metadata", {})}
    return [row, *(r for child in run.child_runs for r in _rows(child))]
