# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "langgraph",
#   "openinference-instrumentation-langchain",
#   "opentelemetry-exporter-otlp-proto-common",
#   "opentelemetry-sdk",
# ]
# ///
"""Run a small LangGraph app with a fake model and save its traces in two formats.

    uv run examples/langgraph_app.py OUT_DIR [STEP_TO_SPEED_UP]

plan -> (research and tools in parallel) -> answer. No API keys and no network.
Rerun with a step name to make it twice as fast, then compare with the what-if.
"""

import json
import operator
import os
import sys
import time
from pathlib import Path
from typing import Annotated, Any, TypedDict

os.environ["LANGSMITH_TRACING"] = os.environ["LANGCHAIN_TRACING_V2"] = "false"

from google.protobuf.json_format import MessageToDict
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import tool
from langchain_core.tracers.run_collector import RunCollectorCallbackHandler
from langgraph.graph import END, START, StateGraph
from openinference.instrumentation.langchain import LangChainInstrumentor
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

RUNS = 3
FAST = sys.argv[2] if len(sys.argv) > 2 else ""
USAGE = {"input_tokens": 120, "output_tokens": 40, "total_tokens": 160}


def work(step: str, seconds: float) -> None:
    time.sleep(seconds / 2 if step == FAST else seconds)


class FakeLLM(GenericFakeChatModel):
    seconds: float = 0

    def _stream(self, *args: Any, run_manager: Any = None, **kwargs: Any) -> Any:
        for usage in (None, USAGE):
            work(self.name or "", self.seconds / 2)
            message = AIMessageChunk("word ", usage_metadata=usage)
            chunk = ChatGenerationChunk(message=message)
            if run_manager:
                run_manager.on_llm_new_token("word ", chunk=chunk)
            yield chunk


def ask(name: str, seconds: float) -> None:
    model = FakeLLM(messages=iter([AIMessage("unused")]), name=name, seconds=seconds)
    list(model.stream("question"))


class Search(BaseRetriever):
    def _get_relevant_documents(self, query: str, *, run_manager: Any) -> list[Document]:
        work("Search", 0.4)
        return [Document("text")]


@tool
def get_orders(customer: str) -> str:
    """Look up orders."""
    work("get_orders", 0.15)
    return "two orders"


@tool
def get_account(customer: str) -> str:
    """Look up the account."""
    work("get_account", 0.15)
    return "active account"


class State(TypedDict):
    log: Annotated[list[str], operator.add]


def plan(state: State) -> State:
    ask("make_plan", 0.1)
    return {"log": ["plan"]}


def research(state: State) -> State:
    Search().invoke("query")
    ask("summarize", 0.2)
    return {"log": ["research"]}


def tools(state: State) -> State:
    get_orders.invoke({"customer": "C-1001"})
    get_account.invoke({"customer": "C-1001"})
    return {"log": ["tools"]}


def answer(state: State) -> State:
    ask("write_answer", 0.2)
    return {"log": ["answer"]}


def collect(run: Any) -> list[dict[str, Any]]:
    """Flatten a run tree into LangSmith export rows, without details of this machine."""
    row = json.loads(json.dumps(run.model_dump(mode="json", exclude={"child_runs"}), default=str))
    row = {k: v for k, v in row.items() if k not in {"serialized", "attachments"}}
    row["extra"] = {"metadata": (row.get("extra") or {}).get("metadata", {})}
    return [row, *(r for child in run.child_runs for r in collect(child))]


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    graph = StateGraph(State)
    for node in (plan, research, tools, answer):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "research")
    graph.add_edge("plan", "tools")
    graph.add_edge(["research", "tools"], "answer")
    graph.add_edge("answer", END)
    app = graph.compile()

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    LangChainInstrumentor().instrument(tracer_provider=provider)
    collector = RunCollectorCallbackHandler()
    for _ in range(RUNS):
        app.invoke({"log": []}, {"callbacks": [collector]})

    spans = MessageToDict(encode_spans(exporter.get_finished_spans()))
    for resource in spans["resourceSpans"]:
        resource.pop("resource", None)
    runs = [row for run in collector.traced_runs for row in collect(run)]
    (out / "langgraph.otlp.json").write_text(json.dumps(spans) + "\n")
    (out / "langgraph.langsmith.json").write_text(json.dumps(runs) + "\n")


if __name__ == "__main__":
    main()
