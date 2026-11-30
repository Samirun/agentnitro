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

import operator
import sys
import time
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from recording import record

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


def main() -> None:
    graph = StateGraph(State)
    for node in (plan, research, tools, answer):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "research")
    graph.add_edge("plan", "tools")
    graph.add_edge(["research", "tools"], "answer")
    graph.add_edge("answer", END)
    app = graph.compile()

    record(app, [{"log": []}] * RUNS, Path(sys.argv[1]), "langgraph")


if __name__ == "__main__":
    main()
