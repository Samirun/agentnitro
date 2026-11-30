# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "langchain",
#   "langchain-ollama",
#   "langgraph",
#   "openinference-instrumentation-langchain",
#   "opentelemetry-exporter-otlp-proto-common",
#   "opentelemetry-sdk",
# ]
# ///
"""Three agents on a free local model. Needs Ollama with qwen2.5:1.5b and all-minilm.

    uv run examples/ollama_agents.py react|supervisor|rag OUT_DIR [--fast STEP] [--runs N]

Tool times vary between runs, but a rerun draws the same ones. ``--fast`` halves the
time of one tool, or the length limit of the RAG answer (``--fast generate``).
"""

import argparse
import math
import operator
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langchain.agents import create_agent
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import tool
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from recording import record

URL = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
URL = URL if URL.startswith("http") else f"http://{URL}"
CUSTOMERS = ("C-1001", "C-2002", "C-3003", "C-4004")
FAST = ""
CALLS: Counter[tuple[str, str]] = Counter()


def work(step: str, key: str, low: float, high: float) -> None:
    """Wait for a time that depends only on the step, its input and the call count."""
    CALLS[step, key] += 1
    seconds = random.Random(f"{step}{key}{CALLS[step, key]}").uniform(low, high)
    time.sleep(seconds / 2 if step == FAST else seconds)


def model(name: str, tokens: int = 80) -> Any:
    return ChatOllama(
        model="qwen2.5:1.5b", base_url=URL, temperature=0, seed=7, num_predict=tokens, name=name
    )


@tool
def get_orders(customer: str) -> str:
    """Get the open orders of a customer ID."""
    work("get_orders", customer, 0.8, 2.0)
    return "Order 77 for running shoes, not yet delivered."


@tool
def get_shipping(customer: str) -> str:
    """Get the shipping status for a customer ID."""
    work("get_shipping", customer, 1.0, 3.0)
    return "The parcel left the warehouse and arrives on Friday."


@tool
def get_invoices(customer: str) -> str:
    """Get the unpaid invoices of a customer ID."""
    work("get_invoices", customer, 0.3, 0.9)
    return "Invoice 12 is unpaid, 40 euros."


def react() -> tuple[Any, list[Any]]:
    """One agent in a loop, choosing its own tools."""
    agent = create_agent(
        model("think"),
        [get_orders, get_shipping],
        system_prompt="Use the tools to look up facts. Never guess. Answer in one sentence.",
    )
    ask = "For customer {}: call get_orders and get_shipping, then tell me what is arriving when."
    return agent, [{"messages": [("user", ask.format(c))]} for c in CUSTOMERS]


class Desk(TypedDict):
    customer: str
    notes: Annotated[list[str], operator.add]
    answer: str


def supervisor() -> tuple[Any, list[Any]]:
    """A supervisor that chooses workers, which run in parallel."""

    @tool
    def ask_shipping() -> str:
        """Hand over to the shipping worker, for questions about parcels."""
        return ""

    @tool
    def ask_billing() -> str:
        """Hand over to the billing worker, for questions about invoices."""
        return ""

    workers = {"ask_shipping": get_shipping, "ask_billing": get_invoices}

    def route(state: Desk) -> list[Send] | str:
        chooser = model("choose").bind_tools([ask_shipping, ask_billing])
        question = (
            f"Customer {state['customer']} asks where the parcel is and which invoice is "
            "unpaid. Call both ask_shipping and ask_billing."
        )
        chosen = {c["name"] for c in chooser.invoke(question).tool_calls} & set(workers)
        return [Send(name, state) for name in sorted(chosen)] or "finish"

    def worker(name: str) -> Any:
        def run(state: Desk) -> dict[str, Any]:
            fact = workers[name].invoke({"customer": state["customer"]})
            text = model(f"write_{name}", 40).invoke(f"Rewrite politely in one sentence: {fact}")
            return {"notes": [str(text.content)]}

        return run

    def finish(state: Desk) -> dict[str, Any]:
        notes = " ".join(state["notes"])
        reply = model("reply", 60).invoke(f"Combine into one short reply: {notes}")
        return {"answer": reply.content}

    graph = StateGraph(Desk)
    graph.add_node("supervisor", lambda state: {"notes": []})
    graph.add_node("finish", finish)
    for name in workers:
        graph.add_node(name, worker(name))
        graph.add_edge(name, "finish")
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor", route, [*workers, "finish"])
    graph.add_edge("finish", END)
    return graph.compile(), [{"customer": c, "notes": [], "answer": ""} for c in CUSTOMERS]


class Question(TypedDict):
    question: str
    docs: list[str]
    answer: str


TEXTS = (
    "Returns are accepted within 30 days of delivery.",
    "Standard shipping takes three to five working days.",
    "Refunds are paid to the original card within a week.",
    "Gift cards never expire and cannot be refunded.",
)


class VectorSearch(BaseRetriever):
    """Embed the query with a local model and compare it with the stored texts."""

    vectors: list[list[float]]
    embed: Any

    def _get_relevant_documents(self, query: str, *, run_manager: Any) -> list[Document]:
        wanted = self.embed.embed_query(query)
        work("VectorSearch", query, 0.2, 0.6)
        scores = [math.sumprod(wanted, v) for v in self.vectors]
        ranked = sorted(zip(scores, TEXTS, strict=True), reverse=True)
        return [Document(text) for _, text in ranked[:3]]


@tool
def rerank(query: str, texts: list[str]) -> list[str]:
    """Reorder texts by relevance."""
    work("rerank", query, 1.0, 2.5)
    return texts[:2]


def rag() -> tuple[Any, list[Any]]:
    """Retrieve, rerank, generate."""
    embed = OllamaEmbeddings(model="all-minilm", base_url=URL)
    search = VectorSearch(vectors=embed.embed_documents(list(TEXTS)), embed=embed)

    def retrieve(state: Question) -> dict[str, Any]:
        found = [d.page_content for d in search.invoke(state["question"])]
        return {"docs": rerank.invoke({"query": state["question"], "texts": found})}

    def generate(state: Question) -> dict[str, Any]:
        llm = model("generate", 60 if FAST == "generate" else 120)
        prompt = f"Explain in detail, using {state['docs']}: {state['question']}"
        return {"answer": llm.invoke(prompt).content}

    graph = StateGraph(Question)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    asks = ("How long do returns take?", "When is a refund paid?", "How fast is shipping?",
            "Can I refund a gift card?")  # fmt: skip
    return graph.compile(), [{"question": q, "docs": [], "answer": ""} for q in asks]


def main() -> None:
    global FAST
    parser = argparse.ArgumentParser()
    parser.add_argument("agent", choices=("react", "supervisor", "rag"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--fast", default="")
    parser.add_argument("--runs", type=int, default=8)
    args = parser.parse_args()
    FAST = args.fast
    app, inputs = {"react": react, "supervisor": supervisor, "rag": rag}[args.agent]()
    model("warm_up", 1).invoke("hi")
    chosen = [inputs[i % len(inputs)] for i in range(args.runs)]
    results = record(app, chosen, args.out, args.agent)
    last = results[-1]
    print(last.get("answer") or last["messages"][-1].content)


if __name__ == "__main__":
    main()
