"""Decide what a span is from the common AI tracing conventions."""

import json
import re
from collections.abc import Mapping
from typing import Any

from agentnitro.core.model import Kind

_KINDS = {
    "llm": Kind.LLM,
    "chat": Kind.LLM,
    "text_completion": Kind.LLM,
    "generate_content": Kind.LLM,
    "prompt": Kind.CHAIN,
    "retriever": Kind.RETRIEVAL,
    "retrieval": Kind.RETRIEVAL,
    "embedding": Kind.EMBEDDING,
    "embeddings": Kind.EMBEDDING,
    "reranker": Kind.RERANK,
    "rerank": Kind.RERANK,
    "tool": Kind.TOOL,
    "execute_tool": Kind.TOOL,
    "queue": Kind.QUEUE,
    "agent": Kind.AGENT,
    "invoke_agent": Kind.AGENT,
    "create_agent": Kind.AGENT,
    "chain": Kind.CHAIN,
    "workflow": Kind.CHAIN,
    "invoke_workflow": Kind.CHAIN,
    "task": Kind.CHAIN,
    "parser": Kind.CHAIN,
}

#: In order: our own override, OpenInference, Traceloop, LangSmith, OpenTelemetry GenAI.
_KIND_KEYS = (
    "agentnitro.span.kind",
    "openinference.span.kind",
    "traceloop.span.kind",
    "langsmith.span.kind",
    "gen_ai.operation.name",
)

#: No convention covers these, so fall back to the name when nothing else is known.
_NAME_HINTS = (
    (re.compile(r"\bre-?rank", re.I), Kind.RERANK),
    (re.compile(r"\b(queue|queued|rate.?limit.?wait)\b", re.I), Kind.QUEUE),
)

_AGENT_KEYS = ("gen_ai.agent.name", "agent.name", "langsmith.metadata.langgraph_node")


def kind_of(value: object) -> Kind | None:
    """Map one convention's kind value to ours."""
    return _KINDS.get(value.lower()) if isinstance(value, str) else None


def classify(name: str, attributes: Mapping[str, Any]) -> Kind:
    """Return the span's kind, or ``OTHER`` when nothing identifies it."""
    for key in _KIND_KEYS:
        kind = kind_of(attributes.get(key))
        if kind is not None:
            return kind
    words = name.replace("_", " ")
    return next((kind for pattern, kind in _NAME_HINTS if pattern.search(words)), Kind.OTHER)


def agent_of(attributes: Mapping[str, Any]) -> str | None:
    """Return the agent named on the span itself."""
    for key in _AGENT_KEYS:
        value = attributes.get(key)
        if isinstance(value, str) and value:
            return value
    return _langgraph_node(attributes.get("metadata"))


def _langgraph_node(metadata: object) -> str | None:
    """OpenInference records LangChain metadata as one JSON string."""
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except (ValueError, RecursionError):
            return None
    node = metadata.get("langgraph_node") if isinstance(metadata, dict) else None
    return node if isinstance(node, str) and node else None
