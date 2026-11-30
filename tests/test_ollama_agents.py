"""Traces recorded from examples/ollama_agents.py, with a real local model."""

from pathlib import Path

import pytest

from agentnitro.adapters import load
from agentnitro.core import Analysis, analyze

FIXTURES = Path(__file__).parent / "fixtures"


def analysis(agent: str) -> Analysis:
    traces, warnings = load([FIXTURES / f"{agent}.langsmith.json"])
    result = analyze(traces)
    assert (result.runs, warnings, result.warnings) == (2, [], ())
    return result


@pytest.mark.parametrize(
    ("agent", "on_path", "off_path"),
    [
        ("react", {"think", "get_shipping"}, {"get_orders"}),
        (
            "supervisor",
            {"choose", "get_shipping", "reply"},
            {"get_invoices", "write_ask_billing"},
        ),
        ("rag", {"VectorSearch", "rerank", "generate"}, set()),
    ],
)
def test_path(agent: str, on_path: set[str], off_path: set[str]) -> None:
    result = analysis(agent)

    assert {p.step.name for p in result.path if p.duration_ns > 100_000_000} >= on_path
    assert {o.step.name for o in result.off_path} >= off_path


def test_react_loop_and_tokens() -> None:
    llm = analysis("react").llm

    assert llm is not None
    assert llm.calls_per_run == 2
    assert llm.input_tokens
    assert llm.output_tokens
    assert llm.median_time_to_first_token_s is not None


def test_supervisor_workers_are_separate_agents() -> None:
    assert {"supervisor", "ask_shipping", "finish"} <= dict(analysis("supervisor").agents).keys()
