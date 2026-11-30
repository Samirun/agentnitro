"""Traces recorded from examples/langgraph_app.py."""

from pathlib import Path

import pytest

from agentnitro.adapters import load
from agentnitro.core import Analysis, Kind, analyze

FIXTURES = Path(__file__).parent / "fixtures"
FORMATS = ("otlp", "langsmith")


def analysis(name: str) -> Analysis:
    traces, warnings = load([FIXTURES / f"langgraph.{name}.json"])
    assert warnings == []
    return analyze(traces)


@pytest.mark.parametrize("name", FORMATS)
def test_path_goes_through_the_slow_parallel_branch(name: str) -> None:
    result = analysis(name)
    major = [p.step.label for p in result.path if p.duration_ns > 50_000_000]

    assert major == [
        "plan → make_plan",
        "research → Search",
        "research → summarize",
        "answer → write_answer",
    ]
    assert result.runs == 3
    assert result.bottleneck is not None
    assert result.bottleneck.step.kind is Kind.RETRIEVAL
    assert {o.step.label for o in result.off_path} == {"tools → get_account", "tools → get_orders"}
    assert result.warnings == ()


@pytest.mark.parametrize("name", FORMATS)
def test_token_counts(name: str) -> None:
    llm = analysis(name).llm

    assert llm is not None
    assert (llm.calls, llm.input_tokens, llm.output_tokens) == (9, 1080, 360)


def test_langsmith_first_token_time() -> None:
    llm = analysis("langsmith").llm

    assert llm is not None
    assert llm.median_time_to_first_token_s == pytest.approx(0.1, abs=0.05)
