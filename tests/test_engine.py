from itertools import pairwise

import pytest
from builders import SECOND, random_trace, root, span, twelve_second_trace

from agentnitro.core import Kind, Trace, analyze, build_trace, critical_path, replay, slack
from agentnitro.core.model import TOLERANCE_NS, VIRTUAL_ROOT_ID

SEEDS = range(300)


def path_of(trace: Trace) -> list[tuple[str, float]]:
    return [(s.span_id, s.duration_ns / SECOND) for s in critical_path(trace)]


def total(trace: Trace) -> float:
    return trace.root.duration_ns / SECOND


def test_twelve_seconds_becomes_eight() -> None:
    trace = twelve_second_trace()

    assert path_of(trace) == [
        ("orchestrator", 1),
        ("agent3", 8),
        ("aggregator", 1),
        ("validation", 2),
    ]
    assert total(replay(trace, {"agent3": 0.5})) == 8


def test_savings_stop_at_the_next_slowest_agent() -> None:
    assert total(replay(twelve_second_trace(), {"agent3": 0.0})) == 8


def test_speeding_up_an_off_path_step_saves_nothing() -> None:
    assert total(replay(twelve_second_trace(), {"agent1": 0.0})) == 12


def test_slack_is_the_gap_to_the_slowest_agent() -> None:
    result = slack(twelve_second_trace())

    assert result["agent3"] == result["orchestrator"] == result["validation"] == 0
    assert result["agent1"] == 4 * SECOND
    assert result["agent5"] == 7 * SECOND


def test_gaps_are_the_parents_own_time() -> None:
    trace = build_trace([root(10), span("a", 1, 4), span("b", 6, 9)])

    assert path_of(trace) == [("root", 1), ("a", 3), ("root", 2), ("b", 3), ("root", 1)]
    assert trace.step(trace.root).kind is Kind.UNTRACED


def test_nested_path_goes_through_the_child() -> None:
    trace = build_trace(
        [root(10), span("agent", 0, 10, kind=Kind.AGENT), span("llm", 2, 10, "agent", Kind.LLM)]
    )

    assert path_of(trace) == [("agent", 2), ("llm", 8)]
    assert trace.step(trace.spans["llm"]).agent == "agent"


def test_background_work_is_not_on_the_path_and_has_no_slack() -> None:
    trace = build_trace([root(5), span("a", 0, 5), span("background", 1, 60)])

    assert path_of(trace) == [("a", 5)]
    assert slack(trace)["background"] is None
    assert any("outlive" in w for w in trace.warnings)


def test_small_clock_jitter_still_counts_as_sequential() -> None:
    trace = build_trace([root(10), span("a", 0, 5.0005), span("b", 5, 10)])

    assert [name for name, _ in path_of(trace)] == ["a", "b"]


def test_several_roots_get_a_covering_root() -> None:
    trace = build_trace([span("a", 0, 2, None), span("b", 3, 5, "not-in-file")])

    assert trace.root_id == VIRTUAL_ROOT_ID
    assert total(trace) == 5
    assert any("not in the file" in w for w in trace.warnings)


@pytest.mark.parametrize("seed", SEEDS)
def test_path_covers_the_run_exactly(seed: int) -> None:
    trace = random_trace(seed)
    path = critical_path(trace)

    assert path[0].start_ns == trace.root.start_ns
    assert path[-1].end_ns == trace.root.end_ns
    assert all(a.end_ns == b.start_ns for a, b in pairwise(path))
    assert all(s.duration_ns > 0 for s in path)


@pytest.mark.parametrize("seed", SEEDS)
def test_replay_without_changes_is_identical(seed: int) -> None:
    trace = random_trace(seed)

    assert replay(trace).spans == trace.spans


@pytest.mark.parametrize("seed", SEEDS)
def test_savings_never_negative_or_above_the_time_removed(seed: int) -> None:
    trace = random_trace(seed)
    path = critical_path(trace)
    for target in {s.span_id for s in path}:
        own = sum(s.duration_ns for s in path if s.span_id == target)
        saved = trace.root.duration_ns - replay(trace, {target: 0.5}).root.duration_ns
        assert 0 <= saved <= own / 2 + len(trace.spans) * TOLERANCE_NS


@pytest.mark.parametrize("seed", SEEDS)
def test_slack_matches_replay(seed: int) -> None:
    """Growing a leaf by its slack costs nothing; growing it further costs the excess."""
    trace = random_trace(seed)
    for span_id, room in slack(trace).items():
        duration = trace.spans[span_id].duration_ns
        if trace.children.get(span_id) or duration < TOLERANCE_NS:
            continue
        growth = duration * 10 if room is None else room
        grown = replay(trace, {span_id: (duration + growth) / duration}).root.duration_ns
        assert abs(grown - trace.root.duration_ns) <= 1
        if room is not None:
            more = replay(trace, {span_id: (duration + room + SECOND) / duration})
            assert abs(more.root.duration_ns - trace.root.duration_ns - SECOND) <= 1


def test_large_flat_and_deep_traces() -> None:
    flat = [root(20_000)] + [span(f"s{i}", i, i + 1) for i in range(20_000)]
    deep = [root(20_000)] + [
        span(f"s{i}", i / 2, 20_000 - i / 2, f"s{i - 1}" if i else "root") for i in range(20_000)
    ]
    for spans in (flat, deep):
        trace = build_trace(spans)
        assert total(replay(trace)) == 20_000
        assert len(slack(trace)) == 20_001
        assert sum(s.duration_ns for s in critical_path(trace)) == 20_000 * SECOND


def test_analysis_of_empty_duration_run() -> None:
    result = analyze([build_trace([root(0)])])

    assert result.p50_ns == 0
    assert result.bottleneck is None
