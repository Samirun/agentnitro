import pytest
from builders import SECOND, root, span, twelve_second_trace

from agentnitro.core import Kind, TraceError, analyze, build_trace, build_traces
from agentnitro.core.analysis import percentile


def test_bottleneck_what_if_and_next_bottleneck() -> None:
    result = analyze([twelve_second_trace()])

    assert result.bottleneck is not None
    assert result.bottleneck.step.name == "agent3"
    first = result.what_ifs[0]
    assert first.saving_p50_ns == 4 * SECOND
    assert first.next_bottleneck is not None
    assert first.next_bottleneck.name in {"agent1", "agent3"}


def test_bottleneck_shifts_after_a_full_fix() -> None:
    following = analyze([twelve_second_trace()], speedup=1).what_ifs[0].next_bottleneck

    assert following is not None
    assert following.name == "agent1"


def test_shares_add_up_to_one() -> None:
    result = analyze([twelve_second_trace()])

    for shares in (result.kinds, result.agents):
        assert sum(value for _, value in shares) == pytest.approx(1)
    assert sum(p.duration_ns for p in result.path) == result.path_run_ns


def test_percentiles_are_observed_values() -> None:
    assert [percentile([30, 10, 20], p) for p in (0, 50, 95, 100)] == [10, 20, 30, 30]
    with pytest.raises(ValueError, match="no values"):
        percentile([], 50)


def test_aggregates_over_runs() -> None:
    spans = []
    for run, seconds in enumerate((2, 4, 9)):
        spans += [
            span(f"r{run}", run * 10, run * 10 + seconds, None, Kind.CHAIN, trace_id=f"t{run}"),
            span(f"a{run}", run * 10, run * 10 + 1, f"r{run}", trace_id=f"t{run}", name="fast"),
            span(
                f"b{run}",
                run * 10 + 1,
                run * 10 + seconds,
                f"r{run}",
                trace_id=f"t{run}",
                name="slow",
            ),
        ]
    result = analyze(build_traces(spans))

    assert (result.runs, result.p50_ns, result.p95_ns) == (3, 4 * SECOND, 9 * SECOND)
    assert result.path_run_id == "t2"
    assert result.bottleneck is not None
    assert (result.bottleneck.step.name, result.bottleneck.runs_on_path) == ("slow", 3)


def test_untraced_time_is_reported_but_not_the_bottleneck() -> None:
    result = analyze([build_trace([root(10), span("tool", 0, 2)])])

    assert result.untraced_share == pytest.approx(0.8)
    assert result.bottleneck is not None
    assert result.bottleneck.step.name == "tool"


def sequential(**second: object) -> list[object]:
    """Candidates when tool b runs straight after tool a."""
    first = {"input.value": "x", "output.value": '{"order": "ORD-1234"}'}
    links = second.pop("links", ())
    spans = [
        root(5),
        span("a", 0, 2, attributes=first),
        span("b", 2, 5, attributes=second, links=links),
    ]
    return list(analyze([build_trace(spans)]).parallel)


def test_independent_tools_could_run_in_parallel() -> None:
    result = analyze(
        [
            build_trace(
                [
                    root(6),
                    *(span(f"t{i}", i, i + 1) for i in range(3)),
                    span("llm", 3, 6, kind=Kind.LLM),
                ]
            )
        ]
    )

    (found,) = result.parallel
    assert found.names == ("t0", "t1", "t2")
    assert found.median_saving_ns == 2 * SECOND
    assert not found.data_checked


def test_recorded_data_confirms_or_rules_out_independence() -> None:
    (found,) = analyze(
        [
            build_trace(
                [
                    root(5),
                    span(
                        "a", 0, 2, attributes={"input.value": "x", "output.value": "first answer"}
                    ),
                    span(
                        "b", 2, 5, attributes={"input.value": "y", "output.value": "second answer"}
                    ),
                ]
            )
        ]
    ).parallel

    assert found.data_checked
    assert sequential(**{"input.value": '{"id": "ORD-1234"}'}) == []


def test_span_link_means_dependent() -> None:
    assert sequential(links=("a",)) == []


def test_an_llm_call_between_tools_separates_them() -> None:
    spans = [root(3), span("a", 0, 1), span("llm", 1, 2, kind=Kind.LLM), span("b", 2, 3)]

    assert analyze([build_trace(spans)]).parallel == ()


def test_retries_are_counted_and_not_called_parallel() -> None:
    spans = [
        root(5),
        span("try1", 0, 2, name="search", error=True),
        span("inner", 0, 2, "try1"),
        span("try2", 2, 5, name="search"),
    ]
    result = analyze([build_trace(spans)])

    assert (result.retries.count, result.retries.path_ns) == (1, 2 * SECOND)
    assert result.parallel == ()


def test_llm_stats_only_use_recorded_values() -> None:
    usage = {
        "gen_ai.usage.input_tokens": 100,
        "gen_ai.usage.output_tokens": "40",
        "gen_ai.response.time_to_first_chunk": 0.5,
    }
    spans = [
        root(4),
        span("a", 0, 2, kind=Kind.LLM, attributes=usage),
        span("b", 2, 4, kind=Kind.LLM, attributes={"gen_ai.usage.input_tokens": "n/a"}),
    ]
    llm = analyze([build_trace(spans)]).llm

    assert llm is not None
    assert (llm.calls, llm.input_tokens, llm.output_tokens) == (2, 100, 40)
    assert llm.output_tokens_per_second == 20
    assert llm.median_time_to_first_token_s == 0.5


def test_rejects_bad_arguments() -> None:
    with pytest.raises(TraceError):
        analyze([])
    with pytest.raises(ValueError, match="speedup"):
        analyze([twelve_second_trace()], speedup=0)
    with pytest.raises(TraceError, match="loop"):
        build_trace([span("a", 0, 1, "b"), span("b", 0, 1, "a")])
    with pytest.raises(TraceError, match="no usable"):
        build_trace([span("a", 2, 1, None)])


def test_bad_spans_become_warnings() -> None:
    trace = build_trace(
        [root(5), span("a", 0, 1), span("a", 0, 1), span("x", 0, 1, "y"), span("y", 0, 1, "x")]
    )

    assert len(trace.spans) == 2
    assert any("repeated ID" in w for w in trace.warnings)
    assert any("loop" in w for w in trace.warnings)


def test_off_path_steps_report_the_smallest_slack_seen() -> None:
    runs = [
        build_trace([root(9), span("main", 0, 9), span("side", 0, end)]) for end in (2.0, 7.0, 4.0)
    ]
    (off,) = analyze(runs).off_path

    assert (off.step.name, off.min_slack_ns) == ("side", 2 * SECOND)


def test_values_passed_between_tools_are_found_at_any_depth() -> None:
    spans = [
        root(5),
        span("a", 0, 2, attributes={"output.value": {"rows": [{"id": 12345}, ["x"]]}}),
        span("b", 2, 5, attributes={"input.value": {"row": 12345}}),
    ]

    assert analyze([build_trace(spans)]).parallel == ()
