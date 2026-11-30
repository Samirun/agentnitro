"""Combine the analysis of one or more runs."""

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from agentnitro.core.model import Kind, Span, Step, Trace, TraceError
from agentnitro.core.parallel import ParallelCandidate, parallel_candidates
from agentnitro.core.path import critical_path
from agentnitro.core.replay import replay, slack

TTFT_KEYS = ("gen_ai.response.time_to_first_chunk", "gen_ai.server.time_to_first_token")
INPUT_TOKEN_KEYS = ("gen_ai.usage.input_tokens", "llm.token_count.prompt")
OUTPUT_TOKEN_KEYS = ("gen_ai.usage.output_tokens", "llm.token_count.completion")


@dataclass(frozen=True)
class StepStat:
    """A step's time on the critical path, over all runs."""

    step: Step
    path_ns: int
    share: float
    runs_on_path: int


@dataclass(frozen=True)
class PathStep:
    """Consecutive critical-path time in one step of the representative run."""

    step: Step
    duration_ns: int


@dataclass(frozen=True)
class WhatIf:
    """Predicted effect of speeding up one step."""

    step: Step
    speedup: float
    p50_ns: int
    p95_ns: int
    saving_p50_ns: int
    saving_p95_ns: int
    next_bottleneck: Step | None


@dataclass(frozen=True)
class ParallelSaving:
    """A parallel candidate, over all runs."""

    names: tuple[str, ...]
    runs: int
    median_saving_ns: int
    data_checked: bool


@dataclass(frozen=True)
class OffPath:
    """A step that was never on the critical path."""

    step: Step
    #: Smallest room to grow seen in any run; None when nothing waits for it.
    min_slack_ns: int | None


@dataclass(frozen=True)
class LlmStats:
    """LLM usage. Token figures only cover calls that recorded them."""

    calls: int
    calls_per_run: float
    input_tokens: int | None
    output_tokens: int | None
    output_tokens_per_second: float | None
    median_time_to_first_token_s: float | None


@dataclass(frozen=True)
class RetryStats:
    """Failed attempts that were followed by another call to the same step."""

    count: int
    path_ns: int


@dataclass(frozen=True)
class Analysis:
    """Everything a report needs."""

    runs: int
    p50_ns: int
    p95_ns: int
    path_run_id: str
    path_run_ns: int
    path: tuple[PathStep, ...]
    steps: tuple[StepStat, ...]
    kinds: tuple[tuple[Kind, float], ...]
    agents: tuple[tuple[str, float], ...]
    bottleneck: StepStat | None
    untraced_share: float
    what_ifs: tuple[WhatIf, ...]
    parallel: tuple[ParallelSaving, ...]
    off_path: tuple[OffPath, ...]
    llm: LlmStats | None
    retries: RetryStats
    warnings: tuple[str, ...]


def percentile(values: Sequence[int], percent: float) -> int:
    """Nearest-rank percentile: always a value that was observed."""
    if not values:
        raise ValueError("percentile of no values")
    return sorted(values)[max(0, math.ceil(percent / 100 * len(values)) - 1)]


def analyze(traces: Sequence[Trace], speedup: float = 0.5, top: int = 3) -> Analysis:
    """Analyze runs of the same agent.

    Args:
        traces: One trace per run.
        speedup: Fraction of a step's own time removed by the what-if, in (0, 1].
        top: How many steps to run the what-if for.
    """
    if not traces:
        raise TraceError("no traces to analyze")
    if not 0 < speedup <= 1:
        raise ValueError("speedup must be greater than 0 and at most 1")

    totals = [t.root.duration_ns for t in traces]
    p50, p95 = percentile(totals, 50), percentile(totals, 95)
    stats = _step_stats(traces)
    traced = [s for s in stats if s.step.kind is not Kind.UNTRACED]
    path_trace = traces[totals.index(p95)]

    kinds: Counter[Kind] = Counter()
    agents: Counter[str] = Counter()
    for stat in stats:
        kinds[stat.step.kind] += stat.path_ns
        agents[stat.step.agent or "(no agent)"] += stat.path_ns
    total = sum(totals)

    return Analysis(
        runs=len(traces),
        p50_ns=p50,
        p95_ns=p95,
        path_run_id=path_trace.trace_id,
        path_run_ns=path_trace.root.duration_ns,
        path=_path_steps(path_trace),
        steps=tuple(stats),
        kinds=tuple((k, _share(v, total)) for k, v in kinds.most_common()),
        agents=tuple((a, _share(v, total)) for a, v in agents.most_common()),
        bottleneck=traced[0] if traced else None,
        untraced_share=_share(kinds[Kind.UNTRACED], total),
        what_ifs=tuple(_what_if(traces, s.step, speedup, p50, p95) for s in traced[:top]),
        parallel=_parallel(traces),
        off_path=_off_path(traces, {s.step for s in stats}),
        llm=_llm(traces),
        retries=_retries(traces),
        warnings=_warnings(traces),
    )


def _share(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


def _step_stats(traces: Sequence[Trace]) -> list[StepStat]:
    time: Counter[Step] = Counter()
    runs: Counter[Step] = Counter()
    for trace in traces:
        seen = set()
        for segment in critical_path(trace):
            step = trace.step(trace.spans[segment.span_id])
            time[step] += segment.duration_ns
            seen.add(step)
        runs.update(seen)
    total = sum(t.root.duration_ns for t in traces)
    stats = [StepStat(s, ns, _share(ns, total), runs[s]) for s, ns in time.items()]
    return sorted(stats, key=lambda s: (-s.path_ns, s.step))


def _path_steps(trace: Trace) -> tuple[PathStep, ...]:
    merged: list[PathStep] = []
    for segment in critical_path(trace):
        step = trace.step(trace.spans[segment.span_id])
        if merged and merged[-1].step == step:
            merged[-1] = PathStep(step, merged[-1].duration_ns + segment.duration_ns)
        else:
            merged.append(PathStep(step, segment.duration_ns))
    return tuple(merged)


def _what_if(traces: Sequence[Trace], step: Step, speedup: float, p50: int, p95: int) -> WhatIf:
    faster = [
        replay(t, {s.span_id: 1 - speedup for s in t.spans.values() if t.step(s) == step})
        for t in traces
    ]
    totals = [t.root.duration_ns for t in faster]
    new_p50, new_p95 = percentile(totals, 50), percentile(totals, 95)
    remaining = [s.step for s in _step_stats(faster) if s.step.kind is not Kind.UNTRACED]
    return WhatIf(
        step=step,
        speedup=speedup,
        p50_ns=new_p50,
        p95_ns=new_p95,
        saving_p50_ns=p50 - new_p50,
        saving_p95_ns=p95 - new_p95,
        next_bottleneck=remaining[0] if remaining else None,
    )


def _parallel(traces: Sequence[Trace]) -> tuple[ParallelSaving, ...]:
    grouped: dict[tuple[str, ...], list[tuple[str, ParallelCandidate]]] = {}
    for trace in traces:
        for candidate in parallel_candidates(trace):
            grouped.setdefault(candidate.names, []).append((trace.trace_id, candidate))
    savings = [
        ParallelSaving(
            names=names,
            runs=len({run for run, _ in found}),
            median_saving_ns=percentile([c.saving_ns for _, c in found], 50),
            data_checked=all(c.data_checked for _, c in found),
        )
        for names, found in grouped.items()
    ]
    return tuple(sorted(savings, key=lambda s: (-s.median_saving_ns, s.names)))


def _off_path(traces: Sequence[Trace], on_path: set[Step]) -> tuple[OffPath, ...]:
    room: dict[Step, int | None] = {}
    for trace in traces:
        slacks = slack(trace)
        for span in trace.spans.values():
            step = trace.step(span)
            if step in on_path or step.kind is Kind.UNTRACED or span.duration_ns == 0:
                continue
            own, known = slacks[span.span_id], room.get(step)
            room[step] = own if known is None else known if own is None else min(own, known)
    return tuple(OffPath(step, room[step]) for step in sorted(room))


def _llm(traces: Sequence[Trace]) -> LlmStats | None:
    calls = [s for t in traces for s in t.spans.values() if s.kind is Kind.LLM]
    if not calls:
        return None
    inputs = [v for s in calls if (v := _number(s, INPUT_TOKEN_KEYS)) is not None]
    timed = [(v, s.duration_ns) for s in calls if (v := _number(s, OUTPUT_TOKEN_KEYS)) is not None]
    outputs = sum(v for v, _ in timed)
    seconds = sum(ns for _, ns in timed) / 1e9
    firsts = sorted(v for s in calls if (v := _number(s, TTFT_KEYS)) is not None)
    return LlmStats(
        calls=len(calls),
        calls_per_run=len(calls) / len(traces),
        input_tokens=int(sum(inputs)) if inputs else None,
        output_tokens=int(outputs) if timed else None,
        output_tokens_per_second=outputs / seconds if timed and seconds else None,
        median_time_to_first_token_s=firsts[(len(firsts) - 1) // 2] if firsts else None,
    )


def _number(span: Span, keys: tuple[str, ...]) -> float | None:
    for key in keys:
        try:
            value = float(span.attributes[key])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(value):
            return value
    return None


def _retries(traces: Sequence[Trace]) -> RetryStats:
    count = path_ns = 0
    for trace in traces:
        failed: set[str] = set()
        for span_id in trace.order:
            last_start: dict[str, int] = {}
            for child in reversed(trace.children_of(span_id)):
                if child.error and last_start.get(child.name, -1) >= child.end_ns:
                    failed.add(child.span_id)
                last_start.setdefault(child.name, child.start_ns)
        count += len(failed)
        if failed:
            inside = set(failed)
            for span_id in trace.order:
                if span_id in inside:
                    inside.update(trace.children.get(span_id, ()))
            path_ns += sum(s.duration_ns for s in critical_path(trace) if s.span_id in inside)
    return RetryStats(count, path_ns)


def _warnings(traces: Sequence[Trace]) -> tuple[str, ...]:
    counts = Counter(w for t in traces for w in t.warnings)
    return tuple(w if n == 1 else f"{w} (in {n} runs)" for w, n in counts.items())
