"""Text, Markdown and JSON reports."""

import json
from dataclasses import asdict
from typing import Any

from agentnitro.core.analysis import Analysis, OffPath
from agentnitro.core.model import Kind, Step

SCHEMA_VERSION = 1

#: Shorter steps are summed into one line of the path; JSON keeps all of them.
MIN_PATH_SHARE = 0.01


def to_json(analysis: Analysis) -> str:
    """Render every field, with durations in nanoseconds."""
    data: dict[str, Any] = {"schema_version": SCHEMA_VERSION, **asdict(analysis)}
    return json.dumps(data, indent=2, ensure_ascii=False)


def to_text(analysis: Analysis) -> str:
    """Render for a terminal, answer first."""
    return "\n\n".join(
        f"{title}\n" + "\n".join(f"  {line}" for line in lines) if lines else title
        for title, lines in _sections(analysis)
    )


def to_markdown(analysis: Analysis) -> str:
    """Render for a pull request or an issue."""
    blocks = []
    for index, (title, lines) in enumerate(_sections(analysis)):
        level = "##" if index == 0 else "###"
        items = "\n".join(f"- {_escape(line)}" for line in lines)
        blocks.append(f"{level} {_escape(title)}" + (f"\n\n{items}" if items else ""))
    return "\n\n".join(blocks)


def _sections(a: Analysis) -> list[tuple[str, list[str]]]:
    runs = "1 run" if a.runs == 1 else f"{a.runs} runs"
    times = (
        f"end-to-end {_s(a.p50_ns)}" if a.runs == 1 else f"P50 {_s(a.p50_ns)} · P95 {_s(a.p95_ns)}"
    )
    sections = [(f"AgentNitro · {runs} · {times}", _headline(a))]
    for what_if in a.what_ifs:
        before = _next(what_if.step, what_if.next_bottleneck)
        measured = (what_if.saving_p50_ns, a.p50_ns, what_if.p50_ns)
        tail = (what_if.saving_p95_ns, a.p95_ns, what_if.p95_ns)
        lines = [_saving("" if a.runs == 1 else "P50 ", *measured)]
        if a.runs > 1:
            lines.append(_saving("P95 ", *tail))
        sections.append(
            (f"What if: {_label(what_if.step)} {what_if.speedup:.0%} faster", [*lines, before])
        )
    if a.parallel:
        lines = []
        for p in a.parallel:
            basis = "no shared data seen" if p.data_checked else "unverified: check the data flow"
            scope = "" if a.runs == 1 else f" in {p.runs}/{a.runs} runs"
            calls = ", ".join(p.names)
            lines.append(f"{calls}: saves about {_s(p.median_saving_ns)}{scope} ({basis})")
        sections.append(("Ran one after another, may run in parallel", lines))

    title = "Critical path" if a.runs == 1 else f"Critical path of the P95 run ({a.path_run_id})"
    sections.append((title, _path(a)))
    breakdown = [" · ".join(f"{k.value} {v:.0%}" for k, v in a.kinds if v >= 0.005)]
    if len(a.agents) > 1:
        breakdown.append(" · ".join(f"{name} {v:.0%}" for name, v in a.agents if v >= 0.005))
    sections.append(("Critical-path time by type and agent", breakdown))
    if a.off_path:
        lines = [f"{_label(o.step)} ({_room(o)})" for o in a.off_path]
        sections.append(("Never on the critical path (speeding these up saves 0s)", lines))
    if a.llm:
        sections.append(("LLM calls", _llm(a)))
    if a.retries.count:
        text = f"{a.retries.count} failed attempt(s), {_s(a.retries.path_ns)} on the critical path"
        sections.append(("Retries", [text]))
    if a.warnings:
        sections.append(("Warnings", list(a.warnings)))
    sections.append(
        ("Dependencies are inferred from timing, so savings are estimates, not guarantees.", [])
    )
    return sections


def _headline(a: Analysis) -> list[str]:
    lines = []
    if a.bottleneck:
        b = a.bottleneck
        lines.append(
            f"Bottleneck: {_label(b.step)} · {_s(b.path_ns / a.runs)}"
            f"{'' if a.runs == 1 else ' per run'} ({b.share:.0%} of end-to-end)"
        )
        if a.runs > 1:
            lines.append(f"On the critical path in {b.runs_on_path}/{a.runs} runs")
    if a.untraced_share >= 0.1:
        lines.append(f"Untraced: {a.untraced_share:.0%} of end-to-end has no span to explain it")
    return lines


def _path(a: Analysis) -> list[str]:
    shown = [p for p in a.path if p.duration_ns >= a.path_run_ns * MIN_PATH_SHARE]
    lines = [f"{_s(p.duration_ns):>8}  {_label(p.step)}" for p in shown]
    hidden = len(a.path) - len(shown)
    if hidden:
        rest = a.path_run_ns - sum(p.duration_ns for p in shown)
        lines.append(f"{_s(rest):>8}  in {hidden} step(s) under {MIN_PATH_SHARE:.0%} each")
    return lines


def _llm(a: Analysis) -> list[str]:
    llm = a.llm
    if llm is None:
        return []
    lines = [f"{llm.calls} calls, {llm.calls_per_run:.1f} per run"]
    if llm.input_tokens is not None:
        lines.append(f"{llm.input_tokens:,} input tokens")
    if llm.output_tokens is not None:
        rate = llm.output_tokens_per_second
        speed = "" if rate is None else f" ({rate:.0f} per second)"
        lines.append(f"{llm.output_tokens:,} output tokens{speed}")
    if llm.median_time_to_first_token_s is not None:
        lines.append(f"{llm.median_time_to_first_token_s:.2f}s median time to first token")
    return lines


def _saving(prefix: str, saving_ns: int, before_ns: int, after_ns: int) -> str:
    return f"{prefix}saves {_s(saving_ns)} ({_s(before_ns)} → {_s(after_ns)})"


def _next(step: Step, following: Step | None) -> str:
    if following is None:
        return "then nothing traced is left on the critical path"
    if following == step:
        return "it is still the bottleneck afterwards"
    return f"then the bottleneck is {_label(following)}"


def _room(off: OffPath) -> str:
    if off.min_slack_ns is None:
        return "nothing waits for it"
    return f"slack {_s(off.min_slack_ns)}"


def _label(step: Step) -> str:
    suffix = " [untraced time]" if step.kind is Kind.UNTRACED else ""
    return _printable(step.label) + suffix


def _printable(text: str) -> str:
    """Drop control characters, so span names cannot drive the terminal."""
    return "".join(c if c.isprintable() else "?" for c in text)


def _escape(text: str) -> str:
    for char in "\\`*_[]<>|@#":
        text = text.replace(char, f"\\{char}" if char not in "<@" else f"&#{ord(char)};")
    return text


def _s(nanoseconds: float) -> str:
    seconds = nanoseconds / 1e9
    return f"{seconds:.2f}s" if seconds < 1 else f"{seconds:.1f}s"
