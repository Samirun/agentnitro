import json
import subprocess
import sys
from pathlib import Path

import pytest
from builders import root, span, twelve_second_trace

from agentnitro import __version__
from agentnitro.cli import main
from agentnitro.core import Kind, analyze, build_trace
from agentnitro.demo import demo_document, demo_traces
from agentnitro.report import to_markdown, to_text

Capture = pytest.CaptureFixture[str]


def test_version_flag(capsys: Capture) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])

    assert exit_info.value.code == 0
    assert capsys.readouterr().out == f"agentnitro {__version__}\n"


def test_demo_answers_first_and_says_it_is_synthetic(capsys: Capture) -> None:
    assert main(["demo"]) == 0
    out = capsys.readouterr().out

    assert "Bottleneck: analysis_agent → reason" in out.splitlines()[1]
    assert "synthetic demo data" in out


def test_analyze_file_matches_demo(tmp_path: Path, capsys: Capture) -> None:
    file = tmp_path / "traces.json"
    file.write_text(json.dumps(demo_document()))
    assert main(["analyze", str(file), "--json", "--speedup", "25"]) == 0
    data = json.loads(capsys.readouterr().out)

    assert data["schema_version"] == 1
    assert data["runs"] == 5
    assert data["p95_ns"] == analyze(demo_traces()).p95_ns
    assert data["what_ifs"][0]["speedup"] == 0.25


def test_errors_go_to_stderr(tmp_path: Path, capsys: Capture) -> None:
    assert main(["analyze", str(tmp_path / "missing.json")]) == 2
    captured = capsys.readouterr()

    assert captured.out == ""
    assert "no such file" in captured.err


@pytest.mark.parametrize("value", ["0", "101", "-5", "nan", "fast"])
def test_speedup_must_be_a_percentage(value: str) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["demo", f"--speedup={value}"])

    assert exit_info.value.code == 2


def test_markdown(capsys: Capture) -> None:
    assert main(["demo", "--md"]) == 0
    assert capsys.readouterr().out.startswith("## AgentNitro · 5 runs")


def test_single_run_wording() -> None:
    text = to_text(analyze([twelve_second_trace()]))

    assert "AgentNitro · 1 run · end-to-end 12.0s" in text
    assert "saves 4.0s (12.0s → 8.0s)" in text
    assert "P95" not in text


def test_report_shows_untraced_retries_and_first_token() -> None:
    usage = {"gen_ai.response.time_to_first_chunk": 0.25}
    spans = [
        root(10),
        span("a", 0, 1, name="search", error=True),
        span("b", 1, 2, name="search"),
        span("c", 2, 3, kind=Kind.LLM, attributes=usage),
        span("bg", 2, 60),
    ]
    text = to_text(analyze([build_trace(spans)]))

    assert "Untraced: 70%" in text
    assert "1 failed attempt(s), 1.0s on the critical path" in text
    assert "0.25s median time to first token" in text
    assert "bg (nothing waits for it)" in text


def test_span_names_cannot_inject_terminal_codes_or_markup() -> None:
    result = analyze([build_trace([root(1), span("a", 0, 1, name="\x1b[2J<b>@team")])])

    assert "\x1b" not in to_text(result)
    assert "<b>" not in to_markdown(result)
    assert "@team" not in to_markdown(result)


def test_tiny_path_steps_are_summed() -> None:
    text = to_text(analyze([build_trace([root(10), span("a", 0.001, 9.999)])]))

    assert "10.0s  a" in text
    assert "in 2 step(s) under 1% each" in text


def test_runs_as_a_module() -> None:
    command = [sys.executable, "-m", "agentnitro", "--version"]

    assert subprocess.check_output(command, text=True) == f"agentnitro {__version__}\n"
