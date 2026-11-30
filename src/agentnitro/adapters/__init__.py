"""Convert trace formats into the core span model."""

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from agentnitro.adapters import langsmith, otlp
from agentnitro.core.model import Span, Trace, TraceError, build_traces

_FORMATS = (otlp, langsmith)


def load(paths: Iterable[Path]) -> tuple[list[Trace], list[str]]:
    """Read trace files, or every .json/.jsonl file directly inside a folder."""
    spans: list[Span] = []
    unfinished = 0
    for path in paths:
        for file in _files(path):
            try:
                text = file.read_text(encoding="utf-8-sig")
            except (OSError, UnicodeDecodeError) as error:
                raise TraceError(f"cannot read {file}: {error}") from error
            try:
                found, skipped = parse(text)
            except TraceError as error:
                raise TraceError(f"{file}: {error}") from error
            spans += found
            unfinished += skipped
    if not spans:
        raise TraceError("no finished spans found")
    warnings = [f"skipped {unfinished} unfinished span(s)"] if unfinished else []
    return build_traces(spans), warnings


def parse(text: str) -> tuple[list[Span], int]:
    """Parse one file's text. Returns the spans and how many were unfinished."""
    spans: list[Span] = []
    unfinished = 0
    for document in _documents(text):
        format_ = next((f for f in _FORMATS if f.matches(document)), None)
        if format_ is None:
            raise TraceError("not a supported trace format (OTLP JSON or LangSmith runs)")
        for span in format_.parse(document):
            if span is None:
                unfinished += 1
            else:
                spans.append(span)
    return spans, unfinished


def _documents(text: str) -> list[Any]:
    try:
        return [json.loads(text)]
    except ValueError as error:
        lines = [line for line in text.splitlines() if line.strip()]
        if len(lines) < 2:
            raise TraceError(f"not valid JSON: {error}") from error
    except RecursionError as error:
        raise TraceError("JSON is nested too deeply") from error
    try:
        return [json.loads(line) for line in lines]
    except (ValueError, RecursionError) as error:
        raise TraceError(f"not valid JSON or JSON Lines: {error}") from error


def _files(path: Path) -> list[Path]:
    if not path.exists():
        raise TraceError(f"no such file or folder: {path}")
    if not path.is_dir():
        return [path]
    files = sorted(p for p in path.iterdir() if p.suffix in {".json", ".jsonl"} and p.is_file())
    if not files:
        raise TraceError(f"no .json or .jsonl files in {path}")
    return files
