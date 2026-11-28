"""Command-line entry point."""

import argparse
import io
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from agentnitro import __version__
from agentnitro.adapters import load
from agentnitro.core import TraceError, analyze
from agentnitro.demo import demo_traces
from agentnitro.report import to_json, to_markdown, to_text


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        prog="agentnitro", description="Find what's actually making your AI agent slow."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    options = argparse.ArgumentParser(add_help=False)
    output = options.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="print JSON")
    output.add_argument("--md", action="store_true", help="print Markdown")
    options.add_argument(
        "--speedup",
        type=_percent,
        default=0.5,
        metavar="PERCENT",
        help="how much faster the what-if makes a step (default: 50)",
    )

    run = commands.add_parser("analyze", parents=[options], help="analyze trace files")
    run.add_argument("paths", nargs="+", type=Path, help="trace files or folders of them")
    commands.add_parser("demo", parents=[options], help="analyze a built-in synthetic trace")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return its exit code."""
    args = build_parser().parse_args(argv)
    try:
        if args.command == "demo":
            traces, warnings = demo_traces(), ["synthetic demo data, not a measurement"]
        else:
            traces, warnings = load(args.paths)
        result = analyze(traces, speedup=args.speedup)
    except TraceError as error:
        print(f"agentnitro: error: {error}", file=sys.stderr)
        return 2
    result = replace(result, warnings=(*warnings, *result.warnings))
    render = to_json if args.json else to_markdown if args.md else to_text
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")
    print(render(result))
    return 0


def _percent(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = 0
    if not 0 < value <= 100:
        raise argparse.ArgumentTypeError("must be a number above 0 and at most 100")
    return value / 100
