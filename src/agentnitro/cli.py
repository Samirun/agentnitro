"""Command-line entry point."""

import argparse
from collections.abc import Sequence

from agentnitro import __version__


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        prog="agentnitro",
        description="Find what's actually making your AI agent slow.",
        epilog="Work in progress: the analysis engine is not available yet.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return its exit code."""
    parser = build_parser()
    parser.parse_args(argv)
    parser.print_help()
    return 0
