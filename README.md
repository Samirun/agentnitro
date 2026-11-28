# AgentNitro

AgentNitro finds what's actually making your AI agent slow (single, RAG or
multi-agent) and tells you what fixing it will save.

> **Work in progress.** The analysis engine is not built yet and nothing is
> published to PyPI. Today the package only provides `--help` and `--version`.

## Development

Requires [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run mypy
```

Or with Docker only:

```sh
docker compose run --rm --build test
docker compose run --rm --build agentnitro --version
```

## Docs

- [Architecture](docs/ARCHITECTURE.md)
- [Decisions](docs/DECISIONS.md)

## License

MIT
