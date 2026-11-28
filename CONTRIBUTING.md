# Contributing

1. Install [uv](https://docs.astral.sh/uv/), then run `uv sync`.
2. Branch from `main` and use [conventional commits](https://www.conventionalcommits.org).
3. Add a test that fails without your change.
4. Before opening a PR:

   ```sh
   uv run ruff format . && uv run ruff check . && uv run mypy && uv run pytest
   ```

The core uses only the standard library. Record design choices in `docs/DECISIONS.md`.
Use synthetic traces in tests and issues: real ones can contain prompts and user data.
