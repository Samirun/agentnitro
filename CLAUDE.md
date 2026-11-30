# AgentNitro

Open-source (MIT) Python package that reads OpenTelemetry traces from any AI
agent and reports the critical path, the bottleneck, what fixing it saves, and
what becomes the bottleneck next.

Status: v0.1 first draft (engine, CLI, OTLP and LangSmith input). Not released.
Open work is in `TODO.md`.

## Commands

- Install: `uv sync`
- Test: `uv run pytest`
- Lint: `uv run ruff check . && uv run ruff format --check .`
- Types: `uv run mypy`
- Try it: `uv run agentnitro demo`
- Docker: `docker compose run --rm --build test`

On the maintainer's Mac, `uv` and `gh` live in `.tools/bin` (git-ignored).

## Layout

- `src/agentnitro/core/`: span model, DAG, critical path, what-if
- `src/agentnitro/adapters/`: trace formats to the core span model
- `src/agentnitro/report/`: terminal, JSON and Markdown output
- `src/agentnitro/demo.py`: synthetic trace for `agentnitro demo`
- `examples/`: sample apps that regenerate `tests/fixtures/` (then rerun the tests).
  `ollama_agents.py` needs a local Ollama; never use paid models or accounts
- `src/agentnitro/cli.py`: thin CLI over the above

## Code rules

- Core is deterministic and stdlib-only: no LLM calls, no network.
- Dependencies point inward: `adapters` and `report` import `core`, never the reverse.
- Every public function is typed and tested. mypy runs in strict mode.
- Never invent numbers. Label inferred dependencies as inferred, and report
  uninstrumented time as "untraced".
- Smallest thing that works. Non-goals are in `docs/ARCHITECTURE.md`.
- Record design choices in `docs/DECISIONS.md` with the rejected alternative.
- Test with synthetic traces or sample apps built here. Do not ask the maintainer for
  real traces.
- Synthetic fixtures only. Never commit real traces: they can hold prompts and
  customer data.

## Git and account rules

- Personal account `Samirun` only. Always write `Samirun/agentnitro` in `gh`
  commands. Never touch an organization or another repository.
- Stay inside this folder. Do not read or change sibling projects.
- Ask before anything that pushes, publishes or changes GitHub settings.
- After the first push, work on branches and open PRs with `gh pr create`.
- Conventional commits (`feat:`, `fix:`, `chore:`, `docs:`, `test:`, `ci:`).
