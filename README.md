# AgentNitro

AgentNitro finds what's actually making your AI agent slow (single, RAG or
multi-agent) and tells you what fixing it will save.

> **Pre-alpha.** Not on PyPI yet. Tested on LangGraph apps only; see [what has been
> tested](#how-far-to-trust-it).

## Why

When an agent is slow, it is hard to tell which part to fix. RAG? The model? A tool?
Speeding up a step that nothing waits for saves nothing. AgentNitro reads the traces you already record and finds the chain of steps
that sets the total time.

## Try it

```sh
git clone https://github.com/Samirun/agentnitro && cd agentnitro
uv run agentnitro demo                  # built-in synthetic trace
uv run agentnitro analyze traces.json   # your own file or folder
```

Or with Docker, which needs no Python and runs without network access:

```sh
docker compose run --rm --build agentnitro demo
TRACES_DIR=./my-traces docker compose run --rm agentnitro analyze /data
```

From the demo (synthetic data):

```text
AgentNitro · 5 runs · P50 12.1s · P95 12.8s
  Bottleneck: analysis_agent → reason · 5.2s per run (43% of end-to-end)
  On the critical path in 5/5 runs

What if: analysis_agent → reason 50% faster
  P50 saves 2.5s (12.1s → 9.6s)
  P95 saves 2.9s (12.8s → 9.9s)
  it is still the bottleneck afterwards

Ran one after another, may run in parallel
  load_history, load_policy: saves about 1.5s in 5/5 runs (no shared data seen)
```

Options: `--json`, `--md`, and `--speedup PERCENT` for the what-if.

## Input

The format is detected automatically.

| Format | Files |
|---|---|
| OpenTelemetry OTLP JSON | `.json`, or `.jsonl` with one document per line |
| LangSmith runs | JSON list, or one run per line |

Spans are classified with the OpenTelemetry GenAI, OpenInference, Traceloop and
LangSmith conventions. To set one yourself, add the attribute `agentnitro.span.kind`.

## How far to trust it

Traces record nesting, not waiting, so dependencies are inferred from timing and
savings are estimates. See [known limits](docs/ARCHITECTURE.md#known-limits).

To check them, we ran three LangGraph agents on a local model (`qwen2.5:1.5b`), made one
step about 2x faster for real, and compared the mean time of 8 runs:

| Agent | Step made faster | Before | Predicted | Measured |
|---|---|---|---|---|
| ReAct loop | `get_shipping` | 3.80s | 3.02s | 3.01s |
| ReAct loop | `get_orders` (parallel, off the path) | 3.80s | 3.80s | 3.78s |
| Supervisor, 2 workers | `get_shipping` | 4.36s | 3.35s | 3.39s |
| Supervisor, 2 workers | `get_invoices` (off the path) | 4.36s | 4.36s | 4.35s |
| RAG | `rerank` | 4.82s | 3.88s | 3.88s |
| RAG | `generate` (shorter answer) | 4.82s | 3.59s | 3.60s |

The model calls and decisions are real; tool and rerank times are random waits, repeated
in the rerun. Not tested: other frameworks, hosted models, production traces, or files
exported from hosted LangSmith. Reproduce it with
[`examples/ollama_agents.py`](examples/ollama_agents.py), free and offline.

## More

[Architecture](docs/ARCHITECTURE.md) · [Decisions](docs/DECISIONS.md) ·
[Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE)
