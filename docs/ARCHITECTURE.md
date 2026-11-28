# Architecture

Stub. The data model and algorithm get written before the engine is started.

All analysis lives in one small, deterministic core. Every surface (CLI, GitHub
Action, later an editor extension and live monitor) is a thin client of it.

    trace files -> adapters -> core -> report -> CLI / GitHub Action

## Planned scope

| Capability | Version |
|---|---|
| Critical path, slack, nested stack per agent | v0.1 |
| Bottleneck ranking, what-if savings, next bottleneck | v0.1 |
| Independent steps that ran one after another | v0.1 |
| LLM token metrics and time to first token | v0.1 |
| GitHub Action with a PR comment | v0.2 |
| Queue/wait detection, concurrency timeline | v0.2 |
| CLAUDE.md / AGENTS.md declared vs observed structure | v0.3 |
| Common prompt-prefix finder (opt-in), cost report from a price file | v0.3 |
| Concurrency what-if on recorded traces | v0.4 |

The profiling rows cover the useful parts of the NVIDIA NeMo Agent Toolkit
profiler from plain OpenTelemetry traces.

## Non-goals

- Fixing the user's code automatically
- Being an observability platform or a trace store
- Machine-learning usage forecasts, or vendor-specific routing hints

## Known risks

- Spans record nesting, not waiting. Edges inferred from timing must be labelled.
- Independence of sequential steps cannot be proven from timing alone; report
  those savings as candidates.
- Streaming and background tasks blur span end times.
- Missing spans show up as gaps; report them as "untraced".
- P95 values do not add up: per-step P95s must not be presented as a path sum.
