# Architecture

All analysis lives in one small, deterministic core. Every surface is a thin client.

    trace files -> adapters -> core -> report -> CLI (later: GitHub Action)

| Module | Job |
|---|---|
| `adapters` | Detect the format, convert to `Span`, classify LLM / retrieval / tool / ... |
| `core/model.py` | `Span`, `Trace`, `Step`; build one tree per run and collect warnings |
| `core/path.py` | Critical path |
| `core/replay.py` | Re-run a trace with changed durations; slack |
| `core/parallel.py` | Back-to-back calls that may be independent |
| `core/analysis.py` | Combine runs into one `Analysis` |
| `report` | Text, Markdown, JSON |

## Algorithm

**Critical path.** Start at the end of the root. Step to the child that finished
last, then to the child that finished last before that one started, and recurse.
Gaps are the parent's own time. Segments add up exactly to the end-to-end time.

**Replay.** Each span starts a fixed delay after the last earlier sibling that had
ended when it started. Shortening a step re-times everything after it, so savings
stop where another branch takes over.

**Slack.** A backward pass over the same dependencies.

**Steps.** Spans with the same agent, name and kind. The bottleneck is the step with
the most critical-path time over all runs.

Cost is O(n log n) in spans for path, replay and slack. Each what-if and each
parallel candidate is one more replay. Files are read into memory.

## Edge cases

| Case | Behaviour |
|---|---|
| Gap with no child span | Reported as untraced when the parent only wraps work |
| Span outlives its parent | Background work, with a warning |
| Several roots, missing parent | Covered by a virtual root; missing parents warn |
| Unfinished, negative, duplicate or looping spans | Skipped with a warning |

## Known limits

- Timing cannot prove a dependency. Savings are estimates, and the report says so.
- Two independent chains side by side can look dependent; savings are then too low.
- Parallel candidates cover sibling tool, retrieval and embedding calls, not graph nodes.
  "No shared data seen" only compares recorded values; it does not prove independence.
- Replay does not model shared resources, such as parallel calls competing for one GPU or
  a rate limit.
- Async streams that close after their parent count as background work.

## Scope

| Capability | Version |
|---|---|
| Critical path, slack, what-if, next bottleneck | v0.1, done |
| Back-to-back independent calls | v0.1, done |
| LLM tokens, time to first token, retries | v0.1, done |
| GitHub Action with a PR comment | v0.2 |
| Concurrency timeline and spikes | v0.2 |
| CLAUDE.md / AGENTS.md declared vs observed structure | v0.3 |
| Common prompt-prefix finder (opt-in), cost from a price file | v0.3 |
| Concurrency what-if on recorded traces | v0.4 |

The profiling rows cover the useful parts of the NVIDIA NeMo Agent Toolkit profiler
from plain OpenTelemetry traces.

## Non-goals

- Fixing the user's code automatically
- Being an observability platform or a trace store
- Machine-learning usage forecasts, or vendor-specific routing hints
