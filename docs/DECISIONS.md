# Decisions

## 1. Name: agentnitro
Rejected: kairoscope (taken on PyPI and GitHub), agent-throttle (reads as a rate limiter).

## 2. License: MIT
Rejected: Apache-2.0. Its patent grant is useful, but MIT is simpler.

## 3. Python 3.10 to 3.13
Rejected: 3.11+, which would shut out users on 3.10.

## 4. Standard-library core
Rejected: pandas or networkx. Startup time and zero-setup runs matter more.

## 5. Action lives in this repo: `Samirun/agentnitro@v1`
Rejected: `agentnitro/action`, which needs a GitHub organization.

## 6. Docker is an extra way to run, not a requirement
Rejected: Docker only. `uvx agentnitro` is the fastest first run, and a container
needs a volume mount to see the user's trace files.

## 7. uv with a committed lockfile
Rejected: requirements files. One lockfile serves local and Docker.

## 8. Dependencies come from timing
A span waits for every earlier sibling that ended before it started (1 ms tolerance).
Rejected: trusting only span links, which AI tracing libraries rarely record.

## 9. What-if scales a step's own time, by replaying the run
Rejected: subtracting time from the path, which ignores the next slowest branch.

## 10. Percentiles are nearest-rank, and the path shown is one real run
Rejected: adding per-step P95s, which gives a path that never happened.

## 11. Spans that outlive their parent are background work
Rejected: clipping them to the parent, which blames fire-and-forget tasks.

## 12. Own code for OTLP JSON
Rejected: the OpenTelemetry SDK and protobuf, to keep runtime dependencies at zero.

## 13. No hosted CI for now
Checks run locally and in Docker (see CONTRIBUTING). Rejected: GitHub Actions, which the
account cannot run at the moment.

## 14. Examples use a local model
Rejected: hosted models. Examples must run free, without accounts or API keys.
