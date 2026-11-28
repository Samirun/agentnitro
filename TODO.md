# TODO

## Needs the maintainer

- [ ] Sign in: `gh auth login` as Samirun
- [ ] Approve creating the public repo and pushing
- [ ] Decide whether to protect `main`, and enable private vulnerability reporting
- [ ] Export 10 or more real runs from the slow LangGraph app
- [ ] Create the PyPI project with trusted publishing

## Before v0.1.0

- [ ] Check LangSmith input against a real export (built from the documented run schema)
- [ ] Check a real LangGraph trace: agent names, node nesting, streaming spans
- [ ] Integration test using the OpenTelemetry SDK
- [ ] Release workflow (trusted publishing on tag)
- [ ] README GIF of `agentnitro demo`

## Later

- [ ] GitHub Action (v0.2)
- [ ] Langfuse and Jaeger input
- [ ] `agentnitro run -- python app.py` and `agentnitro pull langsmith`
- [ ] Parallel candidates between LangGraph nodes
