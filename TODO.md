# TODO

## Needs the maintainer

- [ ] Sign in: `gh auth login` as Samirun
- [ ] Approve creating the public repo and pushing
- [ ] Decide whether to protect `main`, and enable private vulnerability reporting
- [ ] Create the PyPI project with trusted publishing

## Before v0.1.0

- [ ] Check LangSmith input against public sample data (built from the documented run schema)
- [ ] Build a small LangGraph sample app with a fake model and analyze its traces:
      agent names, node nesting, streaming spans
- [ ] Integration test using the OpenTelemetry SDK
- [ ] Release workflow (trusted publishing on tag)
- [ ] README GIF of `agentnitro demo`

## Later

- [ ] GitHub Action (v0.2)
- [ ] Langfuse and Jaeger input
- [ ] `agentnitro run -- python app.py` and `agentnitro pull langsmith`
- [ ] Parallel candidates between LangGraph nodes
