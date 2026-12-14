# Agents (section 7)

Run: `uv run python scripts/measure_s7.py` (needs the built frontend and Chromium). Numbers: `results/s7.json`.

No large language model is involved. The "thinking" step is a rule or a learned table, so this shows
the machinery around an agent (limits, approval, retries, checkpoints, traces, protocols), not how
well a model reasons.

What the numbers mean, and do not:

- 50 of 50 two-step tasks passed. They are fixed templates the rule policy was written for.
- With 30% simulated time-outs: 80% passed with no retries, 100% with two.
- The coding agent fixed 18 of 18 injected one-operator bugs. It searches only that kind of edit,
  so it says nothing about other bugs.
- Debate: a proposer that solves the equation beats a careless one because the judge can check
  answers exactly. This is not multi-agent research.
- Frameworks: LangGraph and the MCP SDK are used. CrewAI, LlamaIndex and vendor SDKs are not.
- The browser agent follows one fixed script on the local app. It is not general computer use.
- Human approval is a callback that refuses by default; there is no approval screen in the app.
