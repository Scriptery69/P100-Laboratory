<!-- Autor: Claude -->
# Multi-agent: one agent vs a team on the same four GPUs

Question: on one 4× P100 box, is it faster to run one coding agent, or a "swarm" where a leader plans and supervises while several
workers write code in parallel?

## Harness

[`tools/multi-agent/orchestrator.py`](../tools/multi-agent/orchestrator.py), written by Gemini and fixed by Claude:

- one leader and N workers, each with its own OpenAI-compatible endpoint and model;
- tools: `read_file`, `write_file`, `list_dir`, `run_shell` (sandboxed to the run directory, with timeouts);
- the leader splits the task, dispatches subtasks in parallel, verifies, runs tests and reassigns failures;
- the same code also runs in "single agent" mode for comparison;
- `mock_server.py` is a scripted fake OpenAI server for testing the plumbing.

Claude's fixes:

- A response cut by `max_tokens` is no longer treated as "done". The agent is asked to continue in smaller `write_file` calls.
- A model that answers with prose instead of tool calls before finishing gets up to two "reply DONE when finished" nudges.

**Task** ([`tools/multi-agent/tasks/logforge`](../tools/multi-agent/tasks/logforge/)):

- `logforge`, a log-analysis CLI: parser for 3 formats, filters, aggregator, correlator, exporter and CLI. That is five independent
  modules plus one integration module.
- 33 hidden pytest tests.
- The measured runs used the original Romanian spec; this repository ships an English translation.

## 1. Concurrent serving throughput (total tokens/s; per-stream in parentheses)

| Model / engine | 1 | 2 at once | 4 at once |
|---|---|---|---|
| Qwen4-35B Q8, Strata `--batch 1` (queue) | 167 | 156 | 149 |
| Qwen4-35B Q8, Strata `--batch 4` | 166 | 187 (94) | **219 (55)** |
| Flash Q8, `--batch 1` | 69 | 64 | 65 |
| Flash Q8, `--batch 4` | 69 | 68 (34) | 76 (19) |
| Qwen 27B Q8, llama.cpp `-np 1` | 47 | 43 | 45 |
| Qwen 27B Q8, llama.cpp `-np 4` | 47 | 53 (27) | 39 (10) |

## 2. Real task results

| Configuration | Tests | Time | Tokens read / written |
|---|---|---|---|
| **Qwen4, single agent** (3 runs) | 32/33 | **4.4–4.6 min** | 0.6–1.0 M / 40k |
| Qwen4, leader + 3 workers (3 runs) | 32/33 | 7.0–8.8 min | 1.2–1.7 M / 70–96k |
| Qwen4, leader + 4 workers (2 runs) | 32/33 | 8.6–9.2 min | 1.1–1.7 M / 90–99k |
| Flash, single agent | 32/33 | 34 min | 2.5 M / 132k |
| Flash, leader + 3 workers | **33/33** | 33 min | 1.3 M / 135k |
| Qwen 27B, single agent | 32/33 | 54 min | 1.9 M / 192k |

The test that almost always failed (`test_parse_status_spec`, an inverted range "500-400") checks behaviour the spec never states.
It is a gap in the task, not in the models.

## Conclusions

- On this machine **a single Qwen4 agent is fastest**. The team is 1.6–2× slower for three reasons:
  - the leader spends about 70 s planning;
  - every worker re-reads the spec and the code, so 2–3× more prompt tokens are processed;
  - all agents share the same four GPUs.
- Concurrent serving pays off only for Qwen4 (`--batch 4`: +47% total throughput). For Flash, whose experts are streamed from RAM,
  and for dense Qwen 27B it barely helps.
- Two Q8 models cannot be resident at the same time: Qwen4 (37 GB) + Qwen 27B (29 GB) > 64 GB.
- Teams make sense when agents spend long stretches waiting on tools (builds, long test suites) or when several users share the box.
  They do not pay off for tasks of a few minutes.
- Agent frameworks with native delegation (for example Hermes Agent's `delegate_task` with per-worker endpoints and worktree
  isolation) already cover this pattern. No extra framework is needed.
