<!-- Autor: Claude -->
# Tools

Everything here talks to an OpenAI-compatible HTTP endpoint (llama-server, the Strata server, maya-ds4) and uses only the Python
standard library, unless noted otherwise. Paths and machine-specific hooks are environment variables; each script's header says which.

Some file and key names are Romanian, the lab's working language: *citire* = read, *rez* = results, *medie* = mean,
*paznic* = watchman, *refuz* = refusal. Prompts used in published measurements are kept verbatim, some in Romanian, so that the
numbers stay reproducible. Each script's header gives the English meaning.

| Folder | Script | Purpose |
|---|---|---|
| `bench/` | `bench.py` | 4 fixed requests (code / long prompt / text / edit), greedy, speeds from the server's `timings` |
| | `tune.py` | 5 × 700-token realistic requests, mean generation speed (the `tune.py` numbers in the docs) |
| | `citire.py` | Prompt-read (prefill) speed at a given length, unique prompt (no cache hit) |
| | `filltest.py` | Fills one conversation step by step up to 1M tokens; read/generate speed per step plus a needle check |
| | `ab.sh` | Stock vs overclocked A/B per model (speed, read, greedy identity); you plug in your own launcher |
| | `sweep.sh` | MTP draft length × lookup sweep for a Strata engine profile |
| `eval/battery/` | `gen.py`, `run.py`, `t_c1.py`, `t_c2.py`, `items.json` | The 11-item reasoning/attention/coding battery with brute-force-verified answers and hidden tests |
| `eval/long-context/` | `make.py`, `run.py` | 500k → 1M same-conversation coding test (hidden bug, then a dependent task) graded in a `bwrap` sandbox |
| `eval/realtest/` | `realtest.py`, `longctx.py` | Real-context tests: code/edit/essay branched from 128k+ of source code; three needles at 10/50/90% up to 1M |
| `eval/` | `intel.py` | GPQA Diamond + AIME 2025 runner (datasets not included) |
| `quality/` | `quality.py`, `compare.py` | MMLU-300 + GSM8K-60 greedy check and a production-vs-reference comparison |
| `abliteration/` | `dir.cpp`, `abl.py`, `refuz.py` | Refusal-direction extraction (llama.cpp callback), GGUF orthogonalization, refusal-rate test |
| | `mtp_merge.py` | Merges the Qwen4 MTP sidecar into the main GGUF as `blk.40` |
| | `repack_fuse_q8.py` | Lossless QKV / beta-alpha fusion for Qwen 27B (no gain; kept for reference) |
| `monitoring/` | `paznic-gpu.py` | GPU watchdog: ECC / retired pages / Xid; on an alarm, stop all GPU work and drop to stock clocks |
| | `paznic-ssd.py` | SSD SMART watchdog (SATA + NVMe) |
| | `power_logger.py` | 1 Hz power/thermal logger with fsync (for diagnosing sudden power loss) |
| `multi-agent/` | `orchestrator.py`, `mock_server.py`, `configs/` | Leader + workers vs single-agent harness (by Gemini; `python3 mock_server.py --selftest`) |
| | `conc.py` | N concurrent requests: aggregate and per-stream throughput |
| | `tasks/logforge/` | The LogForge task: spec, starter code, 33 hidden tests |
| `p2p/` | `p2p.cu` | GPU↔GPU bandwidth and latency: direct P2P vs staged through host RAM |

Run model-written code (battery, long-context and LogForge tests) only inside a sandbox you trust.
