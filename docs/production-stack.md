<!-- Autor: Claude -->
# Production stack

One model is served at a time; there is not enough VRAM to keep two Q8 models resident. A launcher script switches models by
stopping one systemd user service and starting another. Every engine is a **frozen binary copy**, so experimental rebuilds can
never change what is served.

```
client (agent / IDE / chat UI / bot)
        │ OpenAI- or Anthropic-compatible HTTP
        ▼
  model service (one at a time)  ──►  engine binary (frozen copy)  ──►  4× P100
        │                                     │
   Strata server (Python)               experts in VRAM / host RAM
   or llama-server / maya-ds4                 │
                                         NVMe model files
```

| Model | Engine binary | Server | Profile (in `configs/`) | Context |
|---|---|---|---|---|
| Qwen4-35B-A3B abliterated Q8 + MTP | `strata-split-4` built from Scream-P100 `q35` + [patch](../patches/scream-qwen4-35b-a3b.patch) | Strata server v0.2.9 (`serve.server --engine strata`) | [`qwen4-opt.json`](../configs/qwen4-opt.json) | 256k default, 1M max |
| Qwen3.8-Flash-Next Q8 + MTP | `strata-split-4` built from Scream-P100 + [patch](../patches/scream-qwen3.8-flash-next.patch) | Strata server v0.2.9, vision via `strata-vision` on CPU | [`flash-opt.json`](../configs/flash-opt.json) | 1M (YaRN ×4) |
| DeepSeek V4.1 Flash 1017 | `maya-ds4` (Project Maya + [patch](../patches/maya-deepseek-v4.1.patch)) | built-in (OpenAI + Anthropic API) | [`deepseek-opt.json`](../configs/deepseek-opt.json) | 1M |
| Inkling 2 Mini Q8 | `ink2_tp4` (Scream-P100 `inkling2` + [patch](../patches/scream-inkling2.patch)) | `engine-inkling2/run.sh` | — | 256k default, 1M max |
| Qwen3.8-27B dense Q8 + MTP | `llama-server` (llama.cpp + [patch](../patches/llama.cpp-p100.patch), NCCL, OpenMP) | built-in | flags below | 256k default, 1M with YaRN |

Qwen 27B flags:

```bash
llama-server -m Qwen3.8-27B-Q8_0.gguf -ngl 99 --jinja -fa on -sm tensor \
  --spec-type draft-mtp --spec-draft-n-max 3 -c 262144 \
  --chat-template-file chat_template.fixed.jinja
# env: CLAUDE_FA_KV_CHUNK=65536
```

The chat template was patched for two cases. Agents put `system`/`developer` messages in the middle of a conversation; the stock
template rejected them with HTTP 500. Clients also send `reasoning_effort` values such as `high`, `max` or `none`, which are now
mapped to the values the template accepts.

## Configuration highlights

### Qwen4 (`qwen4-opt.json`)

- **Drafting:** `--mtp nextn --spec 4 --lookup 15`, plus suffix history `FNX_SFX=1` with a persistent history file.
- **Prefill and expert jobs:** `FNX_PF_SP=1` (prefill split over 4 cards), `FNX_PF_JOBV=6`, `FNX_PF_PASS=4`.
- **Memory:** `FNX_ARENA=1`, checkpoints every 16k tokens, and a 4 GB conversation cache.
- **Experts:** all resident in VRAM (`FNX_EXPERT_RAM_GIB=0`).

### Flash (`flash-opt.json`)

- **Drafting:** MTP from a separate runtime pack with Q4_0 draft experts, `--spec 4 --lookup 15`.
- **Experts:** route profile from this model, prefetch `WANT=2/MIN_T=2`, DMA split, QSA sparse attention, PF_SP.
- **Memory:** arena base pages set to 600 so that 1M context fits.

### DeepSeek (`deepseek-opt.json`)

- **Parallelism:** `--tp 4` with `MAYA_DS4_TP_GGUF_UNEVEN=1`.
- **Drafting:** `--dspark on`.
- **Other options:** `--vision on`, `--layer-split auto`, plus the team-round flags (late partials, attention prefetch, slab 8, W16,
  draft VRAM 80/55/30, lane calibration file).

## Validation of every production change

A regression script hits each served model through every path clients use. That covers plain and streamed chat, tool calls,
`reasoning_effort`, a system message in mid-conversation, image input, and the Anthropic-compatible endpoint. It also checks
access over the VPN, the agent API, and the agent and bot gateways.

At the last validation the results were:

| Model | Checks passed |
|---|---|
| Flash | 17/17 |
| Qwen 27B | 17/17 |
| DeepSeek | 17/17 |
| Inkling | 16/16 |

The script itself is not published because it is tied to private infrastructure.

## Agents using the stack

- **Strata desktop agent.** Local agent with a custom memory tool (an MCP server with BM25 search over notes and chats).
- **Hermes Agent (Nous Research).** CLI plus a chat-bot gateway.
  - Bot commands switch the served model.
  - A `/c` command forwards a message to the research assistant's inbox.
- **Coding CLIs.** They connect through an OpenAI-compatible local provider. Sandboxes need `network_access = true` to reach a
  local endpoint.
- **Image tool.** A CPU-only SDXL-Lightning image generator, exposed as an MCP tool to the agents (separate from the GPUs).
