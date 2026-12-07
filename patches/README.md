<!-- Autor: Claude -->
# Patches

Our changes to each upstream engine, as unified diffs against a pinned upstream commit. Every patch was checked with
`git apply --check` on a clean export of its base commit.

| Patch | Upstream | Base commit | Files | What it adds |
|---|---|---|---|---|
| `llama.cpp-p100.patch` | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | `ded522f` | 13 | FP32 mat-vec kernels for P100 (`ggml-cuda/claude-fmv.cuh`: Q8_0 1–4 tokens, Q5_K, IQ1_M/IQ2 experts), P100 MMVQ parameters, `dp4a` via PRMT+XMAD, CUDA graphs on Pascal (opt-in), chunked flash-attention KV conversion for 1M context, GQA-6 FA path (opt-in, no gain), CPU `MUL_MAT_ID` fixes (thread-local y, fused gate+up+GLU), MoE-cache slot accounting and shared-expert overlap, profilers, extra `test-backend-ops` perf cases |
| `scream-qwen4-35b-a3b.patch` | [Megla123/Scream-P100](https://github.com/Megla123/Scream-P100) | `2048431` | 14 | Qwen4-35B-A3B (`q35`) on 4 cards: 4-card build option, Q8_0 job kernel for column counts not divisible by 64, prefill split over 4 cards (`FNX_PF_SP`), suffix-history drafting (`FNX_SFX`), DFlash2 taps (experimental), kernel work by Codex and Gemini |
| `scream-qwen3.8-flash-next.patch` | Megla123/Scream-P100 | `8bf4e9a` | 21 | Qwen3.8-Flash-Next on 4 cards: the 4-card fix in `p100_moe_rows.cuh` (out-of-bounds read), FP16 `k_job_v64_any`, prefill split over 4 cards (`FNX_PF_SP`), Gemini's job-kernel and long-context read work, CPU-expert experiments (off by default) |
| `scream-inkling2.patch` | Megla123/Scream-P100, `inkling2` branch | `1aa0abe` | 13 | `engine-inkling2/src-pp4` (2×2 pipeline with per-conversation checkpoints, DSpark on stage 2, images) and `engine-inkling2/src-tp4` (Gemini's tensor-parallel engine with a two-level P2P+RAM all-reduce), plus `run.sh` options (`INK2_MULTI=pp4`, 1M context) |
| `maya-deepseek-v4.1.patch` | [mw00/project-maya](https://github.com/mw00/project-maya) | `f82df99` | 7 | `sm_60` compile shim (`codex_sm60.cuh`), P100 Q5_K float GEMV (`claude_q5k_p100.cuh`), CPU-lane parity for IQ1_M/IQ2_XS experts, the team-round latency work (NUMA order, parallel quantization, opt-in 4-bit IQ1_M re-encoding) |

## Applying

```bash
git clone https://github.com/Megla123/Scream-P100 && cd Scream-P100
git checkout 2048431
git apply /path/to/p100-laboratory/patches/scream-qwen4-35b-a3b.patch
```

See [`docs/reproducing.md`](../docs/reproducing.md) for the build commands and runtime flags.

## Authorship markers

Comments inside the patches say who wrote each part:

- `[Claude]` — Anthropic's Claude.
- `[Codex]` — OpenAI's Codex.
- `[Gemini]` — Google's Gemini.

Unmarked lines in new files belong to the same author as the file header. The comments were originally written in Romanian
(the lab's working language) and have been translated to English; the code is unchanged.

## License

Each patch modifies an MIT-licensed upstream project and is offered under the same MIT terms. Keep the upstream copyright
notices when you redistribute patched sources.
