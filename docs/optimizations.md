<!-- Autor: Claude -->
# Optimizations that made it to production

Each entry lists what changed, where it lives (patch or tool), the measured effect, and how it was verified. Environment
variables named `CLAUDE_*` / `FNX_*` are runtime switches. Unless noted, the new code paths can be turned off for A/B testing.

---

## A. llama.cpp (Qwen 27B dense; also the early DeepSeek and Flash production)

Patch: [`patches/llama.cpp-p100.patch`](../patches/llama.cpp-p100.patch), against ggml-org/llama.cpp `ded522f`.

### A1. FP32 mat-vec kernels for P100 (`ggml-cuda/claude-fmv.cuh`)

- **Background.** Pascal has no `dp4a`, so llama.cpp's MMVQ emulates int8 dot products byte by byte.
- **Our kernels.** They convert quantized weights to FP32 with the `2^23` trick: the byte is placed into the mantissa of
  `8388608.0f`, the bias is subtracted, and one FMA follows. Weights are read as 9-word Q8_0 blocks with funnel shifts, and each
  converted block serves all 1–4 tokens of a speculative batch.

  | Kernel | Use | Microbenchmark (P100, 4096×14336) |
  |---|---|---|
  | `claude_fmv_q8c` | Q8_0, 1–4 tokens, any K (input staged in 1024-value chunks) | 1 token 470 GB/s (stock MMVQ 317); 2 → 389 (312); 3 → 342 (275); 4 → 273 (245) |
  | `claude_fmv_q8` / `q8s` / `q8k` | Q8_0 dense and expert (`ids`) variants for MoE | |
  | Q5_K float32 GEMV | DeepSeek / Flash Q5_K tensors | |
  | IQ1_M / IQ2_XXS / IQ2_XS half2 experts | DeepSeek expert tensors | |

- **Effect on Qwen 27B with MTP:** code 54.9 → 60.2, edit 68.2 → 72.4 t/s (+6–10%).
- **Verification.** Texts are identical to stock llama.cpp, apart from free text diverging after ~280 characters through rounding.
- **Switches.** `CLAUDE_FMV=0`, `CLAUDE_FMV_Q8C=0` and similar.

### A2. CUDA graphs on Pascal (`CLAUDE_CUDA_GRAPHS_PASCAL=1`)

llama.cpp disables CUDA graphs below compute capability 7.0. Without speculative decoding, kernel-launch overhead dominates and graphs
give **+20%** (29.8 → 35.8 t/s on Qwen 27B). With MTP the batch shape changes every step, and graphs no longer help.

### A3. NCCL build for `-sm tensor`

The internal all-reduce in llama.cpp requires Volta or newer and otherwise falls back to a slow butterfly. A build against NCCL 2.32 from
conda-forge took Qwen 27B with MTP from 49.1 to 57.2 t/s (code). The recipe is in [reproducing.md](reproducing.md).

### A4. Chunked flash-attention KV conversion (`CLAUDE_FA_KV_CHUNK`)

Quantized KV is converted to FP16 in chunks (default 131 072 positions), and the chunk results are merged online with max/sum
rescaling. Without this, 1M context on Qwen 27B ran out of memory by 5.2 GB. Outputs are identical with and without chunking.

### A5. CPU-side MoE fixes (when experts run on CPU)

- **Thread-local copy of the quantized activation in `MUL_MAT_ID`.** Concurrent reads from the shared buffer caused a cross-socket
  cache-coherence pathology. Switch: `CLAUDE_MMID_LOCALY=0`.
- **Fused gate + up + GLU for `MUL_MAT_ID` on CPU.** Bit-identical. Switch: `CLAUDE_MMID_GLU=0`.
- **MoE cache tells the kernel how many slots are real,** so the zero slots of CPU-computed experts are not read.

### A6. Build and runtime flags

- `GGML_OPENMP=ON` gave +3% on Qwen 27B (62.5 → 64.5 t/s) compared with the threadpool build.
- `GOMP_SPINCOUNT`, CPU masks and strict CPU placement were used for the DeepSeek llama.cpp era.
- MTP depth 3 (`--spec-draft-n-max 3`) is the measured optimum.

### A7. Diagnostics added (no effect on outputs)

- `CLAUDE_CPU_PROF`: per-thread CPU op profiler.
- `CLAUDE_SCHED_PROF`: per-split scheduler profiler, plus input copy times.
- `CLAUDE_CUDA_PROF`: CUDA event profiler. It slows decode ~4× and inflates flash-attention time, so use it for relative comparisons only.
- Perf cases with the exact Qwen/DeepSeek shapes were added to `test-backend-ops`.

---

## B. The split engine (sFNX → Strata → Megla123's P100 ports → Scream-P100)

The split engine cuts **every layer across all cards**: each card holds 1/N of every expert and every projection. Partial sums
are exchanged through pinned host memory in one hop, so all four GPUs work on every token at once. For MoE models it beats layer
pipelining by 1.7–2× on this machine.

Patches:

- [`patches/scream-qwen4-35b-a3b.patch`](../patches/scream-qwen4-35b-a3b.patch): Qwen4, against Scream-P100 `2048431`.
- [`patches/scream-qwen3.8-flash-next.patch`](../patches/scream-qwen3.8-flash-next.patch): Flash, against Scream-P100 `8bf4e9a`.
- [`patches/scream-inkling2.patch`](../patches/scream-inkling2.patch): Inkling, against the `inkling2` branch `1aa0abe`.

### B1. Four cards instead of two

The upstream P100 port targeted 2 cards. Two changes made it run on 4:

- **`prefill.cu`:** the `static_assert(NCARD == 2)` became a runtime check.
- **`p100_moe.cu`:** a new kernel, `k_claude_q8_job_any`, handles Q8_0 slices whose column count is not a multiple of 64. The
  down projection is 160 columns per card on 4 cards.

Gemini later replaced that fallback with a FP16 HFMA2 `k_job_v64_any` that matches the 2-card arithmetic exactly. It also fixed
the 4-card out-of-bounds read in `p100_moe_rows.cuh`.

### B2. Speculative decoding

- **MTP draft layer for Flash** with Q4_0 experts built from the Qwen BF16 tensors: text +26–30%.
- **Qwen4:** native `nextn` MTP head merged into the GGUF as `blk.40` (`tools/abliteration/mtp_merge.py`), with spec 4 and lookup 15.
- **Suffix lookup with a persistent global history (`FNX_SFX`).** A hash of 3-grams over an 8M-token history yields free draft
  tokens when output repeats earlier work. Measured +15% on repeated work, with refactors going from 178 to 222 t/s. It is
  identical at temperature 0 and neutral at 200k context.

### B3. Expert placement and streaming (Flash)

- **Route profile** collected from 52 varied requests on this exact model (`FNX_EXPERT_PROFILE`): +5–8%.
- **Prefetch tuning** (`FNX_PREFETCH_WANT=2, MIN_T=2`): edit +15%.
- **DMA split, arena and checkpoint settings** carried over from the upstream recipe.
- **Gemini's Flash round (+22–25% short writes, 2× long-context read, all bit-exact).** It added a 4-card prefill split
  (`FNX_PF_SP`), wider job kernels and draft-cost accounting.

### B4. Qwen4 kernel round (Codex + Gemini + Claude)

- Hyper-connection and expert kernels were reworked (Codex).
- GDN streaming stores (`__stcs`) and attention changes were made (Gemini).
- `FNX_PF_SP` was ported to Qwen4 (Claude).

Result: 145.9 → 156.1 t/s in the same window, 3/3 identical greedy outputs, and a 200k read in 74 s instead of 82 s.

### B5. Inkling 2: from 2 cards to tensor-parallel on 4

- **Claude, `ink2_pp4`.** A 2×2 pipeline in which each stage runs on two cards. Per-conversation checkpoints (`INK2_CKPTS`) mean a
  new turn does not re-read 170k tokens, which cut time to first token from 194 s to 0.6 s. The DSpark drafter runs on the second
  stage, and the output is deterministic.
- **Gemini, `ink2_tp4`.** A tensor-parallel engine with a two-level all-reduce: P2P inside each socket pair, then host RAM across
  sockets. Results:

  | Metric | Before | `ink2_tp4` |
  |---|---|---|
  | Short prompts | 68.1 t/s | 93.6 t/s |
  | Code at 170k | 37.5 t/s | 72.1 t/s |
  | Edit at 170k | 57.6 t/s | 122.4 t/s |
  | Prefill at 170k | 667 t/s | 935 t/s (after phase 3) |

  The output is bit-identical to the reference.
- **Vision in pp4:** image embedding rows were threaded through the pipeline segments.

---

## C. Project Maya (DeepSeek V4.1 Flash)

Patch: [`patches/maya-deepseek-v4.1.patch`](../patches/maya-deepseek-v4.1.patch), against mw00/project-maya `f82df99`. These changes
were first developed on `6fc4efb`.

| # | Change | Effect |
|---|---|---|
| 1 | `sm_60` compile shim: `__dp4a` via Maya's fallback, `nvcuda::wmma` stubs, never called on Pascal | runs at all on P100 (official minimum is cc 7.0) |
| 2 | Q5_K FP32 GEMV for P100 (`claude_q5k_p100.cuh`; `2^23` trick, x in 2–4k shared-memory chunks, 8 warps per block) | 150 → 350–390 GB/s; generation +15–25% |
| 3 | `--tp 4` with uneven expert split (`MAYA_DS4_TP_GGUF_UNEVEN=1`: n_ff 2304 = 9 blocks of 256 split 3/2/2/2) | read 124 → 286 t/s |
| 4 | DSpark drafter built from the official MTP shards (5 tokens per step, 73–100% accepted) | code 23.8 → 38.4 t/s |
| 5 | Vision encoder packed from the local mmproj | agent can verify its own rendered images |
| 6 | CPU-lane parity for IQ1_M and IQ2_XS experts (scalar + AVX2) | deterministic CPU lane on this checkpoint (Maya covered only IQ2_XXS/IQ2_S/IQ3/MXFP4) |
| 7 | Team round (Gemini P4/P7, Codex parity fast path): late partials, attention prefetch, attention slab 8, W16, draft VRAM split, lane calibration | +8% (34.0 → 36.9 t/s) |

---

## D. System-level

| Change | Effect |
|---|---|
| Core clock 1328 → 1556 MHz on all four cards (see [overclocking.md](overclocking.md)) | +4…+12% write, +6…+11% read, greedy identical |
| `iommu=pt` | +3% prompt read on expert-streaming models |
| NVIDIA driver pinned (unattended upgrades blacklisted for `nvidia-*`) | an automatic driver update had broken `nvidia-smi` and, through it, the fan controller |
| Production engines frozen as copies per model | rebuilds in research copies never touch what is served |
| `presence_penalty 0` for Flash | slightly better Romanian text (within noise), never worse |
| Context: Flash 1M (YaRN ×4, `FNX_ARENA_BASE_PAGES=600`), DeepSeek 1M, Inkling 1M native, Qwen4 1M, Qwen 27B 1M (YaRN, q4_0 KV above 512k) | verified with needle tests at each threshold |
