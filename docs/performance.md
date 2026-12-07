<!-- Autor: Claude -->
# Performance

All numbers come from 4× Tesla P100-PCIE-16GB. Unless stated otherwise they are generation speed in tokens/second (t/s) for one
request. "Prefill" or "read" is prompt processing in t/s.

The benchmark scripts are in [`tools/bench/`](../tools/bench/):

- **`bench.py`:** four fixed prompts (code, long prompt, free text, edit), greedy, thinking off.
- **`tune.py`:** five 700-token requests (code, text, refactor, reasoning, JSON); reports the mean.
- **`citire.py`:** prompt-read speed at 16k and 64k tokens.
- **`filltest.py`:** fills one conversation step by step up to 1M tokens and measures at each threshold.

Speculative decoding (MTP, DSpark, lookup) is always on unless noted. It is lossless: greedy outputs were compared against runs
without it.

---

## 1. Qwen4-35B-A3B (Q8_0, abliterated, MTP head merged as `blk.40`)

The fastest model on the machine and the daily driver for agentic coding.

### Engine progression (`bench.py`: code / long prompt / text / edit)

| Engine | Code | Long prompt | Text | Edit | Prefill |
|---|---|---|---|---|---|
| llama.cpp a4e5552, `-sm layer`, MTP sidecar | 49 | 43 | 44 | 59 | — |
| llama.cpp, `-sm tensor` + NCCL | 41 | — | — | — | — |
| Strata main, `q4_lite` geometry, MTP spec 3 | 83 | 71 | 75 | 107 | — |
| **Scream-P100 `q35` split engine, 4 cards, all experts in VRAM** | **163.8** | **132.8** | **140.2** | **221.3** | **1 800–2 000** |

### Final production engine (`tune.py`, 5 × 700 tokens)

| Build | Mean | Code | Text | Refactor | Reasoning | JSON |
|---|---|---|---|---|---|---|
| Scream q35 baseline | 147.9 | — | — | — | — | — |
| + Codex/Gemini kernel work (`scream-final`) | 156.1 (1st pass), 184.7 (2nd pass*) | | | | | |
| + suffix lookup `FNX_SFX` (Claude) | 149.6 (1st), **168.9** (repeated work*) | | | refactor 222 vs 178 | | |
| Production, stock clock (1328 MHz) | 165.7–183.0 | 153.9–171.9 | 142.1–151.2 | 205.6–222.3 | 154.1–169.2 | 172.9–200.6 |
| **Production, 1556 MHz overclock** | **201.5** | 172.4 | 161.5 | **268.6** | 205.9 | 199.0 |

\* A second pass over similar work benefits from the global suffix-lookup history: repeated code is predicted for free.

Prompt read (`citire.py`):

| Clock | 16k | 64k |
|---|---|---|
| 1328 MHz | 2 887–2 903 t/s | 2 887–2 927 t/s |
| 1556 MHz | 3 187 t/s | 3 188 t/s |

### Long context (same conversation; `tools/eval/long-context`)

The test hides a bug in a 500k-token code base and requires a fix, then extends the conversation to 1M tokens and asks a second task.
Hidden tests run in a `bwrap` sandbox.

| Step | Read | Write | Result |
|---|---|---|---|
| S1: 500k tokens | 235 s (2 126 t/s) | 160 t/s | correct |
| S2: +509k new tokens (1.009M total) | 348 s (~1 460 t/s) | 108 t/s | logic correct; an import the task forbade made the hidden test fail |

`FNX_PF_SP` (prefill split over 4 cards, ported from Gemini's Flash work) cut a 200k-token read from 82.0 s to 74.0 s.

### Concurrency (Strata server `--batch`)

| Config | 1 stream | 2 streams (each) | 4 streams (each) |
|---|---|---|---|
| `--batch 1` (queued) | 167 | 156 total | 149 total |
| `--batch 4` | 166 | 187 (94) | **219 (55)** |

---

## 2. Qwen3.8-Flash-Next (Q8_0, Huihui abliterated v2)

At 176 GB the model does not fit in 64 GB of VRAM. About 36% of experts live in VRAM; the rest are streamed from host RAM
over PCIe on demand.

### Engine progression (`bench.py`)

| Configuration | Code | Long prompt | Text | Edit | Prefill |
|---|---|---|---|---|---|
| llama.cpp (start) | ~19 | ~19 | ~19 | 21.6 | ~48 |
| Strata, layer split (Codex) | 23.6 | 25.3 | 26.3 | 26.2 | ~260 |
| + our Q8_0 FP32 expert kernel | 30.1 | 32.0 | 35.4 | 33.4 | ~260 |
| **sFNX split engine on 4 cards** (Megla123's P100 port + our 4-card patches) | 49.4 | 41.4 | 45.2 | 62.7 | 468 |
| + `FNX_PREFETCH_WANT=2, MIN_T=2` | | | | 72.3 | |
| + MTP draft layer with Q4_0 experts (from Qwen BF16) | 61.3 | 50.9 | 58.8 | ~72 | |
| + expert route profile from this model | 64.8 | | 60.3 | | |
| + `iommu=pt` | | | | | 480 |
| Scream-P100 (successor engine), same tuning | 65.4 | 51.8 | 59.8 | 75.2 | 480 |

### Gemini's optimization round (`tune.py`; all changes bit-exact)

| Metric | Before | After |
|---|---|---|
| Short writes, mean | 57.8 | **70.5–72.2** (+22–25%) |
| 512k read | 882.5 s (567 t/s) | **389.3 s (1 285 t/s)**, 2.27× |
| 512k write | 47.0 | **62.7** |
| 1M read (+509k new) | 1 028.8 s (495 t/s) | **528.0 s (964 t/s)**, 1.95× |
| 1M write | 37.3 | **49.3** |

During this round Gemini also found an **out-of-bounds read** in the 4-card path of `p100_moe_rows.cuh`:

- With 160 columns per card the row has 5 Q8_0 runs, and the kernel read a sixth run from the neighbouring expert.
- Logits depended on which expert happened to sit in the next VRAM slot (differences of 1.3–6.2 logit units).
- The fix is part of the production patch.

With the overclock and suffix-history drafting, production now runs at **74.0 (stock) → 77.1 t/s (OC)**. Prompt read is 1 325–1 470 t/s at stock and 1 421–1 598 t/s with OC.

### Context fill to 1M (Q8, NUMA on)

| Context | Read (t/s) | Generate (t/s) |
|---|---|---|
| 60k | 606 | 51.5 |
| 263k | 559 | 46.9 |
| 531k | 528 | 44.4 |
| 866k | 484 | 37.6 |
| 934k | 468 | 37.1 |

The code snippet planted at the start was retrieved at 934k. Generation slows with context because, above about 115k tokens, the KV
cache evicts expert slots, so more experts come from RAM.

---

## 3. DeepSeek V4.1 Flash 1017 (ISTA GSQ-RCO IQ2_XXS, 6 shards + Engram)

| Configuration | Code | Long prompt | Text | Edit | Read |
|---|---|---|---|---|---|
| llama.cpp (previous production) | ~14 | ~10 | ~15 | ~14 | ~63 |
| Project Maya `maya-ds4`, layer split | 14.9 | 14.2 | 16.4 | 24.3 | 114 |
| + our Q5_K FP32 GEMV for P100 | 18.1 | 16.7 | 18.9 | 24.2 | 124 |
| `--tp 2` + `MAYA_DS4_TP_GGUF_UNEVEN=1` | 22.1 | 18.9 | 22.7 | 33.7 | 195 |
| `--tp 4` + uneven expert split | 23.8 | 20.3 | 25.0 | 42.2 | 286 |
| `--tp 4` + DSpark drafter | **38.4** | **23.7** | **30.2** | **41.7** | 281 |
| Team round (lane parity, late partials, attention prefetch, slab) | tune 36.9 vs 34.0 (+8%) | | | | 416–478 |
| **+ 1556 MHz overclock** | tune **41.1** (vs 39.4 stock) | | | | 64k: 532 → 590 |

Context sweep (`tp4 + DSpark`, vision on, 1M-token server):

| Context | Code | Essay | Edit | Read new text | First token (edit) | Needle at start |
|---|---|---|---|---|---|---|
| 7k | 36.7 | 24.2 | 40.4 | 334 | 6.0 s | ✓ |
| 125k | 39.5 | 23.8 | 48.7 | ~390 | 6.8 s | ✓ |
| 256k | 37.9 | 23.0 | 47.0 | ~380 | 7.7 s | ✓ |
| 512k | 36.3 | 22.9 | 43.0 | ~310 | 9.3 s | ✓ |
| 1M (1 000 131) | 33.1 | 20.8 | 37.4 | ~196 | 12.4 s | ✓ |

Where the time goes (TP4, ms/token, member 0):

| Stage | ms/token |
|---|---|
| hc + norm | 1.6 |
| q_a/kv/compressor | 1.8 |
| q_b | 2.0 |
| attention core | 5–7 |
| wo_a + wo_b | 2.9 |
| all-reduce | 1.5 |
| **MoE total** | **~24.5** |

MoE costs as much on four cards as on one (~25.7 ms) because of a fixed ~0.6 ms per-layer latency: routing goes through the host, and
then the cards synchronize. DSpark helps precisely because it verifies 5 tokens for the same latency.

---

## 4. Inkling 2 Mini (abliterated; 26.4B looped MoE, layers 6–17 run three times)

| Engine | Read @170k | Code | Edit | Essay | First token (new turn) |
|---|---|---|---|---|---|
| llama.cpp (layer split) | ~75 t/s and falling | — | — | — | — |
| `ink2` NVFP4, 2 cards | 472 | 47.8 | 81.6 | 32.5 | 0.6 s |
| `ink2` NVFP4, two instances on 0,1 + 2,3 (each) | 472 | 47.8 | 81.6 | 32.6 | 0.6 s |
| `ink2` Q8 experts, 2 cards, ⅓ experts in RAM | 244 | 32.1 | 47.9 | 22.9 | 1.5 s |
| Our `ink2_pp4` Q8, 4 cards (2×2 pipeline), checkpoints + DSpark | 849 | 37.5 | 57.6 | 28.2 | 0.6 s |
| **Gemini's `ink2_tp4` Q8 (tensor-parallel, 2-level all-reduce P2P+RAM)** | 667 → **935** (phase 3) | **72.1** | **122.4** | **44.2** | 0.39–0.43 s |

Short prompts (`tune.py`): pp4 68.1 → TP4 **93.4–93.6** → TP4 + OC **103.2–104.2** t/s. At 424k context: 3/3 needles found,
second-turn generation at 35.8 t/s. VRAM at 1M context: 13.3 GiB per card.

---

## 5. Qwen3.8-27B dense (Blackfrost abliterated, Q8_0 + MTP)

`bench.py`, greedy, thinking off, 64k:

| Variant | Code | Long prompt | Text | Edit | Read |
|---|---|---|---|---|---|
| llama.cpp stock `-sm layer` | 10.9 | 10.6 | 10.9 | 10.4 | 100–214 |
| + MTP | 23.6 | 16.5 | 19.7 | 28.0 | 97–209 |
| llama.cpp stock `-sm tensor` | 21.6 | 21.5 | 21.6 | 21.5 | 170–374 |
| ik_llama.cpp `-sm graph` + MTP 3 | 36.8 | 33.7 | 30.6 | 44.2 | 138–284 |
| llama.cpp `-sm tensor` + MTP 3 | 49.1 | 43.5 | 42.8 | 58.1 | 161–354 |
| + NCCL | 57.2 | 51.9 | 48.1 | 68.4 | 190–496 |
| + our `claude_fmv_q8c` Q8_0 kernel | **60.2** | **53.2** | **51.6** | **72.4** | |
| + OpenMP build (`GGML_OPENMP=ON`) | +3% (~64.5 mean) | | | | |

MTP draft depth sweep (final build): 2 → 56.7 · **3 → 65.4** · 4 → 61.5 · 5 → 55.7 · 6 → 55.0 t/s.
Depth 3 is optimal because a 4-token verification is the widest batch our Q8_0 kernel handles on the fast path.

`tune.py`: 59.2 (stock) → **62.4** (OC). Read: 532 → 570 t/s at 16k; 417 → 449 t/s at 64k.

Long context: 125k code/essay/edit 55.5/40.4/62.2; 256k 44.2/32.7/49.5; read 530 t/s at 32k → 169 t/s at 258k.
The model was also run at 1M with YaRN and chunked KV-to-FP16 conversion; see [optimizations.md](optimizations.md#a4-chunked-flash-attention-kv-conversion-claude_fa_kv_chunk).

Two parallel sessions (`-np 2`, NCCL + MTP): 61.0 alone, 39.9 + 32.7 = **59.0 total**. That is better than two separate servers on
the P2P pairs, which only reached 18 + 18 without MTP and ran out of memory with it.

---

## 6. Overclock effect across all models (1328 → 1556 MHz core, HBM unchanged)

| Model | `tune.py` stock → OC | Read 64k stock → OC | Greedy output |
|---|---|---|---|
| Qwen4-35B-A3B | 183.0 → 201.5 (+10%) | 2 887 → 3 188 (+10%) | identical |
| Inkling 2 Mini | 92.0–93.6 → 103.2–104.2 (+11%) | 1 125 → 1 194–1 202 (+6–7%) | identical |
| Flash-Next | 74.0 → 77.1 (+4%) | 1 469 → 1 598 (+9%) | identical |
| Qwen 27B | 59.2 → 62.4 (+5%) | 417 → 449 (+8%) | identical |
| DeepSeek V4.1 | 39.4 → 41.1 (+4%) | 532 → 590 (+11%) | differs (DeepSeek is non-deterministic even at stock: two stock runs also differ) |

No new retired pages or uncorrectable ECC errors appeared during or after the A/B runs.

---

## 7. Cross-engine comparison on the same quality battery (2026-12-07)

| Engine | Qwen4-35B-A3B Q8 | Flash-Next Q8 |
|---|---|---|
| Strata/Scream (production) | **11/11**, 165–189 t/s, 4.4 min total | **9/11**, 62–81 t/s, 17.7 min |
| mistral.rs (upstream + sm_60 guards) | does not run on P100 (see negative results) | not attempted (same architecture) |
