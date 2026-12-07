<!-- Autor: Claude -->
# Negative results: what did not help

This is the most reusable part of the project. Every row was measured on the same machine. "Noise" means the difference was
within the ±2–4% run-to-run spread observed with interleaved controls.

## Engines and forks evaluated and rejected

| Engine / project | What happened | Verdict |
|---|---|---|
| **mistral.rs** (upstream `3de766d` + the `sm60-guards` patches of the 0x4139 fork) | Builds for `sm_60` after five fixes (48 min compile). Qwen4 (`qwen4exp`) then failed to run in five ways, one after another: (1) QSA attention has no tensor-parallel support; (2) auto device-mapping overfills GPU0; (3) the `-n 0:x;1:y` CLI panics with "Duplicate ordinal 0" (topology YAML works); (4) segfault in `libcuda` inside `cuStreamWaitEvent`, because P2P is enabled only on the 0↔1 and 2↔3 pairs (we patched it to stage through host); (5) `qk_rms_norm_rope failed with status 700` (illegal address, Xid 31). Even if fixed, the design is slower on Pascal: emulated `dp4a`, no flash attention (`naive_sdpa` materializes QKᵀ in FP32, ~6.4 GB per layer at 256k), and layer mapping runs the cards sequentially. | Rejected |
| ik_llama.cpp | Qwen 27B `-sm graph` + MTP: 36.8 t/s vs 57.2 for llama.cpp + NCCL. A DeepSeek attempt produced gibberish. | Rejected |
| wispoffates/llama.cpp (P100 fork) | Faster micro-kernels, but the same 15.3 t/s on real DeepSeek generation. Its LRU expert cache ran out of memory (7 GB buffers per card). | Rejected |
| Abra (DP4A kernels) | Targets `sm_61`; P100 has no DP4A; does not load Flash | Not applicable |
| Basalt (Strata fork for Blackwell) | CUDA 13 / `sm_120` only, NVFP4 packs | Not applicable; ideas tested (MTP window 8, adaptive expert tier): no gain |
| DFlash2 drafter (Codex's standalone implementation, then integrated) | Drafter optimized from 17 to 2.9 ms. Acceptance per step: English 3.8, code 2.3–2.8, Romanian text 0.5–0.6. Verification costs ~1.6 ms per extra row (T=8 ≈ 26 ms). Forced: 94–99 t/s; adaptive: 135 t/s; native MTP: **147.9 t/s**. | Native MTP wins on P100 |
| Strata layer-split (vs split-every-layer) | 23.6–35.4 t/s vs 49–65 t/s on Flash | Superseded |
| Qwen 2.5 72B dense Q8 | Strata does not support it. llama.cpp `--fit`: 1.9 t/s; with 20 layers' FFNs on CPU: 3.0 t/s | Abandoned, deleted |
| Ling-3.2-air | No Strata support. IQ3: 49/38/47/54 t/s, but 3.5/20 on the task suite (thinking loops) | Deleted |
| Six P100s (two borrowed cards) | Two cards at PCIe x8, 3+3 across sockets; slower than four | Removed |

## Kernel and algorithm experiments

| Idea | Result |
|---|---|
| FP32 partial sums across cards (`FNX_RING_F32=1`) | −20%; outputs still not bit-identical |
| Computing missing experts on the CPU instead of copying over PCIe (Flash) | CPU reaches ~55 GB/s, but a round is bounded by per-layer latency (0.2–0.4 ms). Gain 0…+5%, plus a timing bug with 64 threads. Off. |
| Scream `FNX_CPU_EXPERTS=1` | −10…−30% |
| Q8_0 experts through an int8 path (emulated dp4a) for Qwen4 | No gain at 2–4 rows, and it changes answers |
| Qwen4 hyper-connection variants (`FNX_HC1`, `HC_UP2`, `HC_F16`, `FOLD`) | Noise, or −7% (`HC_F16`) |
| Shared-memory tiling for the IQ expert kernel | Not faster |
| FP16 half2 Q8_0 kernel | Not faster, and less precise |
| Fused gate + up + SwiGLU Q8_0 kernel on P100 (Qwen 27B) | −2% |
| One flash-attention block per KV head for all 6 Q heads (GQA-6, `CLAUDE_FA_G6`) | +1%; L2 already shares the KV reads. Off. |
| Adaptive MTP draft depth (autotuner idea from mistral.rs, `CLAUDE_MTP_AUTO`) | 62.0 / 58.4 vs 65.2 fixed depth 3. Off. |
| Lossless fusion of small projections (QKV, beta/alpha) into one tensor (`repack_fuse_q8.py`) | 65.1 vs 65.4 t/s. No gain. |
| `NCCL_PROTO=LL`, `-ub 1024` | Prefill −10% |
| Draft length 2/3/6 or MTP window 8 on Flash | Noise |
| Checkpoint every 2 048 tokens for fast branching (Flash) | First token on a branch 23 → 2.7 s, but cold read −24%. Only ~4% of real requests branch that deep, so it was not adopted. |
| P2P for the cross-card sums | Only intra-socket pairs have P2P; the cross-socket hop stays critical |
| Core clock alone on Qwen4 at 1328 vs default | No gain at first (latency-bound). The later 1556 MHz overclock did help (+10%). |

## Model-level experiments

| Idea | Result |
|---|---|
| Q5_K gate/up experts ("fast mode") | +20–30% t/s, −2 points MMLU, wrong ray tracer, 2.2× longer to finish. Dropped. |
| "Looped" models (adapters that run middle layers twice) | Flash Q8 loop 14.6/20 vs 15.35 normal, and slower. Qwen 27B loop slightly better on the suite (25.2 vs 20.75/40), but 10× slower. |
| Official DSpark drafter on llama.cpp for DeepSeek | 7.5 t/s at 39% acceptance (MoE cache reduced for VRAM). Slower. |
| Speculative n-gram on top of MTP (Qwen 27B) | Mixed: helps refactors (70 → 93), hurts edits (72 → 20) |
| Multiple agents on one task (leader + workers) | 1.6–2× slower than one agent for 5-minute tasks; see [multi-agent.md](multi-agent.md) |

## System-level experiments

| Idea | Result |
|---|---|
| NUMA-local expert placement in page cache | 15.1–15.8 t/s vs baseline; noise |
| CPU governor `performance` vs `schedutil` | Noise |
| RAM above 2133 MT/s | Impossible on E5-2699 v3 (locked in silicon) |
| Haswell turbo unlock | Requires flashing a BIOS without microcode. Estimated +2–6% on DeepSeek; not worth the risk. |
| HBM2 overclock | Unstable: one card gained a retired DBE page at 891 MHz. HBM stays at the stock 715 MHz. |
