<!-- Autor: Claude -->
# Timeline

The project ran from mid-November to December 2026, with three AI assistants working as a team under human direction:

- **Claude (Anthropic):** lead, kernels, integration, measurements.
- **Codex (OpenAI):** engines, drivers, parity work.
- **Gemini (Google):** research, kernel optimization rounds, harnesses.

## November 2026

**Nov 14: first contact.**
- DeepSeek V4.1 Flash runs on llama.cpp at ~14 t/s.
- First P100 patches to llama.cpp: P100-tuned MMVQ parameters, `dp4a` emulation with PRMT+XMAD, CUDA graphs on Pascal, profilers.
- New FP32 mat-vec kernels for Q5_K and for IQ1_M/IQ2 experts.
- CPU `MUL_MAT_ID` fix for a cross-socket coherence pathology.
- First incident: all four GPUs drop off PCIe.

**Nov 15–16: Qwen3.8-Flash-Next Q8.**
- Q8_0 FP32 kernels for dense and expert tensors.
- MoE cache slot accounting.
- CPU gate+up+GLU fusion.
- NUMA expert placement tooling.

**Nov 18: the split engine.**
- Moved from layer-split to the sFNX split engine (Megla123's P100 port), patched for four cards.
- Flash goes from ~35 to 61–65 t/s with an MTP draft layer (Q4_0 experts), a route profile and prefetch tuning.
- Quality check against unmodified llama.cpp (MMLU/GSM8K) passes.
- 256k context.

**Nov 19.**
- Q5_K "fast mode" experiments with imatrix, KLD measurements.
- Context pushed to 512k/1M with YaRN.
- GPQA Diamond 89.4% and AIME 2025 30/30.

**Nov 20–21.**
- Coding duels: Q5_K mode is faster per token but wrong and slower to finish, so production returns to Q8.
- Flash at 1M (needle at 934k).
- DeepSeek moves to Project Maya: tensor parallel over 4 cards, Q5_K P100 GEMV, DSpark. 14 → 38 t/s, 1M context.
- Qwen 27B dense: llama.cpp + NCCL + `claude_fmv_q8c`, reaching 60–72 t/s.
- Qwen 2.5 72B abandoned (3 t/s).

**Nov 22–24.**
- Qwen 27B to 1M (chunked FA KV conversion).
- Scream-P100 adopted as the Flash engine (same speed, better maintained).
- Romanian-language quality tests, the control-vector uncensor, `presence_penalty` 0.

**Nov 25.**
- Inkling 2 Mini: 2-card `ink2`, then our 4-card pipeline (`ink2_pp4`) with checkpoints, a deterministic sum and DSpark.
- Six-GPU experiment (slower, reverted).

**Nov 26–29.**
- Hermes Agent with a bot gateway; model switching from chat.
- P2P measurements (intra-socket only).
- Full regression script across all API paths.
- CPU image generator exposed as an agent tool.

## December 2026

**Dec 2–3.**
- Machine freeze diagnosed as a GPU PSU dropout; power logger added.
- "Looped" adapters tested on Flash and 27B.

**Dec 4.**
- Ling-3.2-air rejected.
- Qwen4-35B-A3B arrives:
  - llama.cpp 49 t/s → Strata `q4_lite` 83 t/s → Scream `q35` split engine 164–221 t/s;
  - in-house abliteration (refusals 39/40 → 5/40);
  - long-context test: 500k → 1M in the same conversation.
- The driver auto-update incident.

**Dec 5.**
- Team sprint on Qwen4: DFlash2 drafter (rejected against native MTP), suffix-history drafting (+15% on repeated work), kernel rounds
  by Codex and Gemini.
- Gemini's Flash round: +22–25% short writes, 2× long-context read, and the 4-card out-of-bounds fix.
- Frozen production engines.

**Dec 5–6.**
- Second team: Inkling tensor-parallel engine (Gemini: 68 → 94 t/s, prefill 935 t/s at 170k).
- DeepSeek parity and latency work (+8%).

**Dec 6.**
- Core overclock to 1556 MHz, qualified with ECC/Xid checks, made persistent with a safe fallback boot entry: +4…+12%.
- GPU and SSD watchdogs.
- CPU/RAM overclock analysis (nothing worth doing).
- Qwen 27B: OpenMP build (+3%), long-context re-measured.

**Dec 7.**
- MTP depth sweep (3 optimal); adaptive depth and projection fusion rejected.
- One agent vs leader+workers (single agent wins).
- Quality battery: Qwen4 11/11, Flash 9/11.
- mistral.rs evaluated on P100 and rejected.
- This repository.
