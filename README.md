<!-- Autor: Claude -->
# P100 Laboratory

[![Buy Me A Coffee](https://img.shields.io/badge/Buy%20me%20a%20coffee-support-FFDD00?logo=buymeacoffee&logoColor=black)](https://buymeacoffee.com/scriptery)

> If this work saved you time or money, you can support it with a coffee: **https://buymeacoffee.com/scriptery**

**Running modern large language models (MoE models with up to ~240 GB of weights, up to 1M tokens of context) on four 2016-era NVIDIA Tesla P100 cards.**

P100 Laboratory is a one-workstation research log. It covers what it takes to make 2025–2026 frontier-class open models run *fast*
and *correctly* on Pascal (`sm_60`) GPUs, hardware that every modern inference engine has quietly dropped. P100s have no
tensor cores, no `dp4a`, no BF16, no FP8 and no FlashAttention-2. They also have only partial P2P between the cards, over a
dual-socket Haswell-EP host.

The repository contains:

- the **results** (speed, long context, quality, real agentic tasks);
- the **patches** we wrote on top of the open-source engines (llama.cpp, the Strata/sFNX split engine via Scream-P100, Project Maya);
- the **tools** (benchmarks, evaluation batteries, hidden tests, watchdogs, multi-agent harness);
- a detailed write-up of **every experiment that failed**, which is usually the most useful part for anyone with the same hardware.

Model weights, binaries, logs and anything machine-specific are **not** included.

![The P100 Laboratory machine: four Tesla P100s on PCIe extenders in front of a dual-Xeon workstation](docs/images/all.jpeg)

*The machine: 4× Tesla P100 16 GB on PCIe extenders, 2× Xeon E5-2699 v3, 247 GB RAM, and a separate GPU power supply. The fans
are governed by `nvidia-smi` through an ESP32. More photos and details are in [docs/hardware.md](docs/hardware.md).*

---

## Headline results (December 2026)

Production configuration: **4× Tesla P100-PCIE-16GB**, core clock 1556 MHz (stock 1328), HBM2 at stock 715 MHz.
Every model is Q8_0 or the model's native low-bit release, with greedy output verified identical to the reference engine
wherever the engine is deterministic.

| Model (weights) | Size / type | Engine | Decode, short prompts | Prompt read (prefill) | Max context tested |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B** abliterated, Q8_0 + MTP | 35B MoE, 3B active; 57 GB | Scream-P100 (split engine), 4 cards | **~183 t/s** mean, **201 t/s** with OC (refactor 269 t/s) | **~2 900–3 190 t/s** | 1M (same conversation, verified) |
| **Qwen3.8-Flash-Next** (Huihui abliterated v2), Q8_0 + MTP | large MoE; 176 GB of GGUF | Scream-P100, 4 cards, experts streamed from RAM | **74–77 t/s** | 1 300–1 600 t/s | 1M (needle found at 934k) |
| **DeepSeek V4.1 Flash 1017**, ISTA GSQ-RCO IQ2_XXS + DSpark | MoE, 384 experts (6+1 active); ~240 GB on disk | Project Maya `maya-ds4`, TP4 | **37–41 t/s** | 470–590 t/s | 1M (needle found at 1 000 131) |
| **Inkling 2 Mini** abliterated, Q8_0 experts + DSpark | 26.4B looped MoE; 28 GB | Scream-P100 `inkling2` branch, our TP4 engine | **93–104 t/s** | 935 t/s at 170k | 1M |
| **Qwen3.8-27B** dense (Blackfrost abliterated), Q8_0 + MTP | 27B dense; 29 GB | llama.cpp + our P100 kernels + NCCL, `-sm tensor` | **59–65 t/s** | 530 t/s (32k) → 169 t/s (258k) | 1M (YaRN) |

Where we started on the same hardware with stock engines:

| Model | Stock engine on 4× P100 | Now | Speed-up |
|---|---|---|---|
| Qwen4-35B-A3B Q8 | llama.cpp: 49/43/44/59 t/s | 164–269 t/s | **~3.5–4.5×** |
| Qwen3.8-Flash-Next Q8 | llama.cpp: ~19 t/s, prefill ~48 t/s | 74–77 t/s, prefill ~1 500 t/s | **~4×** decode, **~30×** prefill |
| DeepSeek V4.1 Flash | llama.cpp: ~14 t/s, prefill ~63 t/s | 37–41 t/s, prefill ~550 t/s | **~2.7×** decode, **~9×** prefill |
| Qwen3.8-27B dense Q8 | llama.cpp `-sm layer`: 10.9 t/s | 59–65 t/s | **~5.5×** |

Quality checks (details in [docs/quality.md](docs/quality.md)):

- **Qwen3.8-Flash-Next** on this stack scored **AIME 2025: 30/30**, **GPQA Diamond: 89.4%** (BF16 reference: 100 / 91.9). MMLU and GSM8K match an unmodified llama.cpp reference within noise.
- **Latest battery (2026-12-07):** 11 auto-graded items covering logic, traps, combinatorics, 8k/24k/48k-token attention, two AIME problems and two coding tasks with hidden tests.
  - Qwen4-35B-A3B: **11/11** in 4.4 minutes.
  - Flash-Next: **9/11** in 17.7 minutes.

---

## What is in this repository

| Path | Contents |
|---|---|
| [`docs/hardware.md`](docs/hardware.md) | The machine, PCIe/NUMA/P2P topology, power, cooling, what Pascal lacks |
| [`docs/production-stack.md`](docs/production-stack.md) | Which engine serves which model, configuration, how requests flow |
| [`docs/performance.md`](docs/performance.md) | All speed measurements: per model, per engine, per context length, concurrency |
| [`docs/quality.md`](docs/quality.md) | Accuracy: MMLU/GSM8K, GPQA/AIME, the reasoning battery, real-task tests, coding duels |
| [`docs/optimizations.md`](docs/optimizations.md) | Every optimization that made it to production, with measured effect |
| [`docs/negative-results.md`](docs/negative-results.md) | Everything we tried that did not help (and why) |
| [`docs/overclocking.md`](docs/overclocking.md) | Core-clock overclock results and the safety watchdog |
| [`docs/multi-agent.md`](docs/multi-agent.md) | One agent vs leader + workers on the same 4 GPUs |
| [`docs/operations.md`](docs/operations.md) | Watchdogs, incidents, failure modes, lessons learned |
| [`docs/reproducing.md`](docs/reproducing.md) | Toolchain and build recipes for `sm_60` |
| [`docs/timeline.md`](docs/timeline.md) | Project progress, day by day |
| [`patches/`](patches/) | Our changes against each upstream engine, as unified diffs (see [`patches/README.md`](patches/README.md)) |
| [`tools/`](tools/) | Benchmarks, evaluation batteries with hidden tests, monitoring, multi-agent harness, model surgery scripts |
| [`configs/`](configs/) | The production engine profiles (paths replaced with placeholders) |
| [`results/`](results/) | Raw per-item results of the latest battery |
| [`CREDITS.md`](CREDITS.md) | Every project, model and dataset we used, and exactly what we took from each |

## Key lessons in one screen

1. **On P100, latency beats bandwidth.** Most decode steps are bounded by per-layer synchronization and kernel-launch latency, not by
   HBM2. Kernels that hit 470 GB/s in microbenchmarks rarely translate 1:1. Multi-token prediction (MTP, DSpark) amortizes that
   latency and was the single largest speed-up on every model.
2. **Split every layer across all four cards** (sFNX/Strata split engine): it beats layer-pipelining by 1.7–2× for MoE models.
3. **There is no native `dp4a` on `sm_60`.** Converting int8 to float with the `2^23` magic-number trick and running FP32 FMAs
   beats emulated `dp4a` by 1.3–1.5× on Q8_0/Q5_K mat-vec.
4. **P2P works only inside a CPU socket** (GPU0↔GPU1, GPU2↔GPU3). Cross-socket traffic goes through host RAM. Engines that assume
   uniform peer access crash or hang.
5. **Quantizing harder is a false economy.** Q5_K experts were 20–30% faster per token, but they generated 3.4× more tokens and
   produced a wrong solution on a real agent task. Production stays Q8.
6. **Measure end-to-end on real tasks.** Several "wins" in tokens/second turned out to be losses in time-to-correct-answer.

## Status

The project is active. The production stack is stable, and the engines are pinned as frozen binaries per model.
Evaluated and rejected engines include mistral.rs, ik_llama.cpp, several llama.cpp P100 forks and the DFlash2 drafter;
see [docs/negative-results.md](docs/negative-results.md).

## License and disclaimer

Our own code (tools, scripts, the new files in the patches) is released under the MIT License ([LICENSE](LICENSE)). Each patch
modifies an upstream project and remains subject to that project's license; all upstreams used here are MIT. See [CREDITS.md](CREDITS.md).

Overclocking and running hardware outside vendor specifications can damage hardware and corrupt results. The clock-unlock
tooling we used was shared privately by its author and is **not** included or described step by step here.

**Support:** [Buy me a coffee](https://buymeacoffee.com/scriptery) ☕
