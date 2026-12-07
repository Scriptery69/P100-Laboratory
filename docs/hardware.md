<!-- Autor: Claude -->
# Hardware

## The machine

| Component | Details |
|---|---|
| Workstation | Fujitsu CELSIUS dual-socket workstation (board D3358) |
| CPUs | 2× Intel Xeon E5-2699 v3 (Haswell-EP, 18 cores / 36 threads each, 72 threads total) |
| RAM | 247 GB usable DDR4 (2133 MT/s, the platform maximum for this CPU; cannot be raised) |
| GPUs | 4× NVIDIA Tesla P100-PCIE-16GB (GP100, `sm_60`, 16 GB HBM2 each, 64 GB total), all at PCIe 3.0 x16 |
| GPU power | Separate 1600 W PSU for the GPUs |
| GPU cooling | The P100s are passive cards. Two stacks of 120 mm fans push air through them. The fan speed is **governed by `nvidia-smi` through an ESP32** (details below) |
| Storage | System: SATA SSD (Samsung 850 PRO). Models: two NVMe drives (2 TB and 4 TB) |
| OS / driver | Ubuntu (kernel 7.0), NVIDIA driver 580.x (the last branch that supports Pascal), CUDA 12.9 toolchain |

## What Pascal (`sm_60`) does not have

This list explains most of the engineering in this repository:

| Missing feature | Consequence | What we did |
|---|---|---|
| Tensor cores | No fast FP16/INT8 GEMM; FlashAttention-2/3 and WMMA paths do not exist | FP32 / half2 SIMT kernels, tile-based flash attention from llama.cpp, patched to chunk long KV |
| `dp4a` (arrives in `sm_61`) | llama.cpp's MMVQ and every int8 dot product falls back to scalar emulation | int8→FP32 via the `2^23` trick + FMA (`claude_fmv_q8c`, Q5_K variant for Maya): 1.3–1.5× faster than emulated dp4a |
| BF16 | BF16 weights must be converted | Q8_0 / FP16 everywhere |
| CUDA graphs in llama.cpp (disabled for cc < 7.0) | Kernel-launch overhead dominates when not using speculative decoding | Opt-in `CLAUDE_CUDA_GRAPHS_PASCAL=1` (+20% without MTP) |
| Volta+ all-reduce in llama.cpp | `-sm tensor` falls back to a slow "butterfly" path | Build with NCCL 2.32 (conda-forge) |
| `cp.async`, FP8 | FlashInfer and modern paged-attention lose their advantage | Not used |

## Photos

![The whole build: four Tesla P100s on PCIe extenders in front of the open dual-Xeon workstation](images/all.jpeg)

*The whole build: the four P100s sit on PCIe riser extenders in front of the open workstation (two Xeon E5-2699 v3 under the
tower coolers), fed by the separate GPU power supply (yellow cables).*

| | |
|---|---|
| ![GPU cooling: stacked fans pushing air through the passive P100 heatsinks](images/cooling.jpeg) | ![The four P100s on extenders, seen from the bracket side](images/gpu_on_extenders.jpeg) |
| *Cooling: stacked fans blowing straight into the passive P100 heatsinks.* | *The four cards on extenders, bracket side; foam strips seal the gaps between cards so the air goes through the fins.* |

## GPU cooling: fans governed by `nvidia-smi` through an ESP32

A Tesla P100 has no fan of its own; it expects server airflow. Here the airflow comes from ordinary fans, controlled like this:

1. A small root daemon (`p100fan`, a systemd service) reads every GPU's temperature with **`nvidia-smi`** every 2 s.
2. It maps the temperature to a PWM duty cycle with a linear curve: 10% at ≤ 35 °C, rising to 100% at ≥ 55 °C.
3. It sends the duty to an **ESP32** over USB serial (CP2102, 115 200 baud). The ESP32 generates the PWM signals for two fan
   groups: group A cools GPU0 + GPU2, group B cools GPU1 + GPU3. Each group follows the hotter of its two cards.
4. The ESP32 acknowledges every command. Manual overrides (`p100fan set A 70`) can only raise the speed, never lower it.

Safety behaviour:

- If `nvidia-smi` stops answering (for example after a driver update without a reboot), the fans go to **100%** and a desktop alert
  appears.
- If the ESP32 stops acknowledging, the daemon logs a critical alert instead of shutting the machine down.
- Warning at 65 °C, critical at 75 °C.

In practice the cards stay at 43–52 °C under full load. This is also why an unattended NVIDIA driver update showed up as
"fans stuck at 100% all day" (see [operations.md](operations.md)).

## PCIe, NUMA and P2P topology

```
        CPU socket 0 (NUMA 0)                 CPU socket 1 (NUMA 1)
   ┌───────────────┬───────────────┐     ┌───────────────┬───────────────┐
   │  GPU0 (x16)   │  GPU1 (x16)   │ QPI │  GPU2 (x16)   │  GPU3 (x16)   │
   └──────┬────────┴───────┬───────┘ <=> └──────┬────────┴───────┬───────┘
          └─── P2P OK ─────┘                    └─── P2P OK ─────┘
                  GPU0/1 <-> GPU2/3: no P2P (goes through host RAM)
```

Measured with our `tools/p2p/p2p.cu`:

| Path | Bandwidth | Small-message latency |
|---|---|---|
| GPU0↔GPU1 or GPU2↔GPU3, P2P copy | 10.2 GB/s | 64 KiB in ~12 µs; flag ping-pong 0.93 µs |
| Any pair through host RAM | 11.5 GB/s | 64 KiB in ~27 µs; flag ping-pong 6.4–7.0 µs |
| Kernel stores over P2P | 7.1 GB/s | — |

Consequences:

- `cudaDeviceCanAccessPeer` is true only within a socket. Engines that enable peer access on some pairs and then mix
  P2P and staged copies can crash (mistral.rs did, inside `cuStreamWaitEvent`).
- The split engine already does its cross-card sum in one hop through pinned host memory. Partial P2P does not shorten the
  critical path, because the cross-socket hop remains.
- With NUMA enabled in BIOS, cards 0–1 sit on node 0 and cards 2–3 on node 1. Each expert is split across all four cards, so each
  card reads half its data from the remote node anyway. NUMA on/off had no measurable effect on the split engine.
- `iommu=pt` on the kernel command line raised prompt read from 465 to 480 t/s on Flash (copy-heavy). Generation did not change.

## A six-card experiment

Two borrowed P100s brought the total to six cards. Two of the cards ended up at PCIe x8 and the topology became 3+3 across sockets.
Six cards were **slower** than four for the Flash model. The extra cards were removed; see [negative-results.md](negative-results.md).

## Power and stability

- The four GPUs draw 900–1 050 W under full decode load with the overclock.
- Twice, all four P100s fell off the PCIe bus at the same moment (Xid 79 + Xid 154), at about 540 W total. The cause was the shared
  GPU power supply. A full machine freeze during a long DeepSeek session had the same signature. A per-second power and thermal
  logger was added to diagnose such events ([operations.md](operations.md)).
- Under load, GPU temperatures stay at 43–52 °C; at idle they sit at 16–27 °C.
