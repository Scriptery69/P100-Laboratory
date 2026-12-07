<!-- Autor: Claude -->
# Operations: monitoring, incidents, lessons

## Monitoring services

| Service | What it does |
|---|---|
| GPU watchdog ([`paznic-gpu.py`](../tools/monitoring/paznic-gpu.py)) | ECC, retired pages and Xid every 10 s. On an alarm it stops all GPU work, drops to stock clocks and locks the launcher until acknowledged (see [overclocking.md](overclocking.md)). |
| SSD watchdog ([`paznic-ssd.py`](../tools/monitoring/paznic-ssd.py)) | SMART every 10 min on SATA and NVMe. Alarms on SMART failure, critical warning, new media/CRC/reallocated errors, spare drop, wear crossing a new 10% step, or over-temperature. New NVMe error-log entries only produce a warning (often benign). |
| Power and thermal logger ([`power_logger.py`](../tools/monitoring/power_logger.py)) | 1 line per second with `fsync`: per-GPU W, temperature, clocks, utilization, P-state and throttle reasons, CPU temperature, load and free RAM. Kept 14 days. Built to diagnose sudden power losses. |
| Fan controller (`p100fan`) | Reads GPU temperatures with `nvidia-smi` every 2 s and sends the PWM duty to an ESP32 over USB serial (see [hardware.md](hardware.md#gpu-cooling-fans-governed-by-nvidia-smi-through-an-esp32)). If `nvidia-smi` fails, the fans go to 100%. If the ESP32 link is lost, it raises a critical log alert instead of shutting the machine down. |
| Desktop alerts | Persistent notifications with an "I've seen it" button. Also checks every 30 min whether a new NVIDIA driver was installed or is pending. |
| Boot report | Message with the overclock state and kernel/driver mismatch warnings. |

## Incidents and what they taught us

| When | What happened | Root cause | Fix / lesson |
|---|---|---|---|
| Nov 14 and Dec 3 | All four P100s dropped off the PCIe bus at once (Xid 79 + 154) | The shared GPU power supply, at ~540 W | Logged power per second, reduced load spikes. A full reboot is required after such a drop. |
| Dec 2 | Whole machine froze after 55 min of DeepSeek inference; ~330 W at the wall with GPUs dark | Same signature (GPU PSU dropout) | Power logger; kernel lockup → panic → auto-reboot settings prepared; hardware watchdog |
| Dec 4 | Fans stuck at 100% all day | Unattended upgrade replaced the NVIDIA driver; `nvidia-smi` failed with "driver/library mismatch", the fan controller lost temperatures and went to safe maximum | NVIDIA and kernel packages blacklisted from unattended upgrades; desktop alert on driver changes |
| Nov 20 | 39 service restarts in 90 min, production down | Q8 at 1M context ran out of VRAM during warm-up because route counting (~160 MiB per card) was enabled | Route counting off in production; arena base pages tuned (600) |
| Nov 26 | A safety test stopped the production model | The command guard was tested against a real service; the agent framework bypassed the shell wrapper | Test guards only against harmless targets. Command deny-lists in agent frameworks are not a security boundary (the model ran the command through a Python tool instead). |
| Nov 29 | A user's bot session was interrupted | Gateway restarted while the bot was mid-task on a model the user had chosen | Always check for active agent turns and the user's chosen model before restarting or switching |
| Dec 7 | Watchdog alarm, clocks dropped | Xid 31 from a mistral.rs kernel bug (software) | Verified ECC and pages unchanged, re-applied the overclock |

## Disk usage of a full model zoo

| Item | Size |
|---|---|
| DeepSeek V4.1 Flash IQ2_XXS + Engram + vision + DSpark | ~258 GB |
| Flash-Next Q8_0 | 177 GB |
| Qwen4-35B-A3B Q8_0 + MTP (production file) | 57 GB |
| Inkling 2 Mini (Q8 + NVFP4 data) | 77 GB |
| Qwen 27B Q8_0 + mmproj | 30 GB |

What production actually needs is about 550 GB. Loading from SATA instead of NVMe makes cold starts several times slower
(DeepSeek: ~8 min instead of 1–2), but steady-state speed does not change, because Flash streams its experts from RAM, not from disk.

## Working rules that proved their worth

- **Freeze what is served.** Production engines are copies; research happens in separate checkouts and separate ports.
- **Never test a destructive guard on the real thing.**
- **A/B with interleaved controls.** Run-to-run noise is ±2–4%; anything smaller is not a result.
- **Check greedy identity on every kernel change.** Several "faster" kernels were silently changing answers (the int8 expert path, the 4-card out-of-bounds read).
- **Measure time-to-correct-answer, not tokens/second.** See the Q5_K fast mode in [quality.md](quality.md).
