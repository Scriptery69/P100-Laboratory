<!-- Autor: Claude -->
# Overclocking the P100 core

## What was done

- **Core.** All four cards run at **1556 MHz** application clock instead of the stock 1328 MHz boost ceiling.
  - The ceiling lives in the card's vBIOS clock tables.
  - We used tooling that feeds the NVIDIA driver an edited copy of each card's own vBIOS from RAM. The physical ROM is never flashed.
  - The tooling was shared with us privately by its author, so this repository does not include it or a step-by-step recipe.
  - If you want to try something similar, contact the author of Scream-P100.
- **Memory (HBM2).** It stays at stock **715 MHz**.
  - Raising it was unstable on this set of cards: one card got a retired double-bit-error page at 891 MHz.
  - The HBM tooling's author also asked that it not be published.

## Qualification procedure

1. Read each vBIOS from the BAR0 ROM window (read-only) and keep copies.
2. Step the core clock up gradually (1404 → 1556 MHz). At every step, check retired pages (single-bit and double-bit), pending
   retirements, volatile uncorrectable ECC counters and new kernel Xid messages.
3. At the top step, run a 20-minute deterministic burn and compare its output byte for byte with the stock run.
4. Run an A/B on every production model: speed, prompt read, and greedy output identity.

## Results (A/B on five models)

| Model | `tune.py` stock → OC | Prompt read 64k stock → OC | Greedy |
|---|---|---|---|
| Qwen4-35B-A3B | 183.0 → 201.5 (+10%) | 2 887 → 3 188 (+10%) | identical |
| Inkling 2 Mini | 92.0–93.6 → 103.2–104.2 (+11%) | 1 125 → 1 194–1 202 | identical |
| Flash-Next | 74.0 → 77.1 (+4%) | 1 469 → 1 598 (+9%) | identical |
| Qwen 27B | 59.2 → 62.4 (+5%) | 417 → 449 (+8%) | identical |
| DeepSeek V4.1 | 39.4 → 41.1 (+4%) | 532 → 590 (+11%) | non-deterministic at stock too |

Models that are latency- or host-bound (Flash with RAM-streamed experts, DeepSeek with host routing) gain the least. Models that live
entirely in VRAM (Qwen4, Inkling) gain the most.

## Safety net: the GPU watchdog

[`tools/monitoring/paznic-gpu.py`](../tools/monitoring/paznic-gpu.py) ("paznic" means "watchman") runs as a user service and polls
every 10 s:

- **Alarm conditions:** a new retired page, a pending retirement, a new uncorrectable ECC error, or a new Xid in the kernel log
  (read through `journalctl -k`; no root needed).
- **Alarm actions:**
  1. Stop every GPU compute service and CUDA process.
  2. Drop the clocks to stock (`nvidia-smi -ac 715,1328`).
  3. Raise a persistent desktop notification and send a message.
  4. Create a lock file that makes the model launcher refuse to start anything until a human acknowledges the alarm.
- **Warnings only (message, no shutdown):** new corrected ECC errors, or a temperature above 85 °C.
- **Logging:** one status line per minute (temperature and power per card).

After acknowledgement, the clocks stay at stock until the overclock service is restarted on purpose.

**A real trigger:**

- During the mistral.rs evaluation, a software bug made a CUDA kernel read an illegal address. The card reported Xid 31 (MMU fault).
- The watchdog did exactly what it was designed for: it stopped everything and dropped the clocks.
- Retired pages and ECC counters were unchanged, which confirmed the fault was software. The overclock was then restored.

## Persistence

- **Boot entry.** A dedicated boot entry loads the patched driver modules from its own initramfs. The default initramfs and the stock
  driver remain untouched as a fallback.
- **Kernel or driver updates.** The entry only appears when its kernel, initramfs and modules match the installed driver version. A
  kernel update therefore falls back to stock clocks instead of failing to boot.
- **Clocks.** A small service sets 715/1556 MHz when the patched driver is active, and 715/1328 MHz otherwise.
- **Boot report.** A message is sent at every boot with the overclock state and a warning if a new kernel needs the modules rebuilt.

## Things that do not work on this platform

| Idea | Why not |
|---|---|
| RAM above 2133 MT/s | Locked in the E5-2699 v3 silicon; raising BCLK risks PCIe, NVMe and GPU stability |
| Haswell all-core turbo unlock | Needs a BIOS flashed without microcode updates; estimated +2–6% on DeepSeek only |
| Governor `performance` | Same speed as `schedutil` within noise |
