<!-- Autor: Claude -->
# Results

`battery-2026-12-07.jsonl` holds one line per item and engine for the 2026-12-07 battery (`tools/eval/battery`).

| Key | Meaning |
|---|---|
| `tag` | engine + model |
| `id` | item id; the suffix is a Romanian label: logica = logic, atentie = attention, cod = code, greu = hard |
| `kind` | scurt = short, lung = long, greu = hard |
| `ok` | graded correct |
| `got` / `want` | extracted answer / expected answer (for code: hidden tests passed/total) |
| `tokens`, `prompt_tokens`, `ttft`, `s`, `tps` | generated tokens, prompt tokens, time to first token (s), total seconds, generation t/s |
| `finish`, `err` | finish reason, transport error if any |
| `tail` | last characters of the answer, for spot checks |

Summary: Qwen4-35B-A3B 11/11 in 4.4 min, Flash-Next 9/11 in 17.7 min (see `docs/quality.md`).
