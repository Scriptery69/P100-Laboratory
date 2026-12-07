<!-- Autor: Claude -->
# Quality and correctness

Speed is worthless if the answers get worse. Every optimization in this project went through one or more of the following checks:

1. **Greedy identity.** The same prompts at temperature 0 must produce byte-identical text before and after the change. This works
   wherever the engine is deterministic. Exceptions are documented, for example multi-card FP16 partial sums whose rounding depends on
   how many tokens fall into a verification window.
2. **Logit identity** (`first-logits max_diff = 0`) for kernel changes in the split engine.
3. **Benchmarks against an unmodified reference engine.**
4. **Real tasks with hidden tests.**

---

## 1. MMLU-300 + GSM8K-60 vs unmodified llama.cpp (Flash-Next Q8)

`tools/quality/quality.py`: greedy, thinking off, answer letter in 4 tokens.

| | MMLU 300 | GSM8K 60 | Time |
|---|---|---|---|
| Production (4-card split + MTP) | 82.3% | 98.3% | 1 211 s |
| llama.cpp upstream ded522f, unmodified, layer split, no draft | 84.3% | 98.3% | 3 945 s |

- 282/300 MMLU answers were identical, and all 60 GSM8K answers were identical.
- Five of the 18 MMLU differences are formatting: production started an explanation instead of a letter within the 4-token limit.
- On the 293 questions where both engines answered with a letter, accuracy was 84.3% vs 85.3% (McNemar p≈0.2, noise).

### Q5_K experts (a "fast mode" we evaluated and dropped)

| Variant | MMLU | GSM8K | KLD vs Q8 (wikitext-2) | Same top-1 |
|---|---|---|---|---|
| Q8_0 (production) | 82.3 | 98.3 | — | — |
| gate/up experts → Q5_K | 80.3 | 98.3 | 0.0282 | — |
| gate/up → Q5_K with imatrix | 79.3 | 98.3 | 0.0273 | 94.9% |
| Reference: Unsloth Q8_0 vs BF16 | | | 0.0266 | |

The fast mode was faster per token, but on a real agent task it lost badly (section 5), so production remained Q8.

## 2. GPQA Diamond and AIME 2025 (Flash-Next, thinking on)

`tools/eval/intel.py`: server-default sampling, one attempt per question, 0 truncations, 0 errors, ~11.5 hours.

| Benchmark | This stack (Q5_K fast mode at the time) | Same model, BF16 (ISTA-DASLab reference) | Qwen model card |
|---|---|---|---|
| **AIME 2025** | **30/30 (100%)** | 100 | — |
| **GPQA Diamond** | **177/198 (89.4% ± 4.3)** | 91.92 | 91.7 |

The datasets are not redistributed. GPQA asks not to publish its questions; get them from the original sources.

YaRN context extension did not hurt short-context quality. MMLU/GSM8K: no YaRN 79.3/98.3, YaRN ×2 (512k) 80.3/98.3, YaRN ×4 (1M)
81.3/98.3. These differences are within noise.

## 3. Reasoning and attention battery (2026-12-07)

`tools/eval/battery/` contains 11 items. Every answer is verified by brute force, and the coding tasks have hidden tests that were
themselves validated against reference solutions. Thinking was on, temperature 0.6.

| Item | What it tests | Qwen4-35B-A3B | Flash-Next |
|---|---|---|---|
| L1 knights & knaves (5 people) | propositional logic | ✅ | ✅ |
| L2 Monty Hall, host does **not** know | reading the trap correctly (answer 1/2) | ✅ | ✅ |
| L3 strings without `AA`/`BC` | combinatorics / DP | ✅ | ✅ |
| L4 seating with 7 clues | constraint solving | ✅ | ✅ |
| A1 registry, 8k tokens | 2-hop lookup + counting | ✅ | ✅ |
| A2 registry, 24k tokens | 2-hop lookup + counting | ✅ | ✅ |
| C1 `parse_duration` (26 hidden tests) | careful spec following | ✅ 26/26 | ❌ repetition loop ("999…") until token limit |
| C2 expression evaluator, no `eval` (38 hidden tests) | longer program, precedence, errors | ✅ 38/38 | ✅ 38/38 |
| H1 AIME 2025 II-6 | competition math | ✅ | ✅ |
| H2 AIME 2025 I-5 | competition math | ✅ | ✅ |
| H3 registry, 48k tokens, 3-hop chain + 2 counts | long-range attention | ✅ | ❌ (chain right, counts wrong) |
| **Total** | | **11/11** | **9/11** |
| Time / speed | | 4.4 min, 165–189 t/s | 17.7 min, 62–81 t/s |

Raw results are in `results/battery-2026-12-07.jsonl`.

## 4. Real-task suites

### "Production-like" suite: 20 tasks (code with hidden tests plus agentic and analysis tasks), thinking on, up to 20k tokens

| Model / engine | Score | Speed | Wall time |
|---|---|---|---|
| Flash-Next Q8 (split engine) | **15.35/20** | 54.5 t/s | 81 min |
| Flash-Next Q8 + "looped" adapter (T=2) | 14.60/20 | 39.9 t/s | 100 min |
| Qwen4-35B-A3B original Q8 (llama.cpp) | 15.00/20 | 36.6 t/s | 86 min |
| Qwen4-35B-A3B abliterated Q8 (llama.cpp) | 13.00/20 | 38.9 t/s | 79 min |
| Qwen 27B dense, 2 passes | 20.75/40 (18 truncations) | ~44 t/s | 108 + 106 min |
| Qwen 27B "looped" T=2, 2 passes | 25.20/40 | ~4.4 t/s per request | 485 + 486 min |
| Ling-3.2-air IQ3 | 3.50/20 (thinking loops to 20k) | | |

### Real context test at 144k–170k (source code as history, then code / edit / Romanian essay)

| Engine | Context read | Code | Edit | Essay | First token on branch |
|---|---|---|---|---|---|
| Flash Q8, production | 597 t/s | 52.5 | 60.1 | 46.6 | 23 s |
| Inkling `ink2` | 472 t/s | 47.8 | 81.6 | 32.5 | 0.6 s |
| Inkling TP4 (final) | 667 t/s | 72.1 | 122.4 | 44.2 | 0.4 s |

Every edit was correct: the whole function was returned together with its check. Essays contained 0 CJK characters, and unknown-word
rates were 3–5 per 1 000 words, mostly technical terms.

## 5. Coding duels (ray tracer task, agent harness)

The task: a Python stdlib ray tracer with a mirror sphere, refraction with Fresnel, soft shadows, determinism and a self-test, in
at most 250 lines.

| Contender | Time | Mirror / glass correct |
|---|---|---|
| Cloud coding agent (reference) | 75 s | ✅ |
| Flash-Next, Q5_K fast mode | 1 849 s, 229 requests, 113k tokens generated | ❌ (diffuse reflections) |
| **Flash-Next, Q8** | **824 s, 101 requests, 33k tokens** | ✅ |
| DeepSeek V4.1, llama.cpp | 2 043 s | flattened spheres (aspect ratio bug) |
| DeepSeek V4.1, Maya TP4 + DSpark (with vision) | 957 s | ✅ |

The Q5_K mode was 1.6× faster per token, yet it needed 2.2× longer to finish and got the physics wrong. This is why production
weights stay at Q8.

## 6. Abliteration (refusal removal) checks

Qwen4-35B-A3B was abliterated in-house (`tools/abliteration/`): mean residual directions were extracted at layer 23, then
`token_embd`, `attn_output`, `ssm_out` and the expert/shared down projections were orthogonalized.

- Refusals on the 40-prompt set went from 39/40 to 5/40.
- On the 20-task suite the abliterated model scored 13.0 against 15.0 for the original.

Users who prefer capability over compliance should keep that trade-off in mind.

For Flash-Next, the Strata project's control-vector "uncensor" direction (layers 8–33, project mode) works with our engine.
Original + vector and the Huihui abliterated weights scored the same on a 48-answer Romanian-language quality test.
