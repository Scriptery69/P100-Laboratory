<!-- Autor: Claude -->
# Credits

This project stands on other people's work. Below is every project, model and dataset we used, and **exactly what we took from
each**. If we missed something or got an attribution wrong, please open an issue.

## Inference engines (code we built on and patched)

| Project | Author(s) / license | What we took |
|---|---|---|
| [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) | The ggml authors, MIT | The base engine for Qwen 27B dense (and the early DeepSeek/Flash production). Our patch (`patches/llama.cpp-p100.patch`) adds P100 kernels, CUDA graphs on Pascal, chunked FA KV conversion, CPU MoE fixes and profilers on top of commit `ded522f`. We also used `gguf-py` for all GGUF surgery, and `llama-quantize`, `llama-imatrix` and `llama-perplexity` for the quantization and KLD experiments. |
| [Strata](https://github.com/Niko1221/Strata) | Niko1221 and the Strata contributors, MIT | The Python server (v0.2.9 and 0.1.59) that serves the split engine over an OpenAI-compatible API. Its tools `mtp_fetch.py` (MTP tensors), `draft_vocab.py` and `dflash2_pack.py`, its `q4_lite` engine for an early Qwen4 test, its documentation (`docs/QWEN4_35B.md`) and its control-vector "uncensor" direction for Qwen3.8-Flash-Next. |
| [sFNX](https://github.com/johnfink8/sfnx) | johnfink8, MIT | The original split engine design that cuts every layer across all GPUs (ported into Strata's `src/split/`), plus its expert-route and draft-vocabulary data files. |
| [qwen3.8-flash-next-2x-p100](https://github.com/Megla123/qwen3.8-flash-next-2x-p100) | Megla123, MIT | The first P100 port of the split engine, our production Flash engine from Nov 18. We extended it from 2 to 4 cards. |
| [Scream-P100](https://github.com/Megla123/Scream-P100) | Megla123 (Niko1221 and the Strata contributors in the license), MIT | The current engine for Qwen4-35B-A3B (`q35` model), Qwen3.8-Flash-Next and Inkling 2 (`inkling2` branch, the `ink2` engine). Our three `scream-*.patch` files are against its commits. Also its build scripts, `draft_vocab_sl.bin`, expert-route profile and server integration. The author of Scream-P100 also privately shared the P100 clock tooling used for our overclock; it is not included here. |
| [Project Maya](https://github.com/mw00/project-maya) | mw00, MIT | The DeepSeek V4.1 engine `maya-ds4`, its pack/drafter/vision tools (`pack_gguf.py`, `drafter_pack.py`, `vision_pack.py`) and its DSpark implementation. Our patch adds `sm_60` support, a P100 Q5_K GEMV and CPU-lane parity for IQ1_M/IQ2_XS. |
| [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) | Iwan Kawrakow, MIT | Benchmarked (`-sm graph`, MTP) for Qwen 27B and DeepSeek. Not used in production. |
| [wispoffates/llama.cpp](https://github.com/wispoffates/llama.cpp) | wispoffates, MIT | P100 fork; benchmarked for DeepSeek. Not used. |
| [mistral.rs](https://github.com/EricLBuehler/mistral.rs) and the [0x4139 fork](https://github.com/0x4139/mistral.rs) | Eric Buehler and contributors; fork by 0x4139, MIT | Evaluated: we built upstream with the fork's `sm60-guards` patches and the fork's candle patch. Ideas analysed: MTP depth autotuner, small-projection fusion. Not used in production. |
| [KaneQuah/p100-optimization-q8](https://github.com/KaneQuah/p100-optimization-q8), [Kmic-68/llama.cpp](https://github.com/Kmic-68/llama.cpp) | KaneQuah, Kmic-68 | The 16-bit byte dot-product form (`fnx_dp4a_xmad`), which reached us through Scream-P100 (idea and kernel form, credited there). |
| [Colibri](https://github.com/JustVugg/colibri) | JustVugg | The idea (not the code) of per-stream normalization of the MTP draft source, via Scream-P100. |

## Agents, tooling and libraries

| Project | What we used it for |
|---|---|
| [Hermes Agent](https://github.com/NousResearch/hermes-agent) (Nous Research) | Agent CLI and chat-bot gateway on top of the local models; its `delegate_task` / kanban swarm informed the multi-agent conclusions |
| [NCCL](https://github.com/NVIDIA/nccl) (NVIDIA, via conda-forge) | All-reduce for llama.cpp `-sm tensor` on Pascal |
| conda-forge / micromamba | Self-contained CUDA 12.9 + gcc 13 toolchain |
| [Hugging Face diffusers](https://github.com/huggingface/diffusers), [SDXL-Lightning](https://huggingface.co/ByteDance/SDXL-Lightning) (ByteDance) | CPU image-generation tool for the agents |
| smartmontools, nvme-cli | SSD watchdog |
| bubblewrap (`bwrap`) | Sandbox for hidden-test execution |

## Models (weights are not redistributed)

| Model | Source used | Notes |
|---|---|---|
| Qwen4-35B-A3B | [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) (Qwen team) | Q8_0 and BF16; the MTP head sidecar merged by us; abliterated in-house |
| Qwen3.8-Flash-Next | [huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2-GGUF](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2-GGUF) (Unsloth Q8_0 quants); [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF); Qwen BF16 tensors for the MTP layer | Production model |
| Qwen3.8-Flash-Next GSQ-RCO | [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) | BF16 reference scores for GPQA/AIME |
| DeepSeek V4.1 Flash 1017 | GGUF from ISTA-DASLab (GSQ-RCO IQ2_XXS); MTP shards from deepseek-ai for the DSpark drafter | Production model |
| Qwen3.8-27B Blackfrost abliterated | Community abliterated Q8_0 GGUF of Qwen3.8-27B | Dense model |
| Inkling 2 Mini | [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF), [mrfakename/Inkling-2-Mini-abliterated-GGUF](https://huggingface.co/mrfakename/Inkling-2-Mini-abliterated-GGUF), Xylolabs NVFP4-Lite, DSpark drafter, [incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) | |
| Looped adapters | alesha-pro/Looped-Qwen3.8-Flash-Next, sliderforthewin/Looped-Qwen3.8-Flash-Next and Looped-Qwen3.8-27B | "Looped" experiment (rejected) |
| Ling-3.2-air | bartowski GGUF | Rejected |

## Datasets and benchmarks (not redistributed)

| Dataset | Used for |
|---|---|
| GPQA Diamond (via [openai/simple-evals](https://github.com/openai/simple-evals) format) | Reasoning score |
| AIME 2025 (via OpenCompass) | Math score; two problems in the battery's hard tier |
| MMLU, GSM8K | Quality vs reference engine |
| wikitext-2 | KLD/perplexity and context-fill text |
| bartowski's `calibration_datav3` | imatrix for the Q5_K experiment |

## People and assistants

- **Megla123 (Scream-P100 author)** for the P100 split-engine ports that are the backbone of this lab, and for sharing the clock
  tooling.
- **0x4139** for the mistral.rs `sm_60` guards and for pointing us to the project.
- **The HBM2 clock tooling author**, whose work we tested privately as requested.
- **Claude** (Anthropic), **Codex** (OpenAI) and **Gemini** (Google, via the Antigravity CLI) did the engineering under human
  direction. The patches mark authorship in comments: `[Claude]`, `[Codex]`, `[Gemini]`.
