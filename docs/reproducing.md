<!-- Autor: Claude -->
# Reproducing on your own P100s

These are build recipes for `sm_60`. Paths are placeholders: `$T` is a CUDA 12.9 toolchain, `$SRC` is a checkout and `$MODELS`
is where your GGUF files live. Model files are not included; download them from their original repositories (see [CREDITS.md](../CREDITS.md)).

## Toolchain

The system compiler on recent distributions is too new for CUDA 12.9's `nvcc`. We used a self-contained conda/micromamba
environment with CUDA 12.9 and gcc 13 (conda-forge `cuda-nvcc`, `cuda-cudart-dev`, `gxx_linux-64=13`) and called the compilers by
their full paths.

```bash
micromamba create -y -p $T -c conda-forge cuda-nvcc=12.9 cuda-cudart-dev=12.9 cuda-libraries-dev=12.9 gxx_linux-64=13
# NCCL for llama.cpp tensor parallel:
micromamba create -y -p $NCCL_ENV -c conda-forge "nccl>=2.20" cuda-version=12.9
```

If the build complains about `cuda_profiler_api.h`, add a one-line shim header to the include path.

## llama.cpp with the P100 patch and NCCL (Qwen 27B)

```bash
git clone https://github.com/ggml-org/llama.cpp $SRC/llama.cpp && cd $SRC/llama.cpp
git checkout ded522f
git apply /path/to/p100-laboratory/patches/llama.cpp-p100.patch
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_CUDA_NCCL=ON -DGGML_OPENMP=ON \
  -DCMAKE_CUDA_ARCHITECTURES=60 -DCMAKE_CUDA_COMPILER=$T/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=$T/bin/x86_64-conda-linux-gnu-c++ -DCMAKE_CXX_COMPILER=$T/bin/x86_64-conda-linux-gnu-c++ \
  -DCMAKE_C_COMPILER=$T/bin/x86_64-conda-linux-gnu-cc -DLLAMA_CURL=OFF \
  "-DCMAKE_EXE_LINKER_FLAGS=-L$NCCL_ENV/lib -Wl,-rpath,$NCCL_ENV/lib"
ninja -C build llama-server
```

libnccl 2.32 needs a newer libstdc++ than gcc 13 ships, so link against the one in the NCCL environment (`-L` + rpath).

## Scream-P100 split engine (Qwen4 / Flash / Inkling)

```bash
git clone https://github.com/Megla123/Scream-P100 $SRC/scream && cd $SRC/scream
git checkout 2048431                     # Qwen4 patch base (8bf4e9a for Flash, inkling2 branch 1aa0abe for Inkling)
git apply /path/to/p100-laboratory/patches/scream-qwen4-35b-a3b.patch
MODEL=q35 CARDS="2;4" ./build.sh         # -> build-q35/split/strata-split-4
```

Notes:

- The build uses Ninja, `sm_60`, `STRATA_SPLIT_CARDS=4` and `PF_JOB=96`.
- The server is the Strata Python server (v0.2.9); it runs the engine binary described by a JSON profile like those in `configs/`.
- **Qwen4:** merge the MTP head into the GGUF first (`tools/abliteration/mtp_merge.py`), so it becomes `blk.40` and the block
  count becomes 41.
- **Flash's MTP draft layer:** fetch the MTP tensors from the Qwen BF16 release with Strata's `tools/mtp_fetch.py`, then
  requantize the draft experts to Q4_0.

## Project Maya (DeepSeek V4.1 Flash)

```bash
git clone https://github.com/mw00/project-maya $SRC/maya && cd $SRC/maya && git checkout f82df99
git apply /path/to/p100-laboratory/patches/maya-deepseek-v4.1.patch
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 \
  -DCMAKE_CUDA_COMPILER=$T/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=$T/bin/x86_64-conda-linux-gnu-g++ \
  -DCMAKE_CXX_COMPILER=$T/bin/x86_64-conda-linux-gnu-g++ -DCMAKE_C_COMPILER=$T/bin/x86_64-conda-linux-gnu-gcc \
  -DSTRATA_BUILD_TESTS=OFF -DCMAKE_CUDA_FLAGS="-include src/ds4/codex_sm60.cuh"
ninja -C build maya-ds4
# DSpark drafter from the official MTP shards and vision from the local mmproj:
python3 tools/ds4/drafter_pack.py --dir $MODELS/DeepSeek-V4.1-Flash-1017-HF-mtp
python3 tools/ds4/vision_pack.py --dir $MODELS/ds/maya-vision --mmproj $MODELS/ds/mmproj-*.gguf
python3 tools/ds4/pack_gguf.py --model $MODELS/ds --shards ... --drafter .../dspark.json --vision $MODELS/ds/maya-vision
maya-ds4 --serve --pack $MODELS/ds/maya-ds4 --tp 4 --dspark on --vision on --max-context 1048576
# env: MAYA_DS4_TP_GGUF_UNEVEN=1
```

Without `MAYA_DS4_TP_GGUF_UNEVEN=1`, `--tp 4` silently falls back to 1. Startup takes 2–3 min, because ~104 GB of experts are
copied into RAM.

## Running the benchmarks

```bash
python3 tools/bench/bench.py NAME http://127.0.0.1:PORT/v1     # code / long prompt / text / edit
python3 tools/bench/tune.py NAME http://127.0.0.1:PORT         # 5 × 700 tokens, mean
python3 tools/eval/battery/gen.py && python3 tools/eval/battery/run.py TAG http://127.0.0.1:PORT
python3 tools/eval/long-context/make.py && python3 tools/eval/long-context/run.py ...
nvcc -arch=sm_60 -o p2p tools/p2p/p2p.cu && ./p2p              # P2P / host-staged bandwidth and latency
```

`gen.py` needs the AIME 2025 problems for its hard tier (`H1`/`H2`). Download them yourself and point `AIME_DIR` at the folder.
Without them, the battery runs the other 9 items.
