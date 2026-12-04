# inferengine

A small C++/Metal inference engine for **Gemma 4 12B** on Apple Silicon, with **MTP speculative decoding**.
Its greedy output is token-for-token identical to the mlx-vlm reference.

![Architecture](docs/architecture.jpg)

## Results

Apple M4 Pro (20-core GPU, 24 GB). Same bits per weight for every engine, same prompt tokens, greedy decoding,
cooldown between runs. llama.cpp `ee46715`, mlx-vlm 0.8.2 (MLX 0.32.5).

| tok/s | **ge** | llama.cpp | mlx-vlm |
|---|---|---|---|
| 4-bit prompt (pp512) | **307** | 305 | 287 |
| 4-bit generation | **34.8** | 30.5 | 33.0 |
| 8-bit prompt (pp512) | **306** | 303 | 270 |
| 8-bit generation (tg128) | **19.7** | 19.1 | 18.0 |

With the Gemma MTP drafter (4-bit, 256 tokens):

| prompt | **ge** (adaptive) | llama.cpp (3 / 7 drafts) | mlx-vlm (block 4 / 8) |
|---|---|---|---|
| code | **88.0** | 67.5 / 83.5 | 52.5 / 55.5 |
| explanation | **61.9** | 55.3 / 52.6 | 44.8 / 44.1 |
| story | **48.0** | 43.7 / 37.7 | 39.4 / 38.3 |

## Build

Requires an Apple Silicon Mac (macOS 15+), the Xcode Command Line Tools and CMake 3.24+.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

If linking fails with `unknown architecture arm64e.x1` (beta SDK), add
`-DCMAKE_OSX_SYSROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.sdk`.

## Run

```sh
hf download mlx-community/gemma-4-12B-it-4bit        # or -8bit
hf download google/gemma-4-12B-it-assistant          # optional MTP drafter

./build/ge run -m mlx-community/gemma-4-12B-it-4bit -p "Explain how a refrigerator works."
./build/ge run -m mlx-community/gemma-4-12B-it-4bit --draft google/gemma-4-12B-it-assistant -p "..."
./build/ge bench -m mlx-community/gemma-4-12B-it-4bit -p 512 -n 128
```

`-m` / `--draft` take a local checkpoint directory or a Hugging Face repo id already in the local cache.
Options: `-n` tokens to generate, `-c` context size, `--spec K` max drafted tokens per round (default 7),
`--spec-fixed` always draft exactly K, `--raw` skip the chat template.

## How it works

- **Weights**: MLX affine 4/8-bit checkpoints (group 64), repacked once at load; the bf16 drafter is quantized
  at load to the same width. Metal shaders are compiled at startup from source embedded in the binary.
- **Prefill**: 512-token chunks; quantized GEMM on simdgroup matrices with on-the-fly dequantization
  (~88% of the GPU's matrix peak) and flash attention.
- **Decode**: one bandwidth-bound GEMV per weight matrix (240–260 GB/s of ~268 GB/s), split-K attention,
  argmax on the GPU; command buffers are pipelined so the CPU never stalls the GPU.
- **Speculative decoding**: the 4-layer MTP drafter attends to the target's KV cache; the target checks up to
  8 tokens per pass with a few-row MMA kernel whose cost is flat in the number of rows; the draft length is
  picked every round from the measured acceptance rate and costs.

## Correctness and benchmarks

```sh
pip install mlx-vlm
python tools/ref.py -m mlx-community/gemma-4-12B-it-4bit -p "What is the capital of France?" -n 32
./build/ge dump    -m mlx-community/gemma-4-12B-it-4bit -p "What is the capital of France?" -n 32
```

Both print the prompt ids, greedy tokens and top-5 logits as JSON; the generated ids should match.
`tools/bench_plain.sh` and `tools/bench_spec.sh` reproduce the tables (`BITS=8`, `LLAMA_BIN`, `GGUF_DIR`);
`tools/bench_ollama.py` measures Ollama.

## Limitations

Greedy decoding only, Gemma 4 12B (dense, text) only, one sequence at a time, no server. Tuned and tested on M4 Pro.

## Acknowledgements

[llama.cpp](https://github.com/ggml-org/llama.cpp) (the few-row MMA kernel follows its `mul_mv_mma` design),
[MLX / mlx-vlm](https://github.com/ml-explore/mlx) (reference implementation and weights), and Google for
Gemma 4 and its MTP assistant model.
