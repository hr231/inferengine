#!/usr/bin/env bash
# Plain (no speculation) throughput: pp512, tg128 and tg128 after a 512-token context, for ge, llama.cpp
# (llama-bench) and mlx-vlm, at BITS=4 (MLX g64 / Q4_0) or BITS=8 (MLX g64 / Q8_0).
#   LLAMA_BIN  directory with llama-bench (default: from PATH)
#   GGUF_DIR   directory with gemma-4-12B-it-Q4_0.gguf / -Q8_0.gguf
set -u
cd "$(dirname "$0")/.."
BITS=${BITS:-4}
COOL=${COOL:-30}
LLAMA_BIN=${LLAMA_BIN:-$(dirname "$(command -v llama-bench || echo ./llama-bench)")}
GGUF_DIR=${GGUF_DIR:-$HOME/models/gguf/gemma-4-12B-it}
if [ "$BITS" = 8 ]; then Q=Q8_0; else Q=Q4_0; fi
[ -f .venv/bin/activate ] && source .venv/bin/activate
sleep "$COOL"
echo "== ge ${BITS}-bit"
./build/ge bench -m "mlx-community/gemma-4-12B-it-${BITS}bit" -p 512 -n 128 -r 3 2>/dev/null | tail -3
sleep "$COOL"
echo "== llama.cpp $Q"
"$LLAMA_BIN/llama-bench" -m "$GGUF_DIR/gemma-4-12B-it-$Q.gguf" -fa 1 -r 3 -p 512 -n 128 -d 0,512 2>/dev/null |
  grep -E "pp|tg"
sleep "$COOL"
echo "== mlx-vlm ${BITS}-bit (tg measured after the ~480-token prompt)"
python tools/bench_mlx.py -m "mlx-community/gemma-4-12B-it-${BITS}bit" -p 512 -n 128 -r 3 2>/dev/null | grep "|"
