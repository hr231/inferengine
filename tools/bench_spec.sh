#!/usr/bin/env bash
# Greedy generation tok/s on the same chat prompts: ge, llama.cpp and mlx-vlm, plain and with the Gemma 4
# MTP drafter. 4-bit (MLX affine g64 / GGUF Q4_0) by default; BITS=8 for 8-bit. Cooldown between runs.
#   LLAMA_BIN  directory with llama-cli (default: from PATH)
#   GGUF_DIR   directory with gemma-4-12B-it-Q{4,8}_0.gguf and mtp-gemma-4-12B-it-Q{4,8}_0.gguf
set -u
cd "$(dirname "$0")/.."
BITS=${BITS:-4}
N=${N:-256}
COOL=${COOL:-20}
LB=${LLAMA_BIN:-$(dirname "$(command -v llama-cli || echo ./llama-cli)")}
G=${GGUF_DIR:-$HOME/models/gguf/gemma-4-12B-it}
if [ "$BITS" = 8 ]; then Q=Q8_0; else Q=Q4_0; fi
M=mlx-community/gemma-4-12B-it-${BITS}bit
D=google/gemma-4-12B-it-assistant
PROMPTS=(
  "Write a Python function that checks whether a number is prime, with a docstring."
  "Explain how a refrigerator works in simple terms."
  "Write a short story about a lighthouse keeper who finds a message in a bottle."
)
[ -f .venv/bin/activate ] && source .venv/bin/activate

ge() {  # $1 = label, rest = extra args
  local label=$1; shift
  for p in "${PROMPTS[@]}"; do
    sleep "$COOL"
    local out
    out=$(./build/ge run -m "$M" -p "$p" -n "$N" "$@" 2>&1 >/dev/null |
      grep -oE "gen [0-9]+ tok in [0-9.]+s \([0-9.]+ tok/s\)|[0-9.]+ tokens/round" | tr '\n' ' ')
    printf 'ge %s: %s| %s\n' "$label" "$out" "${p:0:40}"
  done
}

llama() {  # $1 = label, rest = extra args
  local label=$1; shift
  for p in "${PROMPTS[@]}"; do
    sleep "$COOL"
    "$LB/llama-cli" -m "$G/gemma-4-12B-it-$Q.gguf" -ngl 99 -fa on -st --simple-io -rea off --temp 0 -n "$N" \
      -p "$p" "$@" </dev/null 2>&1 | grep -oE "Generation: [0-9.]+ t/s" | sed "s|^|llama.cpp $label: |; s|\$| \| ${p:0:40}|"
  done
}

ge "plain"
ge "mtp adaptive<=7" --draft "$D"
ge "mtp k=3" --draft "$D" --spec 3 --spec-fixed
ge "mtp k=7" --draft "$D" --spec 7 --spec-fixed
llama "plain"
llama "mtp n=3" -md "$G/mtp-gemma-4-12B-it-$Q.gguf" -ngld 99 --spec-type draft-mtp --spec-draft-n-max 3
llama "mtp n=7" -md "$G/mtp-gemma-4-12B-it-$Q.gguf" -ngld 99 --spec-type draft-mtp --spec-draft-n-max 7
sleep "$COOL"; python tools/bench_mlx_spec.py -m "$M" -n "$N" "${PROMPTS[@]}" 2>/dev/null | sed 's|^|plain: |'
sleep "$COOL"; python tools/bench_mlx_spec.py -m "$M" -n "$N" --draft-model "$D" --block 4 "${PROMPTS[@]}" 2>/dev/null |
  sed 's|^|mtp block=4: |'
sleep "$COOL"; python tools/bench_mlx_spec.py -m "$M" -n "$N" --draft-model "$D" --block 8 "${PROMPTS[@]}" 2>/dev/null |
  sed 's|^|mtp block=8: |'
