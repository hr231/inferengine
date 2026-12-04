#!/usr/bin/env python3
"""Reference output for `ge dump`: runs the same checkpoint through mlx-vlm.

Prints JSON with the prompt ids, the greedy continuation and the top-5 softcapped logits at the first
generated position, in the same format as `ge dump`.
"""
import argparse
import json

import mlx.core as mx
from mlx_vlm import load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model", required=True, help="checkpoint directory or Hugging Face repo id")
    ap.add_argument("-p", "--prompt", required=True)
    ap.add_argument("-n", type=int, default=24)
    ap.add_argument("--raw", action="store_true", help="no chat template")
    args = ap.parse_args()

    model, processor = load(args.model)
    lm = model.language_model
    tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    text = args.prompt if args.raw else f"<|turn>user\n{args.prompt}<turn|>\n<|turn>model\n"
    ids = [2] + tok.encode(text, add_special_tokens=False)

    cache = lm.make_cache()
    out = lm(mx.array([ids]), cache=cache)
    logits = out.logits[0, -1].astype(mx.float32)
    top = mx.argsort(-logits)[:5].tolist()
    top5 = [[int(i), float(logits[i].item())] for i in top]
    gen = []
    nxt = int(mx.argmax(logits).item())
    for _ in range(args.n):
        gen.append(nxt)
        out = lm(mx.array([[nxt]]), cache=cache)
        nxt = int(mx.argmax(out.logits[0, -1]).item())
    print(json.dumps({"prompt": ids, "generated": gen, "top5": top5}))


if __name__ == "__main__":
    main()
