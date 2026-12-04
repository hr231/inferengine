#!/usr/bin/env python3
"""mlx-vlm baseline: prompt and generation tok/s as reported by mlx_vlm.stream_generate (see bench_mlx_spec.py
for generation with the MTP drafter)."""
import argparse
import random
import statistics

from mlx_vlm import load, stream_generate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model", required=True)
    ap.add_argument("-p", type=int, default=512, help="approximate prompt tokens")
    ap.add_argument("-n", type=int, default=128)
    ap.add_argument("-r", type=int, default=3)
    args = ap.parse_args()

    model, processor = load(args.model)
    tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    words = ("the quick brown fox jumps over a lazy dog while river stones glitter under pale "
             "morning light and distant bells ring across quiet valleys").split()

    pp, tg, ntoks = [], [], []
    for r in range(args.r + 1):  # first run is warm-up
        rnd = random.Random(r)
        body = " ".join(rnd.choice(words) for _ in range(args.p))
        while len(tok.encode(body)) > args.p - 40:
            body = body[: int(len(body) * 0.95)]
        text = f"<bos><|turn>user\n{body}\nContinue this text for a long time.<turn|>\n<|turn>model\n"
        last = None
        for res in stream_generate(model, processor, text, max_tokens=args.n, temperature=0.0):
            last = res
        if r == 0:
            continue
        pp.append(last.prompt_tps)
        tg.append(last.generation_tps)
        ntoks.append((last.prompt_tokens, last.generation_tokens))
    print(f"mlx-vlm {args.model}: prompt/gen tokens {ntoks}")
    print(f"| mlx-vlm | pp{args.p} | {statistics.median(pp):.2f} |")
    print(f"| mlx-vlm | tg{args.n} | {statistics.median(tg):.2f} |  (all: {[round(x, 2) for x in tg]})")


if __name__ == "__main__":
    main()
