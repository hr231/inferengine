#!/usr/bin/env python3
"""mlx-vlm greedy generation tok/s on chat prompts, plain or with the Gemma 4 MTP drafter."""
import argparse

from mlx_vlm import load, stream_generate
from mlx_vlm.speculative.drafters import load_drafter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model", required=True)
    ap.add_argument("-n", type=int, default=256)
    ap.add_argument("--draft-model", default=None)
    ap.add_argument("--block", type=int, default=None, help="MTP block size (drafted tokens + 1)")
    ap.add_argument("prompts", nargs="+")
    args = ap.parse_args()

    model, processor = load(args.model)
    kw = {}
    if args.draft_model:
        dm, kind = load_drafter(args.draft_model, kind="mtp")
        kw = {"draft_model": dm, "draft_kind": kind}
        if args.block:
            kw["draft_block_size"] = args.block

    def run(prompt):
        text = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"  # encode() adds no BOS
        last = None
        for res in stream_generate(model, processor, text, max_tokens=args.n, temperature=0.0, **kw):
            last = res
        return last

    run(args.prompts[0])  # warm-up
    for p in args.prompts:
        r = run(p)
        print(f"mlx-vlm gen {r.generation_tokens} tok {r.generation_tps:.2f} tok/s | {p[:40]}")


if __name__ == "__main__":
    main()
