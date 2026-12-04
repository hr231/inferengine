#!/usr/bin/env python3
"""Ollama baseline: prompt/eval tok/s from the server's own counters (no prompt-cache reuse)."""
import argparse
import json
import random
import statistics
import urllib.request


def call(model, prompt, n):
    body = json.dumps({
        "model": model, "prompt": prompt, "raw": True, "stream": False, "think": False,
        "options": {"num_predict": n, "temperature": 0, "num_ctx": 4096},
    }).encode()
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model", default="gemma4:12b")
    ap.add_argument("-p", type=int, default=512)
    ap.add_argument("-n", type=int, default=128)
    ap.add_argument("-r", type=int, default=3)
    args = ap.parse_args()
    words = ("the quick brown fox jumps over a lazy dog while river stones glitter under pale "
             "morning light and distant bells ring across quiet valleys").split()
    pp, tg = [], []
    for r in range(args.r + 1):
        rnd = random.Random(1000 + r)  # fresh prompt each run: no cache hits
        body = " ".join(rnd.choice(words) for _ in range(int(args.p * 0.9)))
        prompt = f"<bos><|turn>user\n{body}\nContinue this text for a long time.<turn|>\n<|turn>model\n"
        out = call(args.model, prompt, args.n)
        if r == 0:
            continue
        pp.append(out["prompt_eval_count"] / (out["prompt_eval_duration"] / 1e9))
        tg.append(out["eval_count"] / (out["eval_duration"] / 1e9))
        print(f"run {r}: prompt {out['prompt_eval_count']} tok, gen {out['eval_count']} tok")
    print(f"| ollama {args.model} | pp{args.p} | {statistics.median(pp):.2f} |")
    print(f"| ollama {args.model} | tg{args.n} | {statistics.median(tg):.2f} |  (all: {[round(x, 2) for x in tg]})")


if __name__ == "__main__":
    main()
