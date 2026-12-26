"""Generate text from a trained checkpoint.

    python sample.py --prompt "Once upon a time, a little dragon"
    python sample.py --interactive
"""

import argparse
import os
import sys
import time

import torch

from tinyllm import BPETokenizer, ModelConfig, TinyLLM


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="out/ckpt.pt")
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--max_new_tokens", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--num_samples", type=int, default=1)
    ap.add_argument("--no_cache", action="store_true", help="disable the KV cache")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    tok = BPETokenizer.load(args.tokenizer)
    ckpt = torch.load(args.ckpt, map_location=args.device)
    model = TinyLLM(ModelConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    model.to(args.device).eval()
    if args.device.startswith("cuda"):
        model.to(torch.bfloat16)
    print(f"loaded {os.path.basename(args.ckpt)} (step {ckpt['step']}, "
          f"{model.num_params() / 1e6:.1f}M params)")

    def run(prompt):
        idx = torch.tensor([tok.encode(prompt)] * args.num_samples, device=args.device)
        t0 = time.time()
        out = model.generate(idx, args.max_new_tokens, args.temperature, args.top_k,
                             args.top_p, eos_id=tok.eot_id, use_cache=not args.no_cache)
        dt = time.time() - t0
        for row in out.tolist():
            if tok.eot_id in row[idx.size(1):]:
                row = row[:idx.size(1) + row[idx.size(1):].index(tok.eot_id)]
            print("-" * 60)
            print(tok.decode(row))
        new = out.size(1) - idx.size(1)
        print("-" * 60)
        print(f"{new} tokens in {dt:.2f}s ({new * out.size(0) / dt:.0f} tok/s)")

    if args.interactive:
        while True:
            try:
                prompt = input("\nprompt> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if prompt:
                run(prompt)
    else:
        run(args.prompt)


if __name__ == "__main__":
    main()
