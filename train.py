"""Pretrain TinyLLM on token files produced by prepare_data.py.

Defaults (~27M params) are sized for a 6 GB laptop GPU (RTX 4050):
16 x 512 tokens per micro-batch, 8 accumulation steps = 65,536 tokens per step.

    python train.py                       # full run
    python train.py --max_steps 200 --eval_interval 50   # quick check
    python train.py --resume              # continue from out/ckpt_last.pt

Heat-friendly by default: trains in chunks of --chunk_steps, rests the GPU for
--cooldown_min between chunks, and pauses whenever the GPU reaches --max_temp.
Ctrl+C saves progress; --chunks N stops after N chunks (resume later).
"""

import argparse
import csv
import math
import os
import subprocess
import sys
import time
from contextlib import nullcontext

import numpy as np
import torch

from tinyllm import BPETokenizer, ModelConfig, TinyLLM


def get_args():
    ap = argparse.ArgumentParser()
    a = ap.add_argument
    # data / io
    a("--data_dir", default="data")
    a("--out_dir", default="out")
    a("--resume", action="store_true")
    # model
    a("--n_layer", type=int, default=8)
    a("--n_head", type=int, default=8)
    a("--n_kv_head", type=int, default=4)
    a("--d_model", type=int, default=512)
    a("--block_size", type=int, default=512)
    a("--dropout", type=float, default=0.0)
    # optimisation
    a("--batch_size", type=int, default=16)
    a("--grad_accum", type=int, default=8)
    a("--max_steps", type=int, default=8000)
    a("--lr", type=float, default=1e-3)
    a("--min_lr", type=float, default=1e-4)
    a("--warmup_steps", type=int, default=400)
    a("--weight_decay", type=float, default=0.1)
    a("--grad_clip", type=float, default=1.0)
    # logging
    a("--eval_interval", type=int, default=250)
    a("--eval_iters", type=int, default=50)
    a("--log_interval", type=int, default=20)
    a("--sample_prompt", default="Once upon a time")
    # system
    a("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a("--dtype", default="bfloat16", choices=["float32", "bfloat16", "float16"])
    a("--compile", action="store_true", help="torch.compile (needs Triton)")
    a("--seed", type=int, default=1337)
    # GPU heat management
    a("--chunk_steps", type=int, default=500, help="steps per chunk (~13 min on an RTX 4050)")
    a("--cooldown_min", type=float, default=5, help="idle minutes between chunks (0 = none)")
    a("--chunks", type=int, default=0, help="stop after this many chunks (0 = run to the end)")
    a("--max_temp", type=int, default=83, help="pause when the GPU reaches this many deg C (0 = off)")
    a("--resume_temp", type=int, default=70, help="continue once the GPU cools to this")
    return ap.parse_args()


def gpu_temp():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(float(out.split()[0]))
    except Exception:
        return None


def wait_until_cool(limit, max_wait_s=1800):
    t0 = time.time()
    while time.time() - t0 < max_wait_s:
        t = gpu_temp()
        if t is None or t <= limit:
            return t
        time.sleep(15)
    return gpu_temp()


def lr_at(step, args):
    """Linear warmup, then cosine decay to min_lr."""
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    progress = min(1.0, (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps))
    return args.min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (args.lr - args.min_lr)


class Batches:
    """Random contiguous windows from a memory-mapped token file."""

    def __init__(self, path, block_size, batch_size, device):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.T, self.B, self.device = block_size, batch_size, device
        if len(self.data) <= block_size + 1:
            raise ValueError(f"{path} has only {len(self.data)} tokens")

    def get(self):
        ix = np.random.randint(0, len(self.data) - self.T - 1, size=self.B)
        x = torch.from_numpy(np.stack([self.data[i:i + self.T] for i in ix]).astype(np.int64))
        y = torch.from_numpy(np.stack([self.data[i + 1:i + 1 + self.T] for i in ix]).astype(np.int64))
        if self.device.startswith("cuda"):
            return (x.pin_memory().to(self.device, non_blocking=True),
                    y.pin_memory().to(self.device, non_blocking=True))
        return x.to(self.device), y.to(self.device)


@torch.no_grad()
def evaluate(model, splits, iters, ctx):
    model.eval()
    out = {}
    for name, batches in splits.items():
        losses = torch.zeros(iters)
        for k in range(iters):
            x, y = batches.get()
            with ctx:
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles
    args = get_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device_type = "cuda" if args.device.startswith("cuda") else "cpu"
    ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[args.dtype]
    ctx = (nullcontext() if args.dtype == "float32"
           else torch.autocast(device_type=device_type, dtype=ptdtype))
    scaler = torch.amp.GradScaler(device_type, enabled=(args.dtype == "float16"))

    tok = BPETokenizer.load(os.path.join(args.data_dir, "tokenizer.json"))
    train_b = Batches(os.path.join(args.data_dir, "train.bin"), args.block_size, args.batch_size, args.device)
    val_b = Batches(os.path.join(args.data_dir, "val.bin"), args.block_size, args.batch_size, args.device)

    ckpt_path = os.path.join(args.out_dir, "ckpt.pt")            # best validation loss (for sampling)
    last_path = os.path.join(args.out_dir, "ckpt_last.pt")       # most recent step (for resuming)
    step, best_val = 0, float("inf")
    if args.resume:
        src = last_path if os.path.exists(last_path) else ckpt_path
        ckpt = torch.load(src, map_location=args.device)
        cfg = ModelConfig(**ckpt["model_config"])
        model = TinyLLM(cfg).to(args.device)
        model.load_state_dict(ckpt["model"])
        step, best_val = ckpt["step"], ckpt["best_val"]
        print(f"resumed from {os.path.basename(src)} at step {step} (best val {best_val:.4f})")
        np.random.seed(args.seed + step)  # don't replay the same batches
    else:
        cfg = ModelConfig(vocab_size=tok.vocab_size, block_size=args.block_size,
                          n_layer=args.n_layer, n_head=args.n_head, n_kv_head=args.n_kv_head,
                          d_model=args.d_model, dropout=args.dropout)
        model = TinyLLM(cfg).to(args.device)

    optimizer = model.configure_optimizer(args.lr, args.weight_decay, (0.9, 0.95), device_type)
    if args.resume:
        optimizer.load_state_dict(ckpt["optimizer"])
        del ckpt

    n_params = model.num_params()
    tokens_per_step = args.batch_size * args.block_size * args.grad_accum
    print(f"model: {n_params / 1e6:.2f}M params ({model.num_params(True) / 1e6:.2f}M non-embedding)")
    print(f"config: {cfg}")
    print(f"tokens/step: {tokens_per_step:,} | total: {tokens_per_step * args.max_steps / 1e6:.0f}M tokens")

    train_model = torch.compile(model) if args.compile else model
    flops_per_step = model.flops_per_token() * tokens_per_step

    log_path = os.path.join(args.out_dir, "log.csv")
    new_log = not (args.resume and os.path.exists(log_path))
    if not new_log:  # drop rows past the resume point so the curve has no duplicates
        with open(log_path, newline="") as f:
            rows = list(csv.reader(f))
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerows([rows[0]] + [r for r in rows[1:] if int(r[0]) < step])
    log_f = open(log_path, "w" if new_log else "a", newline="")
    log = csv.writer(log_f)
    if new_log:
        log.writerow(["step", "train_loss", "val_loss", "lr", "tokens_per_sec"])

    def save(tag_step, path):
        tmp = path + ".tmp"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "model_config": cfg.to_dict(), "step": tag_step, "best_val": best_val,
                    "args": vars(args)}, tmp)
        os.replace(tmp, path)  # never leave a half-written checkpoint

    def rest(reason, until_temp=None, minutes=0.0):
        save(step, last_path)
        if device_type == "cuda":
            torch.cuda.empty_cache()
        if minutes:
            print(f"[{reason}] step {step}: GPU {gpu_temp()} C, resting {minutes:g} min")
            time.sleep(minutes * 60)
        if until_temp is not None:
            print(f"[{reason}] step {step}: GPU {gpu_temp()} C, waiting to cool to {until_temp} C")
            print(f"  resumed at {wait_until_cool(until_temp)} C")

    x, y = train_b.get()
    t0, tok_rate = time.time(), 0.0
    start_step, chunks_done = step, 0
    model.train()
    try:
        while step <= args.max_steps:
            lr = lr_at(step, args)
            for g in optimizer.param_groups:
                g["lr"] = lr

            if step % args.eval_interval == 0 or step == args.max_steps:
                losses = evaluate(train_model, {"train": train_b, "val": val_b}, args.eval_iters, ctx)
                ppl = math.exp(losses["val"])
                print(f"[eval] step {step}: train {losses['train']:.4f} | val {losses['val']:.4f} | val ppl {ppl:.2f}")
                log.writerow([step, f"{losses['train']:.4f}", f"{losses['val']:.4f}", f"{lr:.6f}", f"{tok_rate:.0f}"])
                log_f.flush()
                if losses["val"] < best_val:
                    best_val = losses["val"]
                    if step > 0:
                        save(step, ckpt_path)
                        print(f"  saved checkpoint (best val {best_val:.4f})")
                if args.sample_prompt:
                    prompt = torch.tensor([tok.encode(args.sample_prompt)], device=args.device)
                    with ctx:
                        out = model.generate(prompt, 60, temperature=0.8, top_k=50, eos_id=tok.eot_id)
                    model.train()
                    print("  sample:", tok.decode(out[0].tolist()).replace("\n", " "))
                t0 = time.time()
            if step == args.max_steps:
                break

            for micro in range(args.grad_accum):
                with ctx:
                    _, loss = train_model(x, y)
                    loss = loss / args.grad_accum
                x, y = train_b.get()  # fetch next batch while the GPU works
                scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step % args.log_interval == 0:
                if device_type == "cuda":
                    torch.cuda.synchronize()
                dt = (time.time() - t0) / args.log_interval
                tok_rate = tokens_per_step / dt
                tflops = flops_per_step / dt / 1e12
                mem = torch.cuda.max_memory_allocated() / 2**30 if device_type == "cuda" else 0
                print(f"step {step:5d} | loss {loss.item() * args.grad_accum:.4f} | lr {lr:.2e} | "
                      f"gnorm {grad_norm:.2f} | {tok_rate / 1e3:.1f}k tok/s | {tflops:.1f} TFLOPS | "
                      f"{dt * 1000:.0f} ms/step | mem {mem:.2f} GB | {gpu_temp()} C")
                t0 = time.time()

            # --- heat management ---
            if args.max_temp and step % args.log_interval == 0:
                temp = gpu_temp()
                if temp is not None and temp >= args.max_temp:
                    rest("too hot", until_temp=args.resume_temp)
                    t0 = time.time()
            if args.chunk_steps and step < args.max_steps and (step - start_step) % args.chunk_steps == 0:
                chunks_done += 1
                if args.chunks and chunks_done >= args.chunks:
                    save(step, last_path)
                    print(f"[chunk] finished {chunks_done} chunk(s) at step {step}/{args.max_steps}. "
                          f"Continue with: python train.py --resume")
                    break
                if args.cooldown_min:
                    rest(f"chunk {chunks_done} done", minutes=args.cooldown_min)
                    t0 = time.time()
    except KeyboardInterrupt:
        save(step, last_path)
        print(f"\ninterrupted at step {step}; progress saved. Continue with: python train.py --resume")
        log_f.close()
        return
    save(step, last_path)
    log_f.close()
    if step >= args.max_steps:
        print(f"done. best val loss {best_val:.4f} (ppl {math.exp(best_val):.2f})")


if __name__ == "__main__":
    main()
