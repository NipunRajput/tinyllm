"""Train the BPE tokenizer and encode a text corpus into uint16 token files.

Default corpus is TinyStories (Eldan & Li, 2023): short stories written in
simple English, separated by <|endoftext|>. Any text file works with --train/--val.

    python prepare_data.py --download          # fetch TinyStories (~2.2 GB) first
    python prepare_data.py                      # tokenizer + data/train.bin, data/val.bin
"""

import argparse
import os
import shutil
import subprocess
import time
import urllib.request
from multiprocessing import Pool

import numpy as np

from tinyllm.tokenizer import EOT, BPETokenizer

URLS = {
    "train": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt",
    "val": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt",
}

_tok = None


def _init_worker(tok_path):
    global _tok
    _tok = BPETokenizer.load(tok_path)


def _encode_docs(docs):
    out = []
    for d in docs:
        d = d.strip()
        if d:
            out.extend(_tok.encode(d, allow_special=False))
            out.append(_tok.eot_id)
    return np.array(out, dtype=np.uint16)


def iter_doc_batches(path, docs_per_batch=2000):
    """Stream documents (split on <|endoftext|>) without loading the whole file."""
    batch, buf = [], []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if EOT in line:
                head, *rest = line.split(EOT)
                buf.append(head)
                batch.append("".join(buf))
                for piece in rest[:-1]:
                    batch.append(piece)
                buf = [rest[-1]]
                if len(batch) >= docs_per_batch:
                    yield batch
                    batch = []
            else:
                buf.append(line)
    if buf:
        batch.append("".join(buf))
    if batch:
        yield batch


def download(url, dest):
    if os.path.exists(dest):
        print(f"exists: {dest}")
        return
    print(f"downloading {url}")
    tmp = dest + ".part"
    curl = shutil.which("curl")
    if curl:  # follows the CDN redirect and resumes a partial download
        subprocess.run([curl, "-L", "--fail", "--retry", "5", "-C", "-", "-o", tmp, url], check=True)
    else:
        urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, dest)


def encode_file(src, dst, tok_path, workers):
    t0, n = time.time(), 0
    with Pool(workers, initializer=_init_worker, initargs=(tok_path,)) as pool, open(dst, "wb") as f:
        for arr in pool.imap(_encode_docs, iter_doc_batches(src), chunksize=1):
            arr.tofile(f)
            n += len(arr)
            if n and n % 5_000_000 < len(arr):
                print(f"  {dst}: {n / 1e6:.0f}M tokens ({time.time() - t0:.0f}s)")
    print(f"wrote {dst}: {n:,} tokens in {time.time() - t0:.0f}s")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--train", default=None, help="training text file")
    ap.add_argument("--val", default=None, help="validation text file")
    ap.add_argument("--download", action="store_true", help="download TinyStories")
    ap.add_argument("--vocab_size", type=int, default=8192)
    ap.add_argument("--tok_train_mb", type=float, default=100,
                    help="MB of training text used to learn BPE merges")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()

    os.makedirs(args.data_dir, exist_ok=True)
    train_txt = args.train or os.path.join(args.data_dir, "TinyStoriesV2-GPT4-train.txt")
    val_txt = args.val or os.path.join(args.data_dir, "TinyStoriesV2-GPT4-valid.txt")
    if args.download:
        download(URLS["train"], train_txt)
        download(URLS["val"], val_txt)

    tok_path = os.path.join(args.data_dir, "tokenizer.json")
    if not os.path.exists(tok_path):
        budget, texts, used = int(args.tok_train_mb * 1e6), [], 0
        for batch in iter_doc_batches(train_txt):
            for d in batch:
                texts.append(d)
                used += len(d)
            if used >= budget:
                break
        print(f"training BPE (vocab {args.vocab_size}) on {used / 1e6:.1f} MB of text")
        t0 = time.time()
        tok = BPETokenizer.train(texts, args.vocab_size, special_tokens=[EOT], verbose=True)
        tok.save(tok_path)
        print(f"saved {tok_path} in {time.time() - t0:.0f}s")
        sample = texts[0][:200]
        ids = tok.encode(sample)
        print(f"sample: {len(sample)} chars -> {len(ids)} tokens "
              f"({len(sample) / max(1, len(ids)):.2f} chars/token)")
    else:
        print(f"using existing {tok_path}")

    encode_file(val_txt, os.path.join(args.data_dir, "val.bin"), tok_path, args.workers)
    encode_file(train_txt, os.path.join(args.data_dir, "train.bin"), tok_path, args.workers)


if __name__ == "__main__":
    main()
