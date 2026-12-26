"""Web demo for TinyLLM: streams tokens from the trained model to a browser page.

    python demo.py                 # then open http://127.0.0.1:8000
    python demo.py --port 8080 --ckpt out/ckpt.pt

Standard library only (no web framework). Endpoints:
    GET  /               the page (demo/index.html)
    GET  /api/info       model size, training step, validation loss
    POST /api/tokenize   {"text"} -> tokens
    POST /api/generate   {"prompt", "temperature", "top_k", "top_p", "max_new_tokens", "seed"}
                         -> Server-Sent Events, one per token, then a summary
"""

import argparse
import codecs
import json
import math
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

from tinyllm import BPETokenizer, ModelConfig, TinyLLM

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, "demo", "index.html")
STATE = {}
GPU_LOCK = threading.Lock()  # one generation at a time on the GPU


def load(ckpt_path, tok_path, device):
    tok = BPETokenizer.load(tok_path)
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ModelConfig(**ckpt["model_config"])
    model = TinyLLM(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    if device.startswith("cuda"):
        model.to(torch.bfloat16)
    STATE.update(tok=tok, model=model, device=device, info={
        "params": model.num_params(),
        "step": ckpt["step"],
        "val_loss": ckpt["best_val"],
        "val_ppl": math.exp(ckpt["best_val"]),
        "device": torch.cuda.get_device_name(0) if device.startswith("cuda") else "CPU",
        "config": cfg.to_dict(),
        "dataset": "TinyStories",
    })


def piece(tok, i):
    """Readable text of a single token (may be a partial UTF-8 character)."""
    return tok.token_bytes(i).decode("utf-8", errors="replace")


def clamp(v, lo, hi, cast):
    return max(lo, min(hi, cast(v)))


class Handler(BaseHTTPRequestHandler):
    server_version = "TinyLLM-demo"

    def log_message(self, fmt, *args):  # quieter console
        sys.stderr.write("  %s\n" % (fmt % args))

    def _json(self, obj, status=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > 100_000:
            raise ValueError("request too large")
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(PAGE, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/info":
            self._json(STATE["info"])
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        try:
            req = self._body()
        except Exception as e:
            return self._json({"error": f"bad request: {e}"}, 400)
        if self.path == "/api/tokenize":
            tok = STATE["tok"]
            ids = tok.encode(str(req.get("text", ""))[:5000])
            return self._json({"tokens": [{"id": i, "text": piece(tok, i)} for i in ids]})
        if self.path == "/api/generate":
            return self._generate(req)
        self._json({"error": "not found"}, 404)

    def _send_event(self, obj):
        self.wfile.write(b"data: " + json.dumps(obj).encode("utf-8") + b"\n\n")
        self.wfile.flush()

    def _generate(self, req):
        tok, model, device = STATE["tok"], STATE["model"], STATE["device"]
        prompt = str(req.get("prompt", "")).strip()[:2000] or "Once upon a time"
        temperature = clamp(req.get("temperature", 0.8), 0.0, 2.0, float)
        top_k = clamp(req.get("top_k", 50), 0, 1000, int) or None
        top_p = clamp(req.get("top_p", 0.95), 0.05, 1.0, float)
        max_new = clamp(req.get("max_new_tokens", 300), 1, 1000, int)
        seed = req.get("seed")

        prompt_ids = tok.encode(prompt)[-model.cfg.block_size:]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        with GPU_LOCK:
            if seed not in (None, ""):
                torch.manual_seed(int(seed))
            idx = torch.tensor([prompt_ids], device=device)
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            n, t0, stopped = 0, time.time(), "length"
            try:
                self._send_event({"prompt_tokens": [{"id": i, "text": piece(tok, i)} for i in prompt_ids]})
                for next_id, (p, top) in model.stream(idx, max_new, temperature, top_k, top_p,
                                                      eos_id=tok.eot_id, top_n=5):
                    i = next_id[0, 0].item()
                    if i == tok.eot_id:
                        stopped = "end of story"
                        break
                    n += 1
                    self._send_event({
                        "id": i,
                        "text": decoder.decode(tok.token_bytes(i)),
                        "piece": piece(tok, i),
                        "p": round(p, 4),
                        "top": [{"text": piece(tok, j), "p": round(q, 4)} for j, q in top],
                    })
                dt = time.time() - t0
                self._send_event({"done": True, "tokens": n, "seconds": round(dt, 3),
                                  "tok_per_s": round(n / dt, 1) if dt else 0, "stopped": stopped})
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass  # the browser pressed Stop


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="out/ckpt.pt")
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    load(args.ckpt, args.tokenizer, args.device)
    info = STATE["info"]
    print(f"loaded {info['params'] / 1e6:.1f}M-param model (step {info['step']}, "
          f"val ppl {info['val_ppl']:.2f}) on {info['device']}")
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"demo running at http://{args.host}:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
