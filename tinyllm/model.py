"""A Llama-style decoder-only transformer, written from scratch in PyTorch.

Components: token embeddings (tied with the output head), RMSNorm (pre-norm),
rotary position embeddings (RoPE), grouped-query attention (GQA) through
PyTorch's fused scaled_dot_product_attention, a SwiGLU feed-forward block, and
a preallocated KV cache for fast generation.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    block_size: int = 512        # max context length
    n_layer: int = 8
    n_head: int = 8
    n_kv_head: int = 4           # < n_head means grouped-query attention
    d_model: int = 512
    ffn_hidden: int = 0          # 0 = auto (about 8/3 * d_model, multiple of 64)
    dropout: float = 0.0
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True

    def __post_init__(self):
        assert self.d_model % self.n_head == 0, "d_model must divide by n_head"
        assert self.n_head % self.n_kv_head == 0, "n_head must divide by n_kv_head"
        assert (self.d_model // self.n_head) % 2 == 0, "head_dim must be even for RoPE"
        if not self.ffn_hidden:
            self.ffn_hidden = 64 * math.ceil(int(8 * self.d_model / 3) / 64)

    def to_dict(self) -> dict:
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return xf.type_as(x) * self.weight


def rope_tables(head_dim: int, max_len: int, theta: float):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    freqs = torch.outer(torch.arange(max_len).float(), inv_freq)  # (T, head_dim/2)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, H, T, D). Rotates the two halves of each head by position-dependent angles."""
    d = x.shape[-1] // 2
    xf = x.float()
    x1, x2 = xf[..., :d], xf[..., d:]
    out = torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.type_as(x)


class KVCache:
    """Preallocated keys/values for every layer. Stores n_kv_head heads (the GQA saving)."""

    def __init__(self, cfg: ModelConfig, batch_size: int, max_len: int, device, dtype):
        hd = cfg.d_model // cfg.n_head
        shape = (batch_size, cfg.n_kv_head, max_len, hd)
        self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(cfg.n_layer)]
        self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(cfg.n_layer)]
        self.max_len = max_len
        self.pos = 0

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        t = k.shape[2]
        self.k[layer][:, :, self.pos:self.pos + t] = k
        self.v[layer][:, :, self.pos:self.pos + t] = v
        return self.k[layer][:, :, :self.pos + t], self.v[layer][:, :, :self.pos + t]

    def advance(self, t: int) -> None:
        self.pos += t

    def reset(self) -> None:
        self.pos = 0


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head, self.n_kv_head = cfg.n_head, cfg.n_kv_head
        self.head_dim = cfg.d_model // cfg.n_head
        self.wq = nn.Linear(cfg.d_model, cfg.n_head * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_head * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_head * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_head * self.head_dim, cfg.d_model, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin, cache: KVCache | None = None):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if cache is not None:
            past = cache.pos
            k, v = cache.update(self.layer_idx, k, v)
            # Prefill on an empty cache is causal; a single new token sees everything.
            if past > 0 and T > 1:
                raise ValueError("multi-token steps are only supported on an empty cache")
            is_causal = past == 0 and T > 1
        else:
            is_causal = True

        if self.n_kv_head != self.n_head:
            rep = self.n_head // self.n_kv_head
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=is_causal,
            dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        return self.wo(y)


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w1 = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)  # gate
        self.w3 = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)  # up
        self.w2 = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)  # down

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg, layer_idx)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = SwiGLU(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, cache=None):
        x = x + self.drop(self.attn(self.attn_norm(x), cos, sin, cache))
        x = x + self.drop(self.ffn(self.ffn_norm(x)))
        return x


class TinyLLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.layers = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layer))
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = rope_tables(cfg.d_model // cfg.n_head, cfg.block_size, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # GPT-2 style: scale residual output projections by depth.
        for name, p in self.named_parameters():
            if name.endswith("wo.weight") or name.endswith("w2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel()
        return n

    def forward(self, idx, targets=None, cache: KVCache | None = None):
        B, T = idx.shape
        start = cache.pos if cache is not None else 0
        if start + T > self.cfg.block_size:
            raise ValueError(f"sequence length {start + T} exceeds block_size {self.cfg.block_size}")
        cos = self.rope_cos[start:start + T]
        sin = self.rope_sin[start:start + T]

        x = self.drop(self.tok_emb(idx))
        for layer in self.layers:
            x = layer(x, cos, sin, cache)
        x = self.norm(x)
        if cache is not None:
            cache.advance(T)

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)),
                                   targets.view(-1), ignore_index=-1)
            return logits, loss
        return self.lm_head(x[:, [-1], :]), None  # only the last position is needed

    def configure_optimizer(self, lr, weight_decay, betas, device_type):
        params = [p for p in self.parameters() if p.requires_grad]
        decay = [p for p in params if p.dim() >= 2]        # matmuls + embeddings
        no_decay = [p for p in params if p.dim() < 2]      # norm gains
        groups = [{"params": decay, "weight_decay": weight_decay},
                  {"params": no_decay, "weight_decay": 0.0}]
        return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=(device_type == "cuda"))

    def flops_per_token(self) -> float:
        """Approximate training FLOPs per token (6N + attention), as in the PaLM paper."""
        c = self.cfg
        return 6 * self.num_params() + 12 * c.n_layer * c.d_model * c.block_size

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None,
                 eos_id=None, use_cache=True):
        """Autoregressive sampling. idx: (B, T) prompt token ids. Returns prompt + new tokens."""
        out = [idx]
        for next_id, _ in self.stream(idx, max_new_tokens, temperature, top_k, top_p,
                                      eos_id, use_cache):
            out.append(next_id)
        return torch.cat(out, dim=1)

    @torch.no_grad()
    def stream(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None,
               eos_id=None, use_cache=True, top_n=0):
        """Yield (next_id, info) one token at a time.

        With top_n > 0, info is (chosen_prob, [(id, prob), ...]) for the first row: the model's
        unfiltered next-token distribution, which the demo shows as "what it considered".
        """
        self.eval()
        bs = self.cfg.block_size
        dtype = next(self.parameters()).dtype
        cache = KVCache(self.cfg, idx.size(0), bs, idx.device, dtype) if use_cache else None
        logits = None
        for _ in range(max_new_tokens):
            if cache is None:
                logits, _ = self(idx[:, -bs:])
            elif logits is None or cache.pos >= bs:
                # (Re)fill the cache. When the context is full, keep the most recent half.
                cache.reset()
                logits, _ = self(idx[:, -(bs // 2 if logits is not None else bs):], cache=cache)
            else:
                logits, _ = self(idx[:, -1:], cache=cache)
            last = logits[:, -1, :]
            next_id = sample_next(last, temperature, top_k, top_p)
            info = None
            if top_n:
                probs = F.softmax(last[0].float(), dim=-1)
                tp, ti = probs.topk(top_n)
                info = (probs[next_id[0, 0]].item(), list(zip(ti.tolist(), tp.tolist())))
            idx = torch.cat((idx, next_id), dim=1)
            yield next_id, info
            if eos_id is not None and (next_id == eos_id).all():
                break


def sample_next(logits, temperature=1.0, top_k=None, top_p=None):
    if temperature <= 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits.float() / temperature
    if top_k:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, [-1]]] = -float("inf")
    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cum = probs.cumsum(dim=-1)
        remove = (cum - probs) > top_p          # keep the smallest set reaching top_p
        sorted_logits[remove] = -float("inf")
        logits = torch.full_like(logits, -float("inf")).scatter(-1, sorted_idx, sorted_logits)
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)
