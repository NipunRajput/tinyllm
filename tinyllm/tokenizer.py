"""Byte-level BPE tokenizer, written from scratch.

Same family as GPT-2's tokenizer: text is split into "pre-tokens" with a regex,
each pre-token becomes UTF-8 bytes (256 base symbols, so any string can be
encoded), and learned merges combine frequent adjacent pairs into new tokens.

Training uses incremental pair counts plus a lazy max-heap, so each merge only
touches the words that contain the merged pair instead of recounting everything.
"""

from __future__ import annotations

import heapq
import json
from collections import Counter, defaultdict
from typing import Iterable

import regex as re

# GPT-2 pre-tokenization pattern: contractions, letters, numbers, punctuation, whitespace.
GPT2_PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
EOT = "<|endoftext|>"


class BPETokenizer:
    def __init__(self, merges: list[tuple[int, int]] | None = None,
                 special_tokens: list[str] | None = None, pattern: str = GPT2_PATTERN):
        self.pattern = pattern
        self._pat = re.compile(pattern)
        self.merges: list[tuple[int, int]] = list(merges or [])
        self.special_tokens: list[str] = list(special_tokens or [])
        self._build()

    # ------------------------------------------------------------------ setup
    def _build(self) -> None:
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self.vocab[256 + i] = self.vocab[a] + self.vocab[b]
        base = 256 + len(self.merges)
        self.special_to_id = {s: base + i for i, s in enumerate(self.special_tokens)}
        self.id_to_special = {i: s for s, i in self.special_to_id.items()}
        self._special_pat = (
            re.compile("(" + "|".join(re.escape(s) for s in self.special_tokens) + ")")
            if self.special_tokens else None
        )
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.special_tokens)

    @property
    def eot_id(self) -> int | None:
        return self.special_to_id.get(EOT)

    # --------------------------------------------------------------- training
    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int,
              special_tokens: list[str] | None = None, pattern: str = GPT2_PATTERN,
              verbose: bool = False) -> "BPETokenizer":
        special_tokens = list(special_tokens or [])
        n_merges = vocab_size - 256 - len(special_tokens)
        if n_merges < 0:
            raise ValueError("vocab_size too small")
        pat = re.compile(pattern)
        special_pat = (re.compile("|".join(re.escape(s) for s in special_tokens))
                       if special_tokens else None)

        # 1) Count pre-tokens. Special tokens are never merged into normal text.
        word_counts: Counter[str] = Counter()
        for text in texts:
            parts = special_pat.split(text) if special_pat else [text]
            for part in parts:
                word_counts.update(pat.findall(part))

        words = [list(w.encode("utf-8")) for w in word_counts]
        freqs = list(word_counts.values())

        # 2) Initial pair counts and an index of which words contain each pair.
        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        where: dict[tuple[int, int], set[int]] = defaultdict(set)
        for wi, w in enumerate(words):
            f = freqs[wi]
            for pair in zip(w, w[1:]):
                pair_counts[pair] += f
                where[pair].add(wi)
        heap = [(-c, p) for p, c in pair_counts.items()]
        heapq.heapify(heap)

        merges: list[tuple[int, int]] = []
        while len(merges) < n_merges and heap:
            neg, pair = heapq.heappop(heap)
            count = pair_counts.get(pair, 0)
            if count <= 0:
                continue
            if -neg != count:  # stale heap entry; re-push with the current count
                heapq.heappush(heap, (-count, pair))
                continue
            new_id = 256 + len(merges)
            merges.append(pair)
            a, b = pair
            changed: set[tuple[int, int]] = set()
            for wi in list(where.pop(pair, ())):
                w, f = words[wi], freqs[wi]
                if len(w) < 2:
                    continue
                # remove this word's old pairs
                for p in zip(w, w[1:]):
                    pair_counts[p] -= f
                    changed.add(p)
                # merge every occurrence of (a, b)
                out, i = [], 0
                while i < len(w):
                    if i + 1 < len(w) and w[i] == a and w[i + 1] == b:
                        out.append(new_id)
                        i += 2
                    else:
                        out.append(w[i])
                        i += 1
                words[wi] = out
                # add the new word's pairs
                for p in zip(out, out[1:]):
                    pair_counts[p] += f
                    where[p].add(wi)
                    changed.add(p)
            pair_counts.pop(pair, None)
            for p in changed:
                c = pair_counts.get(p, 0)
                if c > 0:
                    heapq.heappush(heap, (-c, p))
                else:
                    pair_counts.pop(p, None)
            if verbose and len(merges) % 500 == 0:
                print(f"  merges: {len(merges)}/{n_merges}")
        return cls(merges, special_tokens, pattern)

    # --------------------------------------------------------------- encoding
    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk.encode("utf-8"))
        ranks = self.ranks
        while len(ids) >= 2:
            # find the adjacent pair that was learned earliest
            best_rank, best_i = None, -1
            for i in range(len(ids) - 1):
                r = ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best_i = r, i
            if best_rank is None:
                break
            new_id = 256 + best_rank
            pair = self.merges[best_rank]
            out, i = [], 0
            while i < len(ids):
                if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        if len(self._cache) < 500_000:
            self._cache[chunk] = ids
        return ids

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        out: list[int] = []
        parts = (self._special_pat.split(text)
                 if (allow_special and self._special_pat) else [text])
        for part in parts:
            if not part:
                continue
            if allow_special and part in self.special_to_id:
                out.append(self.special_to_id[part])
                continue
            for chunk in self._pat.findall(part):
                out.extend(self._encode_chunk(chunk))
        return out

    def token_bytes(self, i: int) -> bytes:
        if i in self.id_to_special:
            return self.id_to_special[i].encode("utf-8")
        return self.vocab[i]

    def decode(self, ids: Iterable[int]) -> str:
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", errors="replace")

    # ------------------------------------------------------------ persistence
    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"pattern": self.pattern, "special_tokens": self.special_tokens,
                       "merges": self.merges}, f)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return cls([tuple(m) for m in d["merges"]], d["special_tokens"], d["pattern"])
