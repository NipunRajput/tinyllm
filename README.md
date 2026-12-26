# TinyLLM — a small language model built from scratch

A ~28M-parameter, Llama-style decoder-only transformer, **written from first principles in PyTorch**
(no Hugging Face `transformers`, no pretrained weights), with its own byte-level BPE tokenizer.
It is trained on a single 6 GB laptop GPU (RTX 4050) on the
[TinyStories](https://arxiv.org/abs/2305.07759) corpus and generates short, coherent English stories.

## What's implemented

| Component | Details | File |
|---|---|---|
| Tokenizer | Byte-level BPE (GPT-2 regex pre-tokenization), trained from scratch; incremental pair counts + lazy heap make training fast; special `<\|endoftext\|>` token | [tinyllm/tokenizer.py](tinyllm/tokenizer.py) |
| Model | Pre-norm decoder: **RMSNorm**, **rotary position embeddings (RoPE)**, **grouped-query attention** (8 query heads / 4 KV heads), **SwiGLU** FFN, tied input/output embeddings, depth-scaled init | [tinyllm/model.py](tinyllm/model.py) |
| Attention | Fused `scaled_dot_product_attention` (FlashAttention kernels on GPU) | [tinyllm/model.py](tinyllm/model.py) |
| Demo | Streaming web UI (Server-Sent Events) with token and confidence views | [demo.py](demo.py), [demo/index.html](demo/index.html) |
| Inference | Preallocated **KV cache** (stores only KV heads, so GQA halves its memory), temperature / top-k / nucleus (top-p) sampling, sliding context refill | [tinyllm/model.py](tinyllm/model.py), [sample.py](sample.py) |
| Training | bf16 mixed precision, gradient accumulation, AdamW (no decay on norms), linear warmup + cosine decay, gradient clipping, checkpoint/resume, throughput + TFLOPS logging | [train.py](train.py) |
| Data | Streaming, multi-process tokenization into memory-mapped `uint16` token files | [prepare_data.py](prepare_data.py) |
| Tests | Tokenizer round-trip (incl. Unicode), causality, KV-cache vs. full-forward equivalence, cached vs. uncached generation | [tests/](tests/) |

## Model

| | |
|---|---|
| Layers / d_model / heads | 8 / 512 / 8 (4 KV heads) |
| FFN hidden (SwiGLU) | 1408 |
| Context length | 512 tokens |
| Vocabulary | 8,192 BPE tokens |
| Parameters | ~27.8M (23.6M non-embedding) |
| Training tokens | ~524M (8,000 steps × 65,536 tokens) |

## Quick start

```bash
pip install -r requirements.txt
python -m pytest                       # 10 tests
python prepare_data.py --download      # TinyStories (~2.2 GB) -> tokenizer + data/*.bin
python train.py                        # ~4.75 h on an RTX 4050 laptop GPU (incl. cooldowns)
python plot_loss.py                    # out/loss.png
python sample.py --prompt "Once upon a time, a little dragon"
python sample.py --interactive
python demo.py                         # web demo at http://127.0.0.1:8000
```

## Web demo

`python demo.py` serves a small web page (Python standard library only, no web framework) that streams
the story token by token as the model writes it:

- sliders for temperature, top-k, top-p and length, plus a seed for reproducible stories
- **Tokens** view: shows how the BPE tokenizer split the text
- **Confidence** view: colours each token by how likely the model thought it was; hover any token to
  see the top-5 alternatives it considered
- Stop / Continue story, live tokens-per-second

![web demo](assets/demo.jpg)

Smaller GPU or out of memory? Lower `--batch_size` and raise `--grad_accum` by the same factor.

**Laptop-friendly training.** By default `train.py` runs in chunks of 500 steps (~13 min), rests the
GPU for 5 minutes between chunks, and pauses whenever the GPU reaches 83 °C until it cools to 70 °C
(`--chunk_steps`, `--cooldown_min`, `--max_temp`, `--resume_temp`). Use `--chunks N` to train N chunks
and exit; `Ctrl+C` saves progress. Either way, `python train.py --resume` continues from `out/ckpt_last.pt`.

## Results

| Metric | Value |
|---|---|
| Validation loss | **1.168** nats/token (train 1.141 — no overfitting) |
| Validation perplexity | **3.22** |
| Training throughput | ~41k tokens/s, ~8 TFLOPS (bf16, RTX 4050 Laptop, 3.2 GB peak VRAM) |
| Wall-clock | ~3.6 h of GPU compute; ~4.75 h including cooldown breaks |
| GPU temperature | kept at or below ~80 °C by chunked training and the heat guard |
| Generation speed | ~95 tokens/s, batch size 1 |

![loss curve](assets/loss.png)

**Samples** (prompt in bold, temperature 0.8, top-k 50, top-p 0.95, unedited):

> **Once upon a time, a little dragon** lived in a big cave. The dragon was very selfish. He did not like
> to share his toys with other kids. One day, the dragon found a shiny, magic stone. It was very pretty.
> He decided to polish it to make it even more shiny. […] The dragon turned into a beautiful princess!

> **Tom and his sister found a map in the attic.** They decided to follow the map to find out where it
> went. The map showed them the way to a hidden treasure. […] Tom and his sister dug and found a box.
> Inside the box were toys and treats for them. They were so happy and shared the toys and treats with
> their friends.

**Limitations.** The model only knows the simple vocabulary of TinyStories; it cannot answer questions or
follow instructions, and it sometimes mixes up who does what (in the first sample the dragon "polished the
dragon"). At this size, generation is limited by Python and kernel-launch overhead, so the KV cache gives
little measurable speed-up here; it matters more for larger models and longer contexts.

## References

- Vaswani et al., *Attention Is All You Need* (2017)
- Radford et al., *GPT-2* (2019) — byte-level BPE
- Su et al., *RoFormer: Rotary Position Embedding* (2021)
- Shazeer, *GLU Variants Improve Transformer* (2020) — SwiGLU
- Ainslie et al., *GQA* (2023)
- Touvron et al., *LLaMA* (2023)
- Eldan & Li, *TinyStories* (2023)
