import torch

from tinyllm.model import KVCache, ModelConfig, TinyLLM


def small_model():
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=97, block_size=32, n_layer=2, n_head=4, n_kv_head=2, d_model=64)
    return TinyLLM(cfg).eval()


def test_shapes_and_loss():
    m = small_model()
    x = torch.randint(0, 97, (3, 16))
    y = torch.randint(0, 97, (3, 16))
    logits, loss = m(x, y)
    assert logits.shape == (3, 16, 97)
    # an untrained model should be close to uniform: loss ~ ln(97)
    assert abs(loss.item() - torch.log(torch.tensor(97.0)).item()) < 0.5


def test_causal():
    """Changing a future token must not change earlier logits."""
    m = small_model()
    x = torch.randint(0, 97, (1, 16))
    y = x.clone()
    y[0, 10] = (y[0, 10] + 1) % 97
    a, _ = m(x, x)
    b, _ = m(y, y)
    assert torch.allclose(a[0, :10], b[0, :10], atol=1e-5)
    assert not torch.allclose(a[0, 10:], b[0, 10:], atol=1e-5)


def test_kv_cache_matches_full_forward():
    m = small_model()
    x = torch.randint(0, 97, (2, 20))
    full, _ = m(x, x)  # logits at every position
    cache = KVCache(m.cfg, 2, m.cfg.block_size, x.device, torch.float32)
    step_logits = [m(x[:, :8], cache=cache)[0][:, -1]]
    for t in range(8, 20):
        step_logits.append(m(x[:, t:t + 1], cache=cache)[0][:, -1])
    cached = torch.stack(step_logits, dim=1)
    assert torch.allclose(full[:, 7:], cached, atol=1e-4)


def test_generate_cache_equals_no_cache_greedy():
    m = small_model()
    p = torch.randint(0, 97, (1, 5))
    a = m.generate(p, 40, temperature=0, use_cache=True)   # crosses block_size: exercises refill
    b = m.generate(p, 20, temperature=0, use_cache=False)
    assert torch.equal(a[:, :25], b)
    assert a.shape == (1, 45)


def test_weight_tying():
    m = small_model()
    assert m.lm_head.weight is m.tok_emb.weight
