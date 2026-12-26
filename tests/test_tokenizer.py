from tinyllm.tokenizer import EOT, BPETokenizer

CORPUS = [
    "Once upon a time there was a little cat. The cat liked to play.",
    "The little dog played with the little cat in the sun.",
    "Tom and Lily went to the park. They played all day!",
] * 20


def make_tok(vocab=300):
    return BPETokenizer.train(CORPUS, vocab, special_tokens=[EOT])


def test_vocab_size():
    tok = make_tok(300)
    assert tok.vocab_size == 300
    assert tok.eot_id == 299


def test_roundtrip_ascii_and_unicode():
    tok = make_tok()
    for s in ["Once upon a time", "naïve café — 你好 🙂", "  spaces\n\nand\ttabs ", ""]:
        assert tok.decode(tok.encode(s)) == s


def test_merges_compress():
    tok = make_tok()
    s = "The little cat played."
    assert len(tok.encode(s)) < len(s.encode("utf-8"))


def test_special_token():
    tok = make_tok()
    ids = tok.encode(f"a cat{EOT}a dog")
    assert ids.count(tok.eot_id) == 1
    assert tok.decode(ids) == f"a cat{EOT}a dog"
    assert tok.eot_id not in tok.encode(f"a cat{EOT}", allow_special=False)


def test_save_load(tmp_path):
    tok = make_tok()
    p = tmp_path / "tok.json"
    tok.save(str(p))
    tok2 = BPETokenizer.load(str(p))
    s = "Tom and the little cat played!"
    assert tok.encode(s) == tok2.encode(s)
