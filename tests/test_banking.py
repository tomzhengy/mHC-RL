import pytest
import torch
from transformers import AutoTokenizer

from rl.deepseek import banking, stream


def test_banking_splits(tmp_path):
    tokenizer = AutoTokenizer.from_pretrained(stream.MODEL_ID, revision=stream.REVISION)
    ids, mask, y, splits, names = banking.prepare(tmp_path, tokenizer, False)
    assert len(names) == 77
    assert ids.shape == (4928, 48)
    assert mask[:, 0].all() and not (mask.diff() > 0).any()
    assert (ids[mask == 0] == tokenizer.pad_token_id).all()
    parts = []
    for name, count in (("train", 16), ("val", 8), ("test", 40)):
        assert (y[splits[name]].bincount() == count).all()
        parts.append({tuple(row) for row in ids[splits[name]].tolist()})
    assert all(parts[i].isdisjoint(parts[j]) for i in range(3) for j in range(i))
    smoke = banking.prepare(tmp_path, tokenizer, True)
    assert len(smoke[0]) == 24
    assert parts[2].isdisjoint(tuple(row) for row in smoke[0].tolist())
    suffix = tokenizer.encode("\nIntent:", add_special_tokens=False)
    last = mask.sum(1)[:, None] - len(suffix) + torch.arange(len(suffix))
    assert (ids.gather(1, last) == torch.tensor(suffix)).all()


def test_tampered_download(tmp_path):
    (tmp_path / "train.csv").write_text("unrelated data")
    with pytest.raises(ValueError, match="checksum"):
        banking._read(tmp_path, "train")
