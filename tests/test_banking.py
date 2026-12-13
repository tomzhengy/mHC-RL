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


def test_fresh_split_is_stable_and_disjoint(tmp_path):
    tokenizer = AutoTokenizer.from_pretrained(stream.MODEL_ID, revision=stream.REVISION)
    ids, mask, y, indices = banking.fresh(tmp_path, tokenizer)
    assert len(set(indices.tolist())) == 3072
    assert indices[:5].tolist() == [2729, 9838, 3070, 2867, 978]
    assert len(y.bincount()) == 77 and y.bincount().min() > 0
    names, records, _, pool, offset = banking._pool(tmp_path, tokenizer)
    rows = (indices + offset).tolist()
    assert [names[i] for i in y] == [records[i][1] for i in rows]
    assert (ids[mask == 0] == tokenizer.pad_token_id).all()
    fresh_texts = {" ".join(records[i][0].casefold().split()) for i in rows}
    assert len(fresh_texts) == len(indices)
    fresh_ids = set(map(tuple, ids.tolist()))
    assert len(fresh_ids) == len(indices)
    for smoke in (False, True):
        used = banking._select(pool, names[:4] if smoke else names, offset, smoke)
        other = banking.prepare(tmp_path, tokenizer, smoke)[0]
        assert fresh_ids.isdisjoint(map(tuple, other.tolist()))
        for split in used.values():
            assert fresh_texts.isdisjoint(" ".join(records[i][0].casefold().split()) for i in split)
