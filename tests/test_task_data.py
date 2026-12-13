import hashlib
import json
import random
import sys
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rl.deepseek import task_data as data


class _Tokenizer:
    def __init__(self, alias=False):
        self.alias = alias

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        if self.alias:
            text = text.replace("abbreviated", "expanded")
        return SimpleNamespace(ids=list(text.encode()))


def _parquet(path, rows, names):
    features = {"label": {"names": names}}
    schema = {b"huggingface": json.dumps({"info": {"features": features}}).encode()}
    pq.write_table(pa.Table.from_pylist(rows).replace_schema_metadata(schema), path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_offline_cli_replay(tmp_path, monkeypatch):
    names = ["positive", "negative"]
    hold = [
        {"sentence": text, "label": y}
        for text, y in [
            ("This belongs in the holdout", 0),
            ("a phrase with expanded words", 1),
            ("too short", 1),
            ("long " * 12, 0),
            ("this sample has no label", -1),
        ]
    ]
    train = [
        {"sentence": f"class {j} sample number {i}", "label": j} for i in range(4) for j in range(2)
    ]
    # normalized text and one tokenizer each catch a distinct training collision.
    train.extend(
        [
            {"sentence": "Ｔhis  belongs IN the holdout", "label": 0},
            {"sentence": "a phrase with abbreviated words", "label": 1},
        ]
    )
    spec = data.SOURCES["sst2"]._replace(
        train_sha256=_parquet(tmp_path / "sst2-train.parquet", train, names),
        test_sha256=_parquet(tmp_path / "sst2-test.parquet", hold, names),
    )
    monkeypatch.setattr(data, "SOURCES", {"sst2": spec})
    monkeypatch.setattr(data, "TRAIN", 6)
    monkeypatch.setattr(data, "VAL", 2)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["task_data", "--output", str(out), "--raw", str(tmp_path)])

    def cached(model, filename, revision, local_files_only):
        assert local_files_only and filename == "tokenizer.json"
        assert data.TOKENIZERS[model] == revision
        return model

    monkeypatch.setattr(data, "hf_hub_download", cached)
    monkeypatch.setattr(
        data,
        "Tokenizer",
        SimpleNamespace(from_file=lambda model: _Tokenizer(model.startswith("Calandracas"))),
    )
    data.main()
    path = out / "sst2.json"
    initial = path.read_bytes()
    payload = json.loads(initial)
    assert payload["classes"] == names
    assert sorted(payload["test"]) == sorted([[r["sentence"], r["label"]] for r in hold[:2]])
    assert sorted(payload["train"] + payload["val"]) == sorted(
        [[r["sentence"], r["label"]] for r in train[:8]]
    )
    meta = payload["metadata"]
    assert meta["label_counts"] == {"test": [1, 1], "val": [1, 1], "train": [3, 3]}
    assert meta["test_source"] == "validation"
    assert not set(meta["row_ids"]["train"]) & set(meta["row_ids"]["val"])
    data.main()
    assert path.read_bytes() == initial


def test_snli_groups_by_premise():
    rows = pa.table(
        {
            "premise": ["A person", "a   PERSON", "A bird"],
            "hypothesis": ["Standing", "Running", "Flying"],
            "label": [0, 1, 1],
        }
    )
    sampled = list(
        data._eligible("snli", rows, "label", [_Tokenizer()], random.Random(7), set(), [set()], 2)
    )
    assert len(sampled) == 2
    assert all(row[1].startswith("Premise: ") and "\nHypothesis: " in row[1] for row in sampled)
    assert sum("person" in row[1].lower() for row in sampled) == 1


def test_balanced_redistributes_and_rejects_exhausted_pools():
    rng = random.Random(7)
    buckets = [[0], [1] * 4, [2] * 4]
    assert sorted(data._balanced(buckets, 7, rng)) == [0, 1, 1, 1, 2, 2, 2]
    with pytest.raises(ValueError, match="insufficient"):
        data._balanced(buckets, 3, rng)


def test_reject_modified_parquet_for_online_and_offline_sources(tmp_path, monkeypatch):
    file = tmp_path / "trec-test.parquet"
    file.write_bytes(b"wrong content")

    def download(repo, filename, repo_type, revision):
        assert repo == "CogComp/trec" and filename == "default/test/0000.parquet"
        assert repo_type == "dataset" and revision == data.SOURCES["trec"].revision
        return str(file)

    monkeypatch.setattr(data, "hf_hub_download", download)
    for raw in (None, tmp_path):
        with pytest.raises(ValueError, match="checksum"):
            data._source("trec", "test", raw)
