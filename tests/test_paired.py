import hashlib
import json

import pytest
import torch

from rl.deepseek import banking, paired, stream
from rl.deepseek.all_layers import AllLayerClassifier
from rl.deepseek.offload import load_backbone
from tests.test_offload import _stage


@pytest.mark.parametrize("smoke", [True, False])
def test_full_pair_selection_and_replay(tmp_path, monkeypatch, smoke):
    _stage(tmp_path, monkeypatch)
    model = AllLayerClassifier(*load_backbone(tmp_path, "cpu", 2), classes=3)
    ids = torch.randint(0, 128, (16, 12))
    splits = {"train": torch.arange(8), "val": torch.arange(8, 12), "test": torch.arange(12, 16)}
    mask = torch.ones_like(ids)
    labels = torch.arange(16) % 3
    data = ids, mask, labels, splits, ["a", "b", "c"]
    initial = model.snapshot()
    output = tmp_path / "run"
    saved = paired.train_pair(model, data, output, 41, 2, 3, 2, smoke=smoke)
    for key, value in model.snapshot().items():
        assert torch.equal(value, initial[key])
    metrics = json.loads((output / "metrics.json").read_text())
    assert torch.equal(saved["indices"], splits["val"][-2:] if smoke else splits["test"])
    for arm, entry in metrics.items():
        assert len(entry["history"]) == (1 if smoke else 2)
        assert len(entry["history"][0]["steps"]) == (2 if smoke else 3)
        sites = entry["updated_sites"]
        assert sites["lora_b"] == 9
        assert sites["post"] == (6 if arm == "joint" else 0)
        # identical input streams at the first attention block can yield zero mixing gradient.
        assert sites["mix"] in ((5, 6) if arm == "joint" else (0,))
        selected = torch.load(output / f"{arm}.pt", weights_only=True)
        assert selected["epoch"] == min(entry["history"], key=lambda h: h["val"]["nll"])["epoch"]
        model.restore(selected["snapshot"])
        torch.testing.assert_close(
            paired._evaluate(model, ids, mask, saved["indices"], 2), saved["logits"][arm]
        )
    with pytest.raises(FileExistsError):
        paired.train_pair(model, data, output, 41, 1, 2, 2)
    splits["train"][0] = 12
    with pytest.raises(ValueError, match="nonoverlapping"):
        paired.train_pair(model, data, output, 41, 1, 2, 2)


def test_bootstrap_uses_paired_items():
    labels = torch.arange(2)
    a, b = torch.eye(2), torch.eye(2).flip(0)
    predictions = [
        {"labels": labels, "logits": {"lora": a, "joint": b}},
        {"labels": labels, "logits": {"lora": b, "joint": a}},
    ]
    comparison = paired._compare(predictions)
    assert comparison["per_seed_delta"] == [-1.0, 1.0]
    assert comparison["paired_item_ci95"] == [0.0, 0.0]


def test_starting_classifier_must_match_prompts_and_names(tmp_path):
    digest = hashlib.sha256(b"dataset").hexdigest()
    info = {
        "model": stream.MODEL_ID,
        "revision": stream.REVISION,
        "dataset_revision": banking.DATA_REVISION,
        "prompt_sha256": digest,
        "classes": ["a", "b"],
        "smoke": False,
        "arms": {"head": {"runs": [{"seed": 41, "checkpoint": "head-41.pt"}]}},
    }
    (tmp_path / "summary.json").write_text(json.dumps(info))
    torch.save(
        {"arm": "head", "classes": 2, "classifier": {"bias": torch.ones(2)}},
        tmp_path / "head-41.pt",
    )
    assert paired._warm_start(tmp_path, 41, ["a", "b"], digest)["bias"].sum() == 2.0
    with pytest.raises(ValueError, match="classes"):
        paired._warm_start(tmp_path, 41, ["b", "a"], digest)
    with pytest.raises(ValueError, match="prompt_sha256"):
        paired._warm_start(tmp_path, 41, ["a", "b"], "wrong")
