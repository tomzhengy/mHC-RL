import hashlib
import json
import math
import sys

import pytest
import torch

from rl.deepseek import assess, banking, stream


@pytest.fixture
def runs(tmp_path, monkeypatch):
    output, reference = tmp_path / "new", tmp_path / "old"
    ids = torch.arange(8).reshape(4, 2)
    mask = torch.ones_like(ids)
    splits = {"train": torch.tensor([0]), "val": torch.tensor([1]), "test": torch.tensor([2, 3])}
    labels, indices = torch.tensor([0, 1]), torch.tensor([10, 5])
    names = ["a", "b"]
    for name in banking.DIGESTS:
        (tmp_path / f"{name}.csv").touch()
    monkeypatch.setattr(
        banking, "prepare", lambda *args: (ids, mask, labels.repeat(2), splits, names)
    )
    monkeypatch.setattr(banking, "fresh", lambda *args: (ids[:2] + 20, mask[:2], labels, indices))
    common = {
        "model": stream.MODEL_ID,
        "revision": stream.REVISION,
        "dataset_revision": banking.DATA_REVISION,
        "classes": names,
        "smoke": False,
        "seeds": [41, 42],
        "split_sizes": {"train": 1, "val": 1, "test": 2},
        "prompt_sha256": hashlib.sha256(ids.numpy().tobytes() + mask.numpy().tobytes()).hexdigest(),
    }
    extra = {
        "fresh_rows_hash": hashlib.sha256(indices.numpy().tobytes()).hexdigest(),
        "fresh_size": 2,
        "fresh_sampling_seed": 20261212,
        "epochs": 2,
    }
    perfect = torch.eye(2)
    wrong = perfect.flip(0)
    for root, recipe in ((reference, common), (output, common | extra)):
        root.mkdir()
        (root / "recipe.json").write_text(json.dumps(recipe))
    for seed in common["seeds"]:
        new, prior = output / str(seed), reference / str(seed)
        new.mkdir()
        prior.mkdir()
        logits = (
            {"lora": wrong, "both": perfect} if seed == 41 else {"lora": perfect, "both": wrong}
        )
        torch.save({"labels": labels, "indices": indices, "logits": logits}, new / "fresh.pt")
        test = {"labels": labels, "indices": splits["test"]}
        torch.save({**test, "logits": {"lora": perfect, "joint": wrong}}, prior / "predictions.pt")
        torch.save({**test, "logits": {"both": wrong}}, new / "predictions.pt")
    return output, reference, tmp_path


@pytest.mark.parametrize("primary_only", [True, False])
def test_cli_pairing_and_reused_test(runs, primary_only, monkeypatch, capsys):
    output, reference, data = runs
    argv = ["assess", "--output", str(output), "--data", str(data)]
    if primary_only:
        argv += ["--fresh-only"]
    else:
        argv += ["--reference", str(reference), "--weights", str(data)]

    def offline(source, **kwargs):
        assert source == (stream.MODEL_ID if primary_only else data)
        assert kwargs["local_files_only"] and kwargs["revision"] == stream.REVISION

    monkeypatch.setattr(assess.AutoTokenizer, "from_pretrained", offline)
    monkeypatch.setattr(sys, "argv", argv)
    assess.main()
    report = json.loads(capsys.readouterr().out)
    fresh = report["fresh"]
    assert [s["seed"] for s in fresh["per_seed"]] == [41, 42]
    assert [s["delta"]["accuracy"] for s in fresh["per_seed"]] == [1, -1]
    assert fresh["paired_accuracy_delta_ci95"] == [0.0, 0.0]
    assert fresh["mean"]["delta"] == {"accuracy": 0, "nll": 0, "macro_f1": 0}
    assert fresh["per_seed"][0]["both"]["nll"] == pytest.approx(math.log1p(math.exp(-1)))
    if primary_only:
        assert "official_secondary" not in report
    else:
        old = report["official_secondary"]
        assert old["paired_accuracy_delta_ci95"] == [-1, -1]
        assert old["mean"]["delta"] == pytest.approx({"accuracy": -1, "macro_f1": -1, "nll": 1})


@pytest.mark.parametrize(
    "source,key,value",
    [
        (0, "smoke", True),
        (0, "fresh_rows_hash", "bad"),
        (0, "fresh_sampling_seed", 1),
        (0, "seeds", [41, 41]),
        (1, "seeds", [41]),
        (1, "prompt_sha256", "bad"),
        (1, "classes", ["b", "a"]),
    ],
)
def test_mismatched_recipes(runs, source, key, value):
    path = runs[source] / "recipe.json"
    bad = json.loads(path.read_text())
    bad[key] = value
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="seed" if key == "seeds" else key):
        assess.assess(*runs, None)


@pytest.mark.parametrize(
    "source,filename,key",
    [
        (0, "fresh.pt", "labels"),
        (0, "fresh.pt", "indices"),
        (0, "fresh.pt", "nonfinite"),
        (0, "predictions.pt", "indices"),
        (1, "predictions.pt", "labels"),
        (1, "predictions.pt", "invalid"),
    ],
)
def test_misaligned_rows_and_invalid_logits(runs, source, filename, key):
    path = runs[source] / "42" / filename
    data = torch.load(path, weights_only=True)
    if key == "nonfinite":
        data["logits"]["both"][0, 0] = torch.nan
    elif key == "invalid":
        data["logits"]["lora"] = torch.zeros(2, 3)
    else:
        data[key] = data[key].flip(0)
    torch.save(data, path)
    with pytest.raises(ValueError, match=key):
        assess.assess(*runs, None)


def test_last_bias_uses_paired_control_and_checks_seeds(runs):
    source, _, data = runs
    root = data / "last"
    root.mkdir()
    recipe = json.loads((source / "recipe.json").read_text())
    recipe["arm"] = "last_bias"
    for seed in recipe["seeds"]:
        record = torch.load(source / str(seed) / "fresh.pt", weights_only=True)
        record["logits"] = {"last_bias": record["logits"]["lora"]}
        (root / str(seed)).mkdir()
        torch.save(record, root / str(seed) / "fresh.pt")
    (root / "recipe.json").write_text(json.dumps(recipe))
    out = assess.assess(*runs, None, last_bias=root)["fresh_last_bias_exploratory"]
    assert out["mean"]["last_bias"] == out["mean"]["lora"]
    assert out["paired_accuracy_delta_ci95"] == [0, 0]
    recipe["seeds"].pop()
    (root / "recipe.json").write_text(json.dumps(recipe))
    with pytest.raises(ValueError, match="unpaired"):
        assess.assess(*runs, None, last_bias=root)
