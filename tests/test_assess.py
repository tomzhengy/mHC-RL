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


@pytest.mark.parametrize("arm", ["last_bias", "joint_scalar"])
def test_ablation_uses_paired_control_and_checks_seeds(runs, arm):
    source, _, data = runs
    root = data / "last"
    root.mkdir()
    recipe = json.loads((source / "recipe.json").read_text())
    recipe["arm"] = arm
    if arm == "joint_scalar":
        recipe.update(pair=[1, 4], lr={"lora": 5e-5, "classifier": 1e-4, "shift": 0.1})
    for seed in recipe["seeds"]:
        record = torch.load(source / str(seed) / "fresh.pt", weights_only=True)
        record["logits"] = {arm: record["logits"]["lora"]}
        (root / str(seed)).mkdir()
        torch.save(record, root / str(seed) / "fresh.pt")
    (root / "recipe.json").write_text(json.dumps(recipe))
    out = assess.assess(*runs, None, **{arm: root})[f"fresh_{arm}_exploratory"]
    assert out["mean"][arm] == out["mean"]["lora"]
    assert out["paired_accuracy_delta_ci95"] == [0, 0]
    if arm == "joint_scalar":
        (root / "recipe.json").write_text(json.dumps(dict(recipe, pair=[2, 3])))
        with pytest.raises(ValueError, match="pair"):
            assess.assess(*runs, None, joint_scalar=root)
    recipe["seeds"].pop()
    (root / "recipe.json").write_text(json.dumps(recipe))
    with pytest.raises(ValueError, match="unpaired"):
        assess.assess(*runs, None, **{arm: root})


def test_direct_joint_minus_transfer_pairing_and_control_replay(runs):
    output, _, data = runs
    joint, transferred = data / "joint", data / "transfer"
    transferred.mkdir()
    joint.mkdir()
    with pytest.raises(ValueError, match="requires joint"):
        assess.assess(*runs, None, transfer=transferred)
    recipe = json.loads((output / "recipe.json").read_text())
    recipe.update(
        arm="joint_scalar", pair=[1, 4], lr={"lora": 5e-5, "classifier": 1e-4, "shift": 0.1}
    )
    (joint / "recipe.json").write_text(json.dumps(recipe))
    info = {"pair": [1, 4], "selected_rate": 0.1, "freeze_head": False}
    (transferred / "summary.json").write_text(json.dumps(info))
    controls = []
    for seed in recipe["seeds"]:
        run = torch.load(output / str(seed) / "fresh.pt", weights_only=True)
        controls.append(run["logits"]["lora"])
        run["logits"] = {"joint_scalar": torch.eye(2)}
        (joint / str(seed)).mkdir()
        torch.save(run, joint / str(seed) / "fresh.pt")
    transfer_scores = torch.eye(2).flip(0).repeat(2, 1, 1)
    run.update(
        logits={"lora": torch.stack(controls), "transfer": transfer_scores}, seeds=recipe["seeds"]
    )
    path = transferred / "predictions.pt"
    torch.save(run, path)
    kwargs = {"joint_scalar": joint, "transfer": transferred}
    result = assess.assess(*runs, None, **kwargs)
    assert result["fresh_joint_scalar_exploratory"]["mean"]["delta"]["accuracy"] == 0.5
    direct = result["fresh_joint_minus_transfer_exploratory"]
    assert direct["mean"]["delta"]["accuracy"] == 1
    assert direct["paired_accuracy_delta_ci95"] == [1, 1]
    torch.save(dict(run, seeds=[42, 41]), path)
    with pytest.raises(ValueError, match="seed order"):
        assess.assess(*runs, None, **kwargs)
    run["logits"]["lora"][0] *= 2
    torch.save(run, path)
    with pytest.raises(ValueError, match="transfer control"):
        assess.assess(*runs, None, **kwargs)
