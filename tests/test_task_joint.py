import json

import pytest
import torch

from rl.deepseek import lowdim, parallel, task_joint, task_scores
from rl.deepseek.all_layers import AllLayerClassifier
from rl.deepseek.constrained import extras
from rl.deepseek.offload import load_backbone
from tests.test_offload import _stage


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    _stage(tmp_path, monkeypatch)
    model = AllLayerClassifier(*load_backbone(tmp_path, "cpu", 1), classes=2)
    rows = torch.arange(40)
    ids = torch.randint(0, 128, (len(rows), 8))
    ids[:, 0] = rows
    mask = (torch.arange(8) < (5 + rows % 4)[:, None]).long()
    splits = {"train": rows[:24], "val": rows[24:32], "test": rows[32:]}
    return model, (ids, mask, rows % 3, splits, ["a", "b", "c"])


@pytest.mark.parametrize("smoke", [True, False])
def test_paired_native_predictions_and_holdout_isolation(tiny, tmp_path, monkeypatch, smoke):
    model, data = tiny
    ids, mask, labels, splits, classes = data
    folder = tmp_path / "sst2"
    forward = parallel.forward
    seen = []

    def record(models, batches):
        seen.append((models[0].training, set(batches[0][0][:, 0].tolist())))
        return forward(models, batches)

    monkeypatch.setattr(parallel, "forward", record)
    task_joint.run_task(model, "sst2", data, folder, smoke=smoke)
    assert model.cfg.hc_mult == 4
    train = torch.arange(8) if smoke else splits["train"]
    test = torch.arange(12, 16) if smoke else splits["test"]
    assert seen[0] == (False, set(range(12 if smoke else 32)))
    assert seen[1:-3] == [(True, set(train.tolist()))] * (2 if smoke else 4)
    assert seen[-3:] == [(False, set(test.tolist()))] * 3
    scores = lowdim._load(folder / "predictions.pt")
    seeds = [41] if smoke else [41, 42, 43]
    assert scores["seeds"] == seeds
    assert torch.equal(scores["labels"], labels[test])
    assert torch.equal(scores["indices"], test)
    assert set(scores["logits"]) == {"joint", "lora", "transfer"}
    meta = json.loads((folder / "training.json").read_text())
    assert meta["evaluation"] == "native"
    assert meta["first_batch_parity"] and meta["warm_epochs"] == (2 if smoke else 60)
    if not smoke:
        values, _ = task_scores.read_task(tmp_path, "sst2")
        assert values.shape == (8, 3, 3, 2)
    seen_a = []
    for i, seed in enumerate(seeds):
        run = meta["runs"][str(seed)]
        assert run["joint"]["trainable"] == {**run["lora"]["trainable"], "shift": 1}
        assert run["joint"]["steps"][0]["loss"] == run["lora"]["steps"][0]["loss"]
        assert run["lora"]["shift"] == 0 and run["joint"]["shift"] != 0
        assert run["joint"]["updated_sites"] == run["lora"]["updated_sites"] == 9
        assert run["source"]["shift"] == lowdim._load(folder / f"{seed}-source.pt")["shift"]
        saved = {}
        for arm in ("lora", "joint", "transfer"):
            saved[arm] = lowdim._load(folder / f"{seed}-{arm}.pt")
            record = saved[arm]
            assert record["classes"] == classes and record["seed"] == seed
            assert record["condition"] == arm and record["epoch"] == (1 if smoke else 2)
            lowdim.restore(model, record)
            with torch.no_grad():
                logits = model.eval()(ids[test], mask[test])
                torch.testing.assert_close(logits, scores["logits"][arm][i], atol=0, rtol=0)
        for name, p in saved["lora"]["snapshot"].items():
            assert torch.equal(saved["transfer"]["snapshot"][name], p)
        (key,) = extras(model)
        assert saved["transfer"]["snapshot"][key] == run["source"]["shift"]
        first = next(v for k, v in saved["lora"]["snapshot"].items() if k.endswith("lora_a"))
        assert all(not torch.equal(first, other) for other in seen_a)
        seen_a.append(first)


def test_task_reset_matches_clean_run_with_different_head(tiny, tmp_path):
    model, data = tiny
    task_joint.run_task(model, "sst2", data, tmp_path / "a", smoke=True)
    binary = (*data[:2], data[2] % 2, data[3], ["positive", "negative"])
    task_joint.run_task(model, "other", binary, tmp_path / "b", smoke=True)
    task_joint.run_task(model, "sst2", data, tmp_path / "c", smoke=True)
    torch.testing.assert_close(
        lowdim._load(tmp_path / "a/predictions.pt"),
        lowdim._load(tmp_path / "c/predictions.pt"),
        rtol=0,
        atol=0,
    )


def test_detect_first_gradient_divergence_before_joint_update(tiny, tmp_path, monkeypatch):
    model, data = tiny
    original = lowdim._fit

    def fit(models, *args, **kwargs):
        if not kwargs["controls"]:
            # alter the initial gradient without changing initial logits.
            model.classifier.weight.register_hook(lambda g: g + 1.0)
        return original(models, *args, **kwargs)

    monkeypatch.setattr(lowdim, "_fit", fit)
    folder = tmp_path / "bad"
    with pytest.raises(AssertionError):
        task_joint.run_task(model, "trec", data, folder, smoke=True)
    assert not (folder / "41-joint.pt").exists()
    assert not (folder / "predictions.pt").exists()


def test_reject_overlap_before_preparing_features(tiny, tmp_path):
    model, data = tiny
    data[3]["test"][0] = data[3]["train"][0]
    with pytest.raises(ValueError, match="disjoint"):
        task_joint.run_task(model, "sst2", data, tmp_path / "overlap")
    assert not (tmp_path / "overlap").exists()


@pytest.mark.parametrize("smoke", [True, False])
def test_routing_controls_restore_same_starts_and_freeze_shift(tiny, tmp_path, monkeypatch, smoke):
    model, data = tiny
    regular = tmp_path / "regular"
    expanded = tmp_path / "expanded"
    task_joint.run_task(model, "emotion", data, regular, smoke=smoke)
    initial = []
    train = lowdim._fit

    def record(models, *args, **kwargs):
        initial.append([lowdim._snapshot(m) for m in models])
        return train(models, *args, **kwargs)

    monkeypatch.setattr(lowdim, "_fit", record)
    task_joint.run_task(model, "emotion", data, expanded, smoke=smoke, routing_controls=True)
    scores = lowdim._load(expanded / "predictions.pt")
    meta = json.loads((expanded / "training.json").read_text())
    assert meta["first_batch_parity_arms"] == ["lora", "joint", "joint04"]
    assert meta["routing_controls"]["joint04"]["rates"]["shift"] == 0.4
    assert meta["routing_controls"]["fixed6"]["frozen_shift"] == 6
    assert set(scores["logits"]) == {"joint", "lora", "transfer", "joint04", "fixed6"}
    for arm, expected in lowdim._load(regular / "predictions.pt")["logits"].items():
        assert torch.equal(scores["logits"][arm], expected)
    (key,) = extras(model)
    assert len(initial) == 4
    for i, seed in enumerate(scores["seeds"]):
        for j, states in enumerate(initial):
            assert states[i][key].item() == (6 if j == 3 else 0)
            for name, tensor in states[i].items():
                if name != key:
                    assert torch.equal(tensor, initial[0][i][name])
        run = meta["runs"][str(seed)]
        assert run["joint04"]["steps"][0]["shift"] == pytest.approx(
            4 * run["joint"]["steps"][0]["shift"]
        )
        assert run["fixed6"]["trainable"] == run["lora"]["trainable"]
        assert run["fixed6"]["shift"] == 6
        assert all("shift" not in s["grad_norms"] for s in run["fixed6"]["steps"])
        for arm in ("joint04", "fixed6"):
            ckpt = lowdim._load(expanded / f"{seed}-{arm}.pt")
            assert ckpt["condition"] == arm and ckpt["snapshot"][key].item() == run[arm]["shift"]
            lowdim.restore(model, ckpt)
            ix = scores["indices"]
            with torch.no_grad():
                logits = model.eval()(data[0][ix], data[1][ix])
            assert torch.equal(logits, scores["logits"][arm][i])
