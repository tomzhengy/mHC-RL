import json
import math
import sys
from itertools import product

import numpy as np
import pytest
import torch

from rl.deepseek import task_scores as score


def write_sample(root, name, n, shift=0, supplementary=()):
    path = root / name
    path.mkdir(parents=True, exist_ok=True)
    labels = torch.arange(n) % 2
    good = torch.nn.functional.one_hot(labels, 2).float()[None].repeat(3, 1, 1) * 2
    bad = good.flip(-1)
    logits = {"lora": bad, "transfer": good, "joint": good if shift == 1 else bad}
    for arm in supplementary:
        logits[arm] = (good if arm == "fixed6" else logits["joint"]).clone()
    torch.save({"seeds": [41, 42, 43], "labels": labels, "logits": logits}, path / "predictions.pt")
    (root / (name + ".json")).write_text(
        json.dumps({"classes": ["a", "b"], "test": [["sample", x] for x in labels.tolist()]})
    )


def test_exact_matches_exhaustive():
    for weights in [
        [0],
        [1, 1, 1],
        [3, 0, 3, 3],
        [-3, 1, 2, 2, -2, 0],
        [1, -1, 1],
        [-1, 0, 1, -3, 2, 3, -3],
    ]:
        flips = product([-1, 1], repeat=len(weights))
        expected = sum(abs(np.dot(weights, s)) >= abs(sum(weights)) for s in flips) / 2 ** len(
            weights
        )
        assert score.sign_p(weights) == expected
    assert score.sign_p([3, 3, 3]) == 0.25
    assert score.sign_p([3, 0, -3]) == 1.0


def test_holm():
    assert score.holm({"a": 0.02, "b": 0.009, "c": 0.01, "d": 1.0, "e": 0.03}) == pytest.approx(
        {"a": 0.06, "b": 0.045, "c": 0.045, "d": 1.0, "e": 0.06}
    )


def test_cli_equal_weights_and_banking_exclusion(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    for i, k in enumerate(score.TASKS):
        write_sample(tmp_path, k, 10 if i == 0 else 2, int(i == 0))
    out = tmp_path / "test.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["score.py", str(tmp_path), str(out), "--data", str(tmp_path), "--draws", "1000"],
    )
    score.main()
    row = json.loads(out.read_text())
    write_sample(tmp_path, "banking77", 17, 1)
    score.main()
    again = json.loads(out.read_text())
    banking = again.pop("banking77")
    assert banking["metrics"]["joint"]["accuracy"] == 1.0
    assert "holm_p" not in banking["contrasts"]["joint_minus_lora"]["accuracy"]
    assert row == again
    assert row["primary"]["mean"] == pytest.approx(0.2)
    assert row["primary"]["ci95"]["requests"] == pytest.approx([0.2, 0.2])
    assert row["primary"]["ci95"]["requests_seeds"] == pytest.approx([0.2, 0.2])
    assert row["primary"]["ci95"]["tasks_only"] == pytest.approx([0.0, 0.6])
    assert row["overall"]["metrics"]["transfer"]["nll"] == pytest.approx(math.log(1 + math.exp(-2)))
    assert row["overall"]["contrasts"]["joint_minus_lora"]["nll"]["mean"] == pytest.approx(-0.4)
    assert row["overall"]["contrasts"]["joint_minus_transfer"]["accuracy"]["mean"] == pytest.approx(
        -0.8
    )
    assert row["tasks"]["sst2"]["contrasts"]["joint_minus_lora"]["accuracy"]["exact_p"] == 2 / 2**10
    assert row["tasks"]["sst2"]["contrasts"]["joint_minus_lora"]["accuracy"]["holm_p"] == 10 / 2**10


def test_paired_bootstrap():
    rng = np.random.default_rng(1)
    score_arrays = rng.normal(size=(20, 3, 3, 2))
    score_arrays[:, :, 1, :] = score_arrays[:, :, 0, :] + np.array([[1, 2], [2, 3], [3, 4]])
    weights = score.resample_weights(rng, 1000, 3)
    fixed, crossed = score.item_draws(score_arrays, weights, rng)
    assert np.allclose(fixed[:, 1] - fixed[:, 0], [2, 3])
    assert np.allclose(crossed[:, 1] - crossed[:, 0], weights @ np.array([[1, 2], [2, 3], [3, 4]]))


def test_supplementary_panel_preserves_primary_and_excludes_banking(tmp_path):
    write_sample(tmp_path, "banking77", 17, 1)
    for i, name in enumerate(score.TASKS):
        write_sample(tmp_path, name, 10 if not i else 2, int(not i))
    baseline = score.analyze(tmp_path, draws=1000)
    assert "supplementary" not in baseline
    for i, name in enumerate(score.TASKS):
        write_sample(tmp_path, name, 10 if not i else 2, int(not i), score.SUPPLEMENTARY)
    result = score.analyze(tmp_path, draws=1000)
    extra = result.pop("supplementary")
    for name in score.TASKS:
        # adding logits changes the file fingerprint alone.
        for panel in (baseline, result):
            panel["tasks"][name].pop("predictions_sha256")
    assert result == baseline
    assert set(extra["tasks"]) == set(score.TASKS)
    overall = extra["overall"]["contrasts"]
    assert set(overall) == {
        "joint04_minus_lora",
        "fixed6_minus_lora",
        "joint04_minus_joint",
        "fixed6_minus_joint",
        "joint04_minus_fixed6",
    }
    assert overall["joint04_minus_lora"] == result["overall"]["contrasts"]["joint_minus_lora"]
    assert overall["fixed6_minus_lora"]["accuracy"]["mean"] == 1
    assert overall["fixed6_minus_lora"]["nll"]["mean"] == pytest.approx(-2)
    assert overall["joint04_minus_fixed6"]["accuracy"]["mean"] == pytest.approx(-0.8)
    for key in ("joint04_minus_lora", "fixed6_minus_lora"):
        acc = extra["tasks"]["sst2"]["contrasts"][key]["accuracy"]
        assert acc["exact_p"] == 2 / 2**10
        assert acc["holm_p"] == 10 / 2**10
        assert acc["holm_all_25_p"] == 50 / 2**10
    for row in extra["tasks"].values():
        for contrast in row["contrasts"].values():
            acc = contrast["accuracy"]
            assert acc["exact_p"] <= acc["holm_p"] <= acc["holm_all_25_p"] <= 1.0


@pytest.mark.parametrize("arms", [("fixed6",), ("joint04",), ()])
def test_rejects_partial_supplementary_panel(tmp_path, arms):
    for name in score.TASKS:
        write_sample(
            tmp_path, name, 5, supplementary=arms if name == "snli" else score.SUPPLEMENTARY
        )
    with pytest.raises(ValueError, match="supplementary arms"):
        score.analyze(tmp_path, draws=1000)


def test_rejects_nonfinite_supplementary_logits(tmp_path):
    write_sample(tmp_path, "emotion", 6, supplementary=score.SUPPLEMENTARY)
    path = tmp_path / "emotion" / "predictions.pt"
    record = torch.load(path, weights_only=True)
    record["logits"]["fixed6"][0, 0, 0] = torch.nan
    torch.save(record, path)
    with pytest.raises(ValueError, match="nonfinite logits for emotion fixed6"):
        score.read_task(tmp_path, "emotion")


@pytest.mark.parametrize("case", ["seeds", "shape", "labels", "nan", "classes", "dtype"])
def test_rejects_bad_data(tmp_path, case):
    write_sample(tmp_path, "snli", 6, 1)
    p = tmp_path / "snli" / "predictions.pt"
    row = torch.load(p, weights_only=True)
    if case == "seeds":
        row["seeds"] = [41, 43, 42]
    elif case == "labels":
        row["labels"] = 1 - row["labels"]
    elif case == "shape":
        row["logits"]["joint"] = row["logits"]["joint"][:, :-1]
    elif case == "nan":
        row["logits"]["joint"][1, 1, 1] = torch.nan
    elif case == "classes":
        row["logits"]["joint"] = row["logits"]["joint"][:, :, :1]
    elif case == "dtype":
        row["logits"]["joint"] = row["logits"]["joint"].half()
    torch.save(row, p)
    with pytest.raises(ValueError):
        score.read_task(tmp_path, "snli", tmp_path)
