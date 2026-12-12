import json
import sys

import pytest

from rl.deepseek import run


def test_run_and_classify(tmp_path, monkeypatch, capsys):
    base = [
        "run",
        "--model",
        "pilot",
        "--device",
        "cpu",
        "--output",
        str(tmp_path / "out"),
        "--workdir",
        str(tmp_path / "cache"),
    ]
    monkeypatch.setattr(sys, "argv", base + ["--smoke"])
    run.main()
    saved = json.loads((tmp_path / "out/summary.json").read_text())
    assert saved["smoke"] and saved["recipe"]["epochs"] == 2
    assert saved["split_sizes"] == {"train": 12, "val": 4, "test": 8}
    assert saved["arms"]["mix"]["runs"][0]["mix_update_l2"] > 0
    with pytest.raises(SystemExit):
        run.main()
    monkeypatch.setattr(
        sys,
        "argv",
        base + ["--text", "where is my new card?", "--checkpoint", str(tmp_path / "out/mix-41.pt")],
    )
    run.main()
    prediction = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert len(prediction) == 1 and prediction[0] in saved["classes"]


@pytest.mark.parametrize(
    "options",
    [
        ["--epochs", "0"],
        ["--epochs", "1", "--smoke"],
        ["--text", "query"],
        ["--checkpoint", "wrong"],
    ],
)
def test_reject_bad_combinations_before_loading(options, monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["run", "--model", "flash", "--output", ".", "--workdir", ".", *options]
    )
    with pytest.raises(SystemExit):
        run.main()
