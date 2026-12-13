import torch

from rl.deepseek import suffix_bias, tune
from tests.test_tune import _native


def test_fit_leaves_pre_post_and_projection_fixed(tmp_path):
    cache, _, _ = _native()
    weights = {k: v for k, v in cache.items() if k not in ("streams", "branch", "features")}
    labels = torch.arange(24) % 3
    splits = {"train": torch.arange(12), "val": torch.arange(12, 18), "test": torch.arange(18, 24)}
    heads = {seed: torch.nn.Linear(12, 3).state_dict() for seed in [41, 42]}
    selected, losses = suffix_bias.fit_grid(weights, heads, cache, labels, splits)
    assert len(losses) == len(suffix_bias.GRID) + 1
    altered = labels.clone()
    altered[18:] = (altered[18:] + 1) % 3
    other, _ = suffix_bias.fit_grid(weights, heads, cache, altered, splits)
    for arm, runs in selected.items():
        for seed, state in runs.items():
            for k in ("weights", "classifier", "lr", "epoch", "val_nll"):
                torch.testing.assert_close(state[k], other[arm][seed][k], rtol=0, atol=0)
            assert state["lr"] == (0 if arm == "control" else min(suffix_bias.GRID, key=losses.get))
            for key, value in weights.items():
                changed = state["weights"][key]
                if key == "hc_base" and arm == "bias":
                    assert torch.equal(changed[:8], value[:8])
                    assert not torch.equal(changed[8:], value[8:])
                else:
                    assert torch.equal(value, changed)
            path = tmp_path / f"{arm}-{seed}.pt"
            torch.save(state, path)
            model = tune.load_model(path)
            val = splits["val"]
            scores = suffix_bias._score(model, cache, val)
            loss = torch.nn.functional.cross_entropy(scores, labels[val]).item()
            assert loss == state["val_nll"]
