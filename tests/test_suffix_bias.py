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


def test_one_scalar_controls_both_directions_and_keeps_gates_fixed():
    import pytest

    for invalid in [(0, 1), (1, 1), (3, 2), (1, 5)]:
        with pytest.raises(ValueError):
            suffix_bias.PairShift(4, invalid)
    update = suffix_bias.PairShift(4, (1, 4))
    base = torch.randn(24)
    torch.testing.assert_close(update(base), base, atol=0, rtol=0)
    with torch.no_grad():
        update.shift.fill_(2.0)
    expected = base.clone()
    expected[[8, 23]] -= 2
    expected[[11, 20]] += 2
    torch.testing.assert_close(update(base), expected, atol=0, rtol=0)


def test_frozen_classifier_fits_exactly_one_scalar():
    cache, _, _ = _native()
    weights = {k: v for k, v in cache.items() if k not in ("streams", "branch", "features")}
    head = torch.nn.Linear(12, 3).state_dict()
    model, groups = suffix_bias._classifier(weights, head, 0.1, (1, 4), True)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 1
    assert len(groups) == 1 and len(groups[0]["params"]) == 1
    labels = torch.arange(24) % 3
    splits = {"train": torch.arange(12), "val": torch.arange(12, 18)}
    fitted, _ = suffix_bias.fit_grid(weights, {41: head}, cache, labels, splits, (1, 4), True)
    for arms in fitted.values():
        torch.testing.assert_close(arms[41]["classifier"], head, atol=0, rtol=0)
    torch.testing.assert_close(fitted["control"][41]["weights"], weights, atol=0, rtol=0)
    state = fitted["bias"][41]
    assert state["pair"] == [1, 4] and state["shift"] != 0
    assert (state["weights"]["hc_base"] != weights["hc_base"]).sum() == 4


def test_exact_p_keeps_seeds_paired_and_holm_is_monotone():
    from rl.deepseek import pair_sweep

    # two identical seeds with three wins have three independent signs.
    assert pair_sweep._exact_p(torch.ones(2, 3, dtype=torch.long)) == 0.25
    assert pair_sweep._exact_p(torch.tensor([[1, -1], [1, -1]])) == 1.0
    assert pair_sweep._exact_p(torch.tensor([[1, 1, 1], [1, 0, 0]])) == 0.25
    cases = [{"exact_p": v} for v in (0.125, 0.0625, 0.0625, 1.0)]
    pair_sweep._holm(cases)
    assert [x["holm_p"] for x in cases] == [0.25, 0.25, 0.25, 1.0]
