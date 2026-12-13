import json
import math
from copy import deepcopy

import pytest
import torch

from rl.deepseek import lowdim, paired, parallel, stream
from rl.deepseek.all_layers import AllLayerClassifier
from rl.deepseek.constrained import configure, extras
from rl.deepseek.offload import load_backbone
from tests.test_offload import _stage


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    native = _stage(tmp_path, monkeypatch)
    model = AllLayerClassifier(*load_backbone(tmp_path, "cpu", 1), classes=3)
    ids = torch.randint(0, 128, (77, 8))
    rows = torch.arange(len(ids))
    ids[:, 0] = rows
    mask = (torch.arange(8) < (5 + rows % 4)[:, None]).long()
    y = rows % 3
    split = {"train": rows[:65], "val": rows[65:68], "test": rows[68:72]}
    data = ids[:72], mask[:72], y[:72], split, ["a", "b", "c"]
    fresh = ids[72:], mask[72:], y[72:], rows[72:]
    return model, native, data, fresh


def _serial_control(model, seed, data):
    # reuse the original serial training step independently of the parallel probe.
    ids, mask, y, split, names = data
    initial = model.snapshot()
    torch.manual_seed(seed)
    for key, p in model.named_parameters():
        if key.endswith(".lora_a"):
            torch.nn.init.kaiming_uniform_(p, a=math.sqrt(5))
    groups = {k: v for k, v in model.param_groups().items() if k != "mhc"}
    optimizer = torch.optim.AdamW(
        [{"params": ps, "lr": paired.RATES[k]} for k, ps in groups.items()], weight_decay=0
    )
    rng = torch.Generator().manual_seed(seed)
    steps = []
    model.train()
    for _ in range(2):
        tr = split["train"]
        for ix in tr[torch.randperm(len(tr), generator=rng)].split(64):
            _, loss, norms = paired._step(model, groups, optimizer, ids[ix], mask[ix], y[ix])
            steps.append({"loss": loss, "grad_norms": norms})
    saved = {
        "snapshot": model.snapshot(),
        "arm": "lora",
        "revision": stream.REVISION,
        "seed": seed,
        "epoch": 2,
        "classes": names,
    }
    model.restore(initial)
    return saved, steps[:2]


@torch.no_grad()
def _check_capture(cache, model, size):
    n, d = model.cfg.hc_mult, model.cfg.hidden_size
    assert cache["streams"].shape == (size, n, d)
    assert cache["branch"].shape == cache["features"].shape == (size, d)
    residual = cache["streams"][:, None]
    post, mix, _ = model.layers[-1].ffn_hc(residual)
    mixed = post.to(residual.dtype).unsqueeze(-1) * cache["branch"][:, None, None]
    mixed += mix.to(residual.dtype).transpose(-1, -2) @ residual
    assert torch.equal(model.norm(model.head(mixed))[:, 0], cache["features"])


@pytest.mark.parametrize("smoke", [True, False])
def test_probe_train_capture_and_replay(tmp_path, monkeypatch, tiny, smoke):
    model, native, data, fresh = tiny
    ids, mask, y, splits, names = data
    seeds = [41] if smoke else [41, 42]
    heads, controls = {}, []
    for seed in seeds:
        model.classifier.reset_parameters()
        heads[seed] = deepcopy(model.classifier.state_dict())
        controls.append(_serial_control(model, seed, data))
    seen = {True: set(), False: set()}
    forward = parallel.forward

    def record(models, batches):
        for x, _ in batches:
            seen[models[0].training].update(x[:, 0].tolist())
        return forward(models, batches)

    monkeypatch.setattr(parallel, "forward", record)
    lowdim.run(model, data, None if smoke else fresh, heads, controls, tmp_path, smoke=smoke)
    rows = splits["val"] if smoke else splits["test"]
    x, w, labels, indices = (ids[rows], mask[rows], y[rows], rows) if smoke else fresh
    assert seen[True] == set(splits["train"].tolist())
    assert seen[False] == set(rows.tolist()) | set(indices.tolist())
    assert seen[True].isdisjoint(seen[False])
    if not smoke:
        assert not torch.isin(indices, rows).any()
    last = native(x, attention_mask=w, use_cache=False).last_hidden_state
    frozen = torch.load(tmp_path / "suffix/frozen.pt", weights_only=True)
    assert torch.equal(frozen["features"], last[torch.arange(len(x)), w.sum(1) - 1])
    for seed, (control, _) in zip(seeds, controls, strict=True):
        folder = tmp_path / str(seed)
        log = json.loads((folder / "training.json").read_text())
        assert len(log["probe"]) == 2 and len(log["steps"]) == (2 if smoke else 4)
        assert log["trainable"]["mix_bias"] == 6 * model.cfg.hc_mult**2
        assert log["trainable"]["post_scale"] == 6
        saved = torch.load(folder / "both.pt", weights_only=True)
        assert saved["seed"] == seed and saved["epoch"] == (1 if smoke else 2)
        holdout = torch.load(folder / "fresh.pt", weights_only=True)
        test = torch.load(folder / "predictions.pt", weights_only=True)
        assert torch.equal(holdout["indices"], indices) and torch.equal(holdout["labels"], labels)
        assert torch.equal(test["indices"], rows) and torch.equal(test["labels"], y[rows])
        assert set(holdout["logits"]) == {"both", "lora"}
        assert all(v.shape == (len(x), len(names)) for v in holdout["logits"].values())
        assert test["logits"]["both"].shape == (len(rows), len(names))
        with torch.no_grad():
            model.eval()
            lowdim.restore(model, control)
            assert all(not p.count_nonzero() for p in extras(model).values())
            cache = torch.load(tmp_path / "suffix" / f"{seed}.pt", weights_only=True)
            _check_capture(cache, model, len(x))
            assert torch.equal(
                model.classifier(cache["features"].float()), holdout["logits"]["lora"]
            )
            assert torch.equal(model(x, w), holdout["logits"]["lora"])
            lowdim.restore(model, saved)
            assert torch.equal(model(x, w), holdout["logits"]["both"])
            assert torch.equal(model(ids[rows], mask[rows]), test["logits"]["both"])
            assert not torch.equal(holdout["logits"]["both"], holdout["logits"]["lora"])


def test_reject_incomplete_or_invalid_adapters(tiny):
    model, *_ = tiny
    configure(model, "both")
    state = lowdim._snapshot(model)
    key = next(iter(extras(model)))
    ckpt = {"snapshot": state, "arm": "both", "revision": stream.REVISION}
    value = state.pop(key)
    with pytest.raises(ValueError, match="checkpoint keys"):
        lowdim.restore(model, ckpt)
    for invalid in (value[None], value.double(), torch.full_like(value, torch.nan)):
        state[key] = invalid
        with pytest.raises(ValueError, match="invalid adapter"):
            lowdim.restore(model, ckpt)
    legacy = model.snapshot()
    legacy[next(k for k in legacy if k.endswith(".rows"))].add_(1)
    with pytest.raises(ValueError, match="frozen"):
        lowdim.restore(model, dict(ckpt, arm="lora", snapshot=legacy))


def test_reject_missing_post_updates(tmp_path, monkeypatch, tiny):
    model, _, data, _ = tiny
    heads = {41: deepcopy(model.classifier.state_dict())}
    control = {"snapshot": model.snapshot(), "arm": "lora", "revision": stream.REVISION}
    monkeypatch.setitem(lowdim.RATES, "post_scale", 0.0)
    with pytest.raises(ValueError, match="incomplete parameter updates"):
        lowdim.run(model, data, None, heads, [(control, None)], tmp_path, smoke=True)
    assert not (tmp_path / "41/both.pt").exists()


def test_last_ffn_joint_ablation(tmp_path, monkeypatch, tiny):
    model, _, data, fresh = tiny
    heads = {41: deepcopy(model.classifier.state_dict())}
    ref = _serial_control(model, 41, data)
    lowdim.run(model, data, fresh, heads, [ref], tmp_path, last_bias=True)
    saved = lowdim._load(tmp_path / "41" / "last_bias.pt")
    trained = lowdim._load(tmp_path / "41" / "fresh.pt")
    assert set(extras(model)) == {"layers.2.ffn_hc.mix_bias"}
    assert saved["snapshot"]["layers.2.ffn_hc.mix_bias"].count_nonzero()
    configure(model, "last_bias")
    lowdim.restore(model, saved)
    with torch.no_grad():
        assert torch.equal(model.eval()(fresh[0], fresh[1]), trained["logits"]["last_bias"])


@pytest.mark.parametrize("smoke", [True, False])
def test_joint_scalar_updates_one_parameter_and_replays(tmp_path, tiny, smoke):
    model, _, data, fresh = tiny
    seeds = [41] if smoke else [41, 42]
    heads = {seed: deepcopy(model.classifier.state_dict()) for seed in seeds}
    controls = [_serial_control(model, seed, data) for seed in seeds]
    lowdim.run(
        model,
        data,
        None if smoke else fresh,
        heads,
        controls,
        tmp_path,
        joint_scalar=True,
        smoke=smoke,
    )
    key = "layers.2.ffn_hc.shift"
    assert set(extras(model)) == {key}
    ids, mask, labels, splits, _ = data
    val = splits["val"]
    x, w, y, indices = (ids[val], mask[val], labels[val], val) if smoke else fresh
    for seed, (control, _) in zip(seeds, controls, strict=True):
        folder = tmp_path / str(seed)
        saved = lowdim._load(folder / "joint_scalar.pt")
        assert saved["pair"] == [1, 4] and saved["epoch"] == (1 if smoke else 2)
        assert set(saved["snapshot"]) == set(lowdim._adapters(model)) | {key}
        log = json.loads((folder / "training.json").read_text())
        assert set(log["trainable"]) == {"lora", "classifier", "shift"}
        assert log["trainable"]["shift"] == 1
        assert log["updated_sites"] == {"lora_b": 9, "shift": 1}
        assert len(log["steps"]) == (2 if smoke else 4)
        assert abs(log["steps"][0]["shift"]) == pytest.approx(0.1, abs=1e-4)
        assert saved["snapshot"][key].item() == log["steps"][-1]["shift"]
        assert log["steps"][0]["loss"] == log["probe"][0]["loss"]
        for group in ("classifier", "lora"):
            assert log["steps"][0]["grad_norms"][group] == log["probe"][0]["grad_norms"][group]
        result = lowdim._load(folder / "fresh.pt")
        assert torch.equal(result["labels"], y) and torch.equal(result["indices"], indices)
        assert set(result["logits"]) == {"joint_scalar"}
        with torch.no_grad():
            configure(model, "joint_scalar", pair=(1, 3))
            with pytest.raises(ValueError, match="stream pair"):
                lowdim.restore(model, saved)
            configure(model, "joint_scalar")
            with pytest.raises(ValueError, match="stream pair"):
                lowdim.restore(model, dict(saved, pair=[1, 3]))
            lowdim.restore(model, saved)
            assert torch.equal(model.eval()(x, w), result["logits"]["joint_scalar"])
            lowdim.restore(model, control)
            assert extras(model)[key].item() == 0


def test_transferred_pair_replays_on_full_classifier(tiny):
    from rl.deepseek.suffix_bias import PairShift, transfer_shift

    model, _, data, _ = tiny
    model.eval()
    layer = model.layers[-1].ffn_hc
    n = model.cfg.hc_mult
    weights = {
        "hc_fn": layer.fn.detach().clone(),
        "hc_base": layer.base.detach().clone(),
        "head_base": torch.zeros(n),
    }
    ref = {"arm": "lora", "revision": stream.REVISION, "snapshot": model.snapshot()}
    delta = PairShift(n, (1, n)).direction * 6.0
    trial = {"pair": [1, n], "shift": 6.0, "weights": {"hc_base": weights["hc_base"] + delta}}
    packed = transfer_shift(ref, trial, weights)
    with torch.no_grad():
        layer.base.copy_(trial["weights"]["hc_base"])
        expected = model(data[0][:4], data[1][:4])
        layer.base.copy_(weights["hc_base"])
        configure(model, "last_bias")
        lowdim.restore(model, packed)
        torch.testing.assert_close(model(data[0][:4], data[1][:4]), expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="reconstruct"):
        transfer_shift(ref, dict(trial, shift=5.0), weights)
