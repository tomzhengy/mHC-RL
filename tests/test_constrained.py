import pytest
import torch
from torch.nn import functional as F

from rl.deepseek.all_layers import AllLayerClassifier
from rl.deepseek.constrained import configure, extras
from tests.test_stream import _tiny_checkpoint


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    base = _tiny_checkpoint(tmp_path, monkeypatch)
    # use nonuniform native biases and scales so that overwriting a slice is detectable.
    with torch.no_grad():
        for layer in base.layers:
            for hc in (layer.attn_hc, layer.ffn_hc):
                hc.base.normal_(std=0.25)
                hc.scale.uniform_(0.1, 0.8)
    model = AllLayerClassifier(
        base.config, base.embed_tokens.weight, base.layers, base.hc_head, base.norm, classes=3
    )
    ids = torch.randint(0, 64, (4, 11))
    mask = (torch.arange(11) < torch.tensor([11, 8, 5, 3])[:, None]).long()
    return model, ids, mask


@pytest.mark.parametrize(
    "mode,depth,keys",
    [
        ("lora", None, ()),
        ("mix_bias", 2, ("mix_bias",)),
        ("post_scale", 1, ("post_scale",)),
        ("both", None, ("mix_bias", "post_scale")),
    ],
)
def test_native_parity_depth_and_isolation(tiny, mode, depth, keys):
    model, ids, mask = tiny
    n = model.cfg.hc_mult
    depth = depth or len(model.layers)
    initial = model.snapshot()
    native = model.eval()(ids, mask)
    model.set_mhc(True)
    groups = configure(model, mode, depth)
    assert set(groups) == set(keys)
    assert extras(model).keys() == {
        f"layers.{i}.{side}.{key}"
        for i in range(len(model.layers) - depth, len(model.layers))
        for side in ("attn_hc", "ffn_hc")
        for key in keys
    }
    assert set(extras(model).values()) == {p for params in groups.values() for p in params}
    for key, params in groups.items():
        assert len(params) == 2 * depth
        for p in params:
            assert p.shape == ((n * n,) if key == "mix_bias" else (1,))
            assert p.dtype == torch.float32 and p.requires_grad and not p.count_nonzero()
    standard = model.param_groups()
    assert {p for p in model.parameters() if p.requires_grad} == {
        *standard["lora"],
        *standard["classifier"],
        *extras(model).values(),
    }
    torch.testing.assert_close(model(ids, mask), native, rtol=0, atol=0)
    torch.testing.assert_close(model.snapshot(), initial, rtol=0, atol=0)


def test_checkpointed_gradients_match_native_slices(tiny):
    model, ids, mask = tiny
    model.train()
    labels = torch.tensor([0, 1, 1, 2])
    modules = {
        f"layers.{i}.{side}": getattr(layer, side)
        for i, layer in enumerate(model.layers)
        for side in ("attn_hc", "ffn_hc")
    }
    for hc in modules.values():
        hc.base.requires_grad_(True)
        hc.scale.requires_grad_(True)
    model.checkpointed = False
    F.cross_entropy(model(ids, mask), labels).backward()
    expected = {}
    for name, hc in modules.items():
        expected[name + ".mix_bias"] = hc.base.grad[2 * hc.hc_mult :].clone()
        expected[name + ".post_scale"] = hc.scale.grad[1:2].clone()
    configure(model, "both")
    model.checkpointed = True
    F.cross_entropy(model(ids, mask), labels).backward()
    for name, p in extras(model).items():
        torch.testing.assert_close(p.grad, expected[name], rtol=0, atol=0)
        assert torch.isfinite(p.grad).all()
        # initial streams are identical, making first-layer attention mixing redundant.
        if name != "layers.0.attn_hc.mix_bias":
            assert p.grad.norm() > 0
    for hc in modules.values():
        assert hc.parametrizations.fn[0].rows.grad is None
        assert hc.parametrizations.base.original.grad is None
        assert hc.parametrizations.scale.original.grad is None


@pytest.mark.parametrize("pair", [(1, 4), (1, 3)])
def test_joint_scalar_gradient_matches_native_direction(tiny, pair):
    model, ids, mask = tiny
    model.train()
    labels = torch.tensor([0, 1, 1, 2])
    hc = model.layers[-1].ffn_hc
    native = hc.base.detach().clone()
    hc.base.requires_grad_(True)
    original = model(ids, mask)
    F.cross_entropy(original, labels).backward()
    n = hc.hc_mult
    i, j = (x - 1 for x in pair)
    grad = hc.base.grad[2 * n :].view(n, n)
    expected = grad[i, j] + grad[j, i] - grad[i, i] - grad[j, j]
    model.zero_grad(set_to_none=True)
    groups = configure(model, "joint_scalar", pair=pair)
    (shift,) = groups["shift"]
    assert extras(model) == {"layers.2.ffn_hc.shift": shift}
    assert shift.ndim == 0 and shift.item() == 0 and shift.requires_grad
    logits = model(ids, mask)
    torch.testing.assert_close(logits, original, rtol=0, atol=0)
    F.cross_entropy(logits, labels).backward()
    torch.testing.assert_close(shift.grad, expected, atol=1e-8, rtol=1e-5)
    assert shift.grad != 0 and hc.parametrizations.base.original.grad is None
    with torch.no_grad():
        shift.fill_(0.5)
    target = native.clone()
    matrix = target[2 * n :].view(n, n)
    matrix[i, j] += 0.5
    matrix[j, i] += 0.5
    matrix[i, i] -= 0.5
    matrix[j, j] -= 0.5
    assert torch.equal(hc.base, target)
    with pytest.raises(ValueError):
        configure(model, "joint_scalar", pair=(1, n + 1))
    assert torch.equal(hc.base, target)
    configure(model, "lora")
    assert not extras(model) and torch.equal(hc.base, native)


def test_optimizer_reset_and_checkpoint_replay(tiny, tmp_path):
    model, ids, mask = tiny
    model.eval()
    initial = model.snapshot()
    native = model(ids, mask).detach()
    last = model.layers[-1].ffn_hc
    old_base, old_scale, old_fn = (x.detach().clone() for x in (last.base, last.scale, last.fn))
    configure(model, "both", 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.05, weight_decay=0.2)
    model.train()
    F.cross_entropy(model(ids, mask), torch.tensor([0, 1, 1, 2])).backward()
    optimizer.step()
    model.eval()
    trained = model(ids, mask).detach()
    assert not torch.equal(trained, native)
    assert torch.equal(last.fn, old_fn)
    assert torch.equal(last.base[:8], old_base[:8]) and not torch.equal(last.base[8:], old_base[8:])
    assert torch.equal(last.scale[[0, 2]], old_scale[[0, 2]]) and last.scale[1] != old_scale[1]
    path = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "snapshot": model.snapshot(),
            "extra": {k: p.detach().cpu().clone() for k, p in extras(model).items()},
        },
        path,
    )
    previous = extras(model)
    configure(model, "post_scale", 1)
    assert all(not p.requires_grad and p.grad is None for p in previous.values())
    assert all(not p.count_nonzero() for p in extras(model).values())
    assert torch.equal(last.base, old_base) and torch.equal(last.scale, old_scale)
    model.restore(initial)
    with torch.no_grad():
        last.parametrizations.fn[0].rows.add_(0.1)
    configure(model, "lora")
    assert not extras(model)
    torch.testing.assert_close(model(ids, mask), native, rtol=0, atol=0)
    data = torch.load(path, weights_only=True)
    configure(model, "both", 2)
    model.restore(data["snapshot"])
    with torch.no_grad():
        for name, p in extras(model).items():
            p.copy_(data["extra"][name])
        torch.testing.assert_close(model(ids, mask), trained, rtol=0, atol=0)
    configure(model, "both", 2)
    assert all(not p.count_nonzero() for p in extras(model).values())
    torch.testing.assert_close(model.snapshot(), data["snapshot"], rtol=0, atol=0)


def test_reject_invalid_configuration_before_reset(tiny):
    model, _, _ = tiny
    configure(model, "both")
    saved = extras(model)
    for mode, depth in [
        ("joint", None),
        ("mix_bias", 0),
        ("post_scale", 4),
        ("both", True),
        ("both", 1.5),
    ]:
        with pytest.raises(ValueError):
            configure(model, mode, depth)
        assert extras(model) == saved
