import pytest
import torch
from torch.nn import functional as F

from rl.deepseek.all_layers import AllLayerClassifier
from tests.test_stream import _tiny_checkpoint


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    base = _tiny_checkpoint(tmp_path, monkeypatch)
    ids = torch.randint(0, 64, (3, 11))
    lengths = torch.tensor([11, 7, 5])
    mask = (torch.arange(11) < lengths[:, None]).long()
    with torch.no_grad():
        native = base(ids, attention_mask=mask, use_cache=False).last_hidden_state
        features = native[torch.arange(3), lengths - 1].float()
    model = AllLayerClassifier(
        base.config, base.embed_tokens.weight, base.layers, base.hc_head, base.norm, classes=3
    )
    return model, ids, mask, features


def test_native_logits_and_isolated_parameters(tiny):
    model, ids, mask, features = tiny
    groups = model.param_groups()
    assert len(groups["lora"]) == 6 * len(model.layers)
    assert len(groups["mhc"]) == 2 * len(model.layers)
    assert len(groups["classifier"]) == 2
    for layer in model.layers:
        for name in ("q_a_proj", "kv_proj", "o_b_proj"):
            module = getattr(layer.self_attn, name)
            assert module.lora_a.size(0) == module.lora_b.size(1) == 8
            assert module.scale == 2
            assert not module.lora_b.count_nonzero()
        for hc in (layer.attn_hc, layer.ffn_hc):
            rows = hc.parametrizations.fn[0].rows
            assert torch.equal(rows, hc.fn[model.cfg.hc_mult :])
    expected = model.classifier(features)
    for enabled in (False, True):
        model.set_mhc(enabled)
        actual = model.eval()(ids, mask)
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual, expected)
        trainable = [*groups["lora"], *groups["classifier"]]
        if enabled:
            trainable.extend(groups["mhc"])
        assert all(p.dtype == torch.float32 for p in trainable)
        assert set(trainable) == {p for p in model.parameters() if p.requires_grad}


@pytest.mark.parametrize("enabled", [False, True])
def test_checkpointed_gradients_and_restore(tiny, enabled):
    model, ids, mask, _ = tiny
    model.train()
    model.set_mhc(enabled)
    initial = model.snapshot()
    assert len(initial) == 8 * len(model.layers) + 2
    assert all(t.device.type == "cpu" and not t.requires_grad for t in initial.values())
    baseline = model(ids, mask)
    labels = torch.arange(3)
    F.cross_entropy(baseline, labels).backward()
    grads = {k: p.grad.clone() for k, p in model.named_parameters() if p.requires_grad}
    assert all(torch.isfinite(g).all() for g in grads.values())
    for layer in model.layers:
        for name in ("q_a_proj", "kv_proj", "o_b_proj"):
            projection = getattr(layer.self_attn, name)
            assert projection.lora_b.grad.norm() > 0
            assert projection.base.weight.grad is None
        for hc in (layer.attn_hc, layer.ffn_hc):
            grad = hc.parametrizations.fn[0].rows.grad
            if enabled:
                assert grad.norm() > 0
            else:
                assert grad is None
    model.zero_grad(set_to_none=True)
    model.checkpointed = False
    eager = model(ids, mask)
    torch.testing.assert_close(eager, baseline)
    F.cross_entropy(eager, labels).backward()
    for name, param in model.named_parameters():
        if name in grads:
            torch.testing.assert_close(param.grad, grads[name])
    torch.optim.AdamW(model.parameters(), lr=1e-3).step()
    tuned = model.snapshot()
    assert not torch.equal(initial["classifier.weight"], tuned["classifier.weight"])
    for key in initial:
        if key.endswith(".rows"):
            assert torch.equal(initial[key], tuned[key]) != enabled
    with torch.no_grad():
        trained = model.eval()(ids, mask)
        model.restore(initial)
        torch.testing.assert_close(model(ids, mask), baseline)
        model.restore(tuned)
        torch.testing.assert_close(model(ids, mask), trained)
    assert all(p.grad is None for p in model.parameters())
    with pytest.raises(ValueError, match="snapshot"):
        model.restore({**initial, "unknown": torch.zeros(1)})


def test_invalid_padding(tiny):
    model, ids, mask, _ = tiny
    mask[1, 1] = 0
    with pytest.raises(ValueError, match="right-padded"):
        model(ids, mask)
