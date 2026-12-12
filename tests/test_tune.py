import json
from types import SimpleNamespace

import pytest
import torch
from transformers.models.deepseek_v4 import modeling_deepseek_v4 as v4

from rl.deepseek.tune import ARMS, SuffixClassifier, _compare, load_model, predict, train


def _native(n=4, dtype=torch.float32):
    torch.manual_seed(200)
    cfg = SimpleNamespace(
        hc_mult=n, hidden_size=12, hc_sinkhorn_iters=20, hc_eps=1e-6, rms_norm_eps=1e-6
    )
    hc = v4.DeepseekV4HyperConnection(cfg)
    head = v4.DeepseekV4HyperHead(cfg)
    norm = v4.DeepseekV4RMSNorm(12)
    for module in (hc, head):
        for p in module.parameters():
            torch.nn.init.normal_(p, std=0.25)
    streams = torch.randn(24, 3, n, 12).to(dtype)

    def native():
        post, comb, collapsed = hc(streams)
        branch = collapsed.tanh()
        x = post.to(dtype).unsqueeze(-1) * branch.unsqueeze(-2)
        x = x + torch.matmul(comb.to(dtype).transpose(-1, -2), streams)
        return norm(head(x))[:, -1], branch[:, -1]

    features, branch = native()
    cache = {
        "streams": streams[:, -1].contiguous(),
        "branch": branch.detach(),
        "features": features.detach(),
        **{f"hc_{k}": v for k, v in hc.state_dict().items()},
        **{k.replace("hc_", "head_"): v for k, v in head.state_dict().items()},
        "norm": norm.weight.detach(),
    }
    return cache, hc, native


@pytest.mark.parametrize("n", [3, 4])
@pytest.mark.parametrize("arm", ["mix", "mix_post", "post"])
def test_native_forward_gradients_and_frozen_rows(n, arm):
    cache, hc, native = _native(n)
    original = hc.fn.detach().clone()
    model = SuffixClassifier(cache, 3, arm)
    head = model.classifier.weight.detach().clone()
    start = 2 * n if arm == "mix" else n
    stop = 2 * n if arm == "post" else len(original)
    native_features, _ = native()
    expected = model.classify(native_features)
    replay = model(cache["streams"], cache["branch"])
    torch.testing.assert_close(replay, expected)
    expected_grad = torch.autograd.grad(expected.square().mean(), hc.fn)[0]
    replay.square().mean().backward()
    rows = model.hc.parametrizations.fn[0].rows
    assert rows.grad.norm().item() > 0
    torch.testing.assert_close(rows.grad, expected_grad[start:stop], atol=1e-7, rtol=1e-4)
    torch.optim.AdamW(model.parameters(), lr=0.01).step()
    assert torch.equal(original[:start], model.hc.fn[:start])
    assert torch.equal(original[stop:], model.hc.fn[stop:])
    assert not torch.equal(original[start:stop], model.hc.fn[start:stop])
    assert not torch.equal(model.classifier.weight, head)
    assert torch.equal(model.hc.scale, cache["hc_scale"])
    assert torch.equal(model.hc.base, cache["hc_base"])
    assert torch.equal(model.hc_head.hc_fn, cache["head_fn"])
    assert torch.equal(model.norm.weight, cache["norm"])
    with torch.no_grad():
        hc.fn.copy_(model.hc.fn)
        updated, updated_branch = native()
        assert torch.equal(cache["branch"], updated_branch)
        torch.testing.assert_close(model.replay(cache["streams"], cache["branch"]), updated)


@pytest.mark.parametrize("n,dtype", [(3, torch.float32), (4, torch.bfloat16)])
def test_common_start_and_trainable_counts(n, dtype):
    cache, _, _ = _native(n, dtype)
    outputs, counts = {}, {}
    for arm in ARMS:
        torch.manual_seed(19)
        model = SuffixClassifier(cache, 3, arm)
        torch.testing.assert_close(
            model.replay(cache["streams"], cache["branch"]), cache["features"]
        )
        outputs[arm] = model(cache["streams"], cache["branch"])
        counts[arm] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        torch.testing.assert_close(outputs[arm], outputs["head"])
    assert counts["head"] == 3 * 13
    assert counts["mix"] == counts["adapter"] == counts["head"] + 12 * n**3
    assert counts["mix_post"] == counts["mix"] + 12 * n**2
    assert counts["post"] == counts["head"] + 12 * n**2


def test_train_and_reload(tmp_path):
    cache, _, _ = _native()
    labels = torch.arange(24) % 3
    splits = {"train": torch.arange(12), "val": torch.arange(12, 18), "test": torch.arange(18, 24)}
    result = train(cache, labels, splits, tmp_path, "cpu", seeds=(1, 2), epochs=2, batch_size=6)
    json.dumps(result, allow_nan=False)
    saved = torch.load(tmp_path / "predictions.pt", weights_only=True)
    test = saved["indices"]
    assert torch.equal(test, splits["test"])
    assert torch.equal(labels[test], saved["labels"])
    for arm in ARMS:
        for i, run in enumerate(result["arms"][arm]["runs"]):
            path = tmp_path / run["checkpoint"]
            assert run["epoch"] == run["val_curve"].index(min(run["val_curve"])) + 1
            assert (run["mix_update_l2"] > 0) == (arm in ("mix", "mix_post"))
            assert (run["post_update_l2"] > 0) == (arm in ("post", "mix_post"))
            x = predict(path, cache["streams"][test], cache["branch"][test])
            torch.testing.assert_close(x, saved["logits"][arm][i])
            actual = (x.argmax(1) == labels[test]).float().mean().item()
            assert run["accuracy"] == actual
            assert load_model(path).arm == arm


def test_bad_cache_and_split_rejected(tmp_path):
    cache, _, _ = _native()
    labels = torch.arange(24) % 3
    splits = {"train": torch.arange(12), "val": torch.arange(12, 18), "test": torch.arange(18, 24)}
    cache["features"][-1] = 0
    with pytest.raises(ValueError, match="replay"):
        train(cache, labels, splits, tmp_path, "cpu")
    splits["test"][0] = 0
    with pytest.raises(ValueError, match="disjoint"):
        train(cache, labels, splits, tmp_path, "cpu")
    assert not list(tmp_path.iterdir())


def test_item_bootstrap_preserves_seed_pairing():
    scores = {arm: torch.zeros(2, 5, 2) for arm in ARMS}
    scores["mix"][1, :, 1] = 1
    scores["post"][:, :, 1] = 1
    compare = _compare(scores, torch.zeros(5, dtype=torch.long))
    assert compare["mix_post_vs_post"]["accuracy_delta"] == 1.0
    assert compare["mix_vs_head"] == {
        "accuracy_delta": -0.5,
        "paired_item_ci95": [-0.5, -0.5],
        "per_seed_delta": [0.0, -1.0],
    }
