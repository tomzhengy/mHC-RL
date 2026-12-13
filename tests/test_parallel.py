import weakref

import pytest
import torch
from torch.nn import functional as F

from rl.deepseek import offload, parallel
from rl.deepseek.all_layers import AllLayerClassifier
from rl.deepseek.constrained import configure, extras
from tests.test_offload import _stage


def _setup(tmp_path, monkeypatch, device="cpu"):
    _stage(tmp_path, monkeypatch)
    model = AllLayerClassifier(*offload.load_backbone(tmp_path, device, 1), classes=4)
    configure(model, "both")
    models = parallel.replicate(model, 3)
    assert models[0] is model
    inputs = []
    for i, replica in enumerate(models):
        with torch.no_grad():
            for name, p in replica.named_parameters():
                if name.endswith((".lora_b", ".delta")):
                    p.normal_(std=0.02 * (i + 1))
        ids = torch.randint(0, 128, (i + 2, 8 + i))
        mask = (torch.arange(ids.size(1)) < torch.arange(6, 8 + i)[:, None]).long()
        inputs.append((ids, mask))
    return models, inputs


def _loss(logits):
    return F.cross_entropy(logits, torch.arange(len(logits), device=logits.device))


def _track(monkeypatch):
    unpack = offload._unpack
    allocated = []

    def track(*args):
        result = unpack(*args)
        allocated.append(weakref.ref(result))
        return result

    monkeypatch.setattr(offload, "_unpack", track)
    return allocated


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_serial_value_and_gradient_parity_and_release(tmp_path, monkeypatch, device):
    models, inputs = _setup(tmp_path, monkeypatch, device)
    expected = []
    expected_grads = []
    for replica, batch in zip(models, inputs, strict=True):
        logits = replica.train()(*batch)
        expected.append(logits.detach())
        _loss(logits).backward()
        expected_grads.append(
            {k: p.grad.clone() for k, p in replica.named_parameters() if p.requires_grad}
        )
        replica.zero_grad(set_to_none=True)

    allocated = _track(monkeypatch)
    actual = parallel.forward(models, inputs)
    per_pass = 2 * len(models[0].layers)
    assert len(allocated) == per_pass and all(ref() is None for ref in allocated)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.stack([_loss(x) for x in actual]).sum().backward()
    assert len(allocated) == 2 * per_pass and all(ref() is None for ref in allocated)
    for replica, expected_grad in zip(models, expected_grads, strict=True):
        grads = {k: p.grad for k, p in replica.named_parameters() if p.requires_grad}
        torch.testing.assert_close(grads, expected_grad, rtol=0, atol=0)
        assert all(torch.isfinite(g).all() for g in grads.values())
        replica.eval()
    allocated.clear()
    outputs = parallel.forward(models, inputs)
    assert not any(x.requires_grad for x in outputs)
    assert len(allocated) == per_pass and all(ref() is None for ref in allocated)
    torch.testing.assert_close(outputs, expected, rtol=0, atol=0)


def test_sharing_and_reconfiguration_do_not_leak_between_replicas(tmp_path, monkeypatch):
    models, inputs = _setup(tmp_path, monkeypatch)
    first, second, third = models
    for name, p in first.named_parameters():
        others = [replica.get_parameter(name) for replica in (second, third)]
        if p.requires_grad:
            assert len({p.data_ptr(), *(x.data_ptr() for x in others)}) == 3
        else:
            assert all(x is p for x in others)
    for name, b in first.named_buffers():
        assert second.get_buffer(name) is b and third.get_buffer(name) is b
    for i, layer in enumerate(first.layers):
        assert second.layers[i].mlp.experts is layer.mlp.experts is third.layers[i].mlp.experts
    with torch.no_grad():
        before = third(*inputs[2])
        other = {name: p.clone() for name, p in extras(third).items()}
    configure(first, "lora")
    configure(second, "post_scale", depth=1)
    assert not extras(first) and len(extras(second)) == 2
    torch.testing.assert_close(extras(third), other, rtol=0, atol=0)
    optimizer = torch.optim.AdamW(first.parameters(), lr=0.1)
    current = parallel.forward(models, inputs)
    torch.stack([_loss(x) for x in current]).sum().backward()
    optimizer.step()
    with torch.no_grad():
        updated = parallel.forward(models, inputs)
        assert not torch.equal(updated[0], current[0])
        torch.testing.assert_close(updated[1], current[1], rtol=0, atol=0)
        torch.testing.assert_close(updated[2], before, rtol=0, atol=0)


def test_cache_clears_on_failure_and_singleton_checkpoint(tmp_path, monkeypatch):
    models, inputs = _setup(tmp_path, monkeypatch)
    first = models[0]
    with pytest.raises(ValueError, match="positive"):
        parallel.replicate(first, 0)
    with pytest.raises(ValueError, match="input batch"):
        parallel.forward(models, inputs[1:])
    first.eval()
    with pytest.raises(ValueError, match="training"):
        parallel.forward(models, inputs)
    first.train()

    def fail(*args):
        raise RuntimeError("simulated failure")

    with (
        models[1].layers[0].mlp.register_forward_hook(fail),
        pytest.raises(RuntimeError, match="simulated"),
    ):
        parallel.forward(models, inputs)
    assert first.layers[0].mlp.experts._cache is None
    result = parallel.forward([first], inputs[:1])
    assert len(result) == 1 and result[0].shape == (2, 4)
    _loss(result[0]).backward()
    assert first.classifier.weight.grad.norm() > 0
