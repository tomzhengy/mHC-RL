import json
import sys
from contextlib import ExitStack
from itertools import permutations
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from rl.deepseek import banking, lowdim, predict_layers, stream
from rl.deepseek.all_layers import AllLayerClassifier
from rl.deepseek.offload import load_backbone
from tests.test_offload import _stage


@pytest.mark.parametrize(
    ("arm", "task", "order"),
    [
        ("lora", None, None),
        ("joint", None, None),
        ("both", None, None),
        ("last_bias", None, None),
        ("joint_scalar", None, None),
        ("lora", "banking77", None),
        ("lora", "trec", None),
        ("joint_scalar", "trec", None),
        ("lora", "banking77", "2431"),
    ],
)
def test_local_cli_restores_snapshot(tmp_path, monkeypatch, capsys, arm, task, order):
    reference = _stage(tmp_path, monkeypatch)
    words = ["[pad]", "[bos]", "[unk]", "refund", "lost", "card", "Intent", "Label", ":"]
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[unk]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[pad]", bos_token="[bos]", unk_token="[unk]"
    )
    tok.save_pretrained(tmp_path)
    classes = ["card_missing", "refund_request"]
    model = AllLayerClassifier(
        reference.config,
        reference.embed_tokens.weight,
        reference.layers,
        reference.hc_head,
        reference.norm,
        classes=len(classes),
    ).eval()
    model.set_mhc(arm == "joint")
    constrained = arm in ("both", "last_bias", "joint_scalar")
    if constrained:
        lowdim.configure(model, arm)
    texts = ["refund", "lost card"]
    ids, mask = banking.pad(tok, banking.encode(tok, texts))
    if task == "trec":
        # construct the training prompt independently, including the exact label suffix.
        ids, mask = banking.pad(tok, [[1, 3, 7, 8], [1, 4, 5, 7, 8]])
    expected_ids = ids.clone()
    with torch.no_grad(), ExitStack() as stack:
        if order:

            def reference_cycle(module, inputs, outputs):
                post, mix, pre = outputs
                # each source places its mass in the corresponding destination.
                matrix = torch.zeros_like(mix)
                for src, dst in enumerate([3, 0, 2, 1]):
                    matrix[..., src, dst] = 1
                return post, matrix, pre

            stack.enter_context(model.layers[-1].ffn_hc.register_forward_hook(reference_cycle))

        for name, param in model.named_parameters():
            if param.requires_grad and name.endswith((".rows", ".lora_b", ".delta", ".shift")):
                param.add_(0.01 * torch.randn_like(param))
        if arm == "joint_scalar":
            model.layers[-1].ffn_hc.parametrizations.base[0].shift.fill_(4.0)
        # make each input its own nearest-centroid target to check ordering and class mapping.
        features = []
        with model.classifier.register_forward_pre_hook(lambda _, x: features.append(x[0])):
            model(ids, mask)
        centers = features[0].flip(0)
        model.classifier.weight.copy_(centers)
        model.classifier.bias.copy_(-0.5 * centers.square().sum(1))
        expected = model(ids, mask)

    file = tmp_path / "adapter.pt"
    torch.save(
        {
            "snapshot": lowdim._snapshot(model) if constrained or task else model.snapshot(),
            **({"task": task} if task else {}),
            **({"pair": [1, 4]} if arm == "joint_scalar" else {}),
            "classes": classes,
            "arm": arm,
            "seed": 41,
            "epoch": 1,
            "revision": stream.REVISION,
        },
        file,
    )

    def cpu_backbone(path, device, resident_layers):
        assert path == tmp_path and device == "cuda" and resident_layers == 1
        return load_backbone(path, "cpu", resident_layers)

    original = AllLayerClassifier.forward

    def verify_logits(model, ids, mask):
        assert not model.training and not torch.is_grad_enabled()
        assert torch.equal(ids, expected_ids)
        actual = original(model, ids, mask)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        return actual

    monkeypatch.setattr(predict_layers, "load_backbone", cpu_backbone)
    monkeypatch.setattr(AllLayerClassifier, "forward", verify_logits)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "predict_layers",
            *(["--final-ffn-permutation", order] if order else []),
            "--weights",
            str(tmp_path),
            "--checkpoint",
            str(file),
            "--resident-layers",
            "1",
            "--text",
            texts[0],
            "--text",
            texts[1],
        ],
    )
    predict_layers.main()
    assert json.loads(capsys.readouterr().out) == classes[::-1]


def test_reject_foreign_revision_before_loading_weights(tmp_path):
    file = tmp_path / "foreign.pt"
    torch.save({"revision": "wrong"}, file)
    with pytest.raises(ValueError, match="revision"):
        predict_layers.predict(tmp_path, file, ["lost card"])


def test_all_permutations_keep_gates_and_restore_input():
    layer = SimpleNamespace(ffn_hc=torch.nn.Identity())
    model = SimpleNamespace(cfg=SimpleNamespace(hc_mult=4), layers=[layer])
    mix = torch.randn(2, 3, 4, 4, dtype=torch.bfloat16)
    original = mix.clone()
    post, pre = torch.randn(2, 3, 4), torch.randn(2, 3, 4)
    outputs = (post, mix, pre)
    streams = torch.arange(4, dtype=mix.dtype)
    for order in permutations("1234"):
        with predict_layers.final_ffn_permutation(model, "".join(order)):
            actual_post, changed, actual_pre = layer.ffn_hc(outputs)
            assert actual_pre is pre and actual_post is post
            assert changed.dtype == mix.dtype and changed.shape == mix.shape
            expected = torch.tensor([int(i) - 1 for i in order], dtype=mix.dtype)
            assert torch.equal(streams @ changed, expected.expand(2, 3, 4))
        assert layer.ffn_hc(outputs) is outputs
        assert torch.equal(mix, original)


@pytest.mark.parametrize("order", ["", "1111", "0123", "243", "12345", "24a1"])
def test_reject_invalid_permutation_before_loading_weights(tmp_path, order):
    with pytest.raises(ValueError, match="permutation"):
        predict_layers.predict(tmp_path, tmp_path / "missing.pt", ["lost card"], permutation=order)
