import json

import pytest
import torch
from torch import nn
from torch.nn.utils.parametrize import register_parametrization

from rl.deepseek import nanowhale
from rl.deepseek.all_layers import _LoRA
from rl.deepseek.suffix_bias import PairShift


class _Tokenizer:
    pad_token_id = 1
    bos_token_id = 0

    def encode(self, s, **kwargs):
        return list(s.encode())

    def __call__(self, items, **kwargs):
        return {"input_ids": [self.encode(s) for s in items]}


def test_inputs_reject_overlapping_tokenized_text(tmp_path):
    values = {
        "classes": ["a", "b"],
        "train": [["a", 0], ["b", 1]],
        "val": [["bb", 1]],
        "test": [["a", 0]],
    }
    path = tmp_path / "trec.json"
    path.write_text(json.dumps(values))
    with pytest.raises(ValueError, match="overlapping"):
        nanowhale.inputs("trec", _Tokenizer(), tmp_path, False)
    values["test"] = [["xyz", 1]]
    path.write_text(json.dumps(values))
    ids, mask, labels, splits, _ = nanowhale.inputs("trec", _Tokenizer(), tmp_path, False)
    assert labels.tolist() == [0, 1, 1, 1]
    assert splits["test"].tolist() == [3]
    assert ids[3, : mask[3].sum()].tolist() == [0, *b"xyz\nLabel:"]


def test_fail_closed_on_unverified_model(tmp_path):
    for name in nanowhale.FILES:
        (tmp_path / name).write_text("incorrect")
    with pytest.raises(ValueError, match="unexpected nanowhale file"):
        nanowhale.get_model(tmp_path)


def test_matched_arms_restore_identical_adapters():
    model = nn.Module()
    block = nn.Module()
    block.hc_ffn_base = nn.Parameter(torch.randn(24), requires_grad=False)
    register_parametrization(block, "hc_ffn_base", PairShift(4, (1, 4)))
    block.proj = _LoRA(nn.Linear(8, 8).requires_grad_(False), 8)
    model.layers = nn.ModuleList([block])
    head = nn.Linear(8, 2)
    groups, t = nanowhale.setup(model, head, 41, "lora")
    assert set(groups) == {"classifier", "lora"} and not t.requires_grad
    original = nanowhale.snap(model, head)
    with torch.no_grad():
        t.fill_(3)
        block.proj.lora_b.fill_(1)
    groups, t = nanowhale.setup(model, head, 41, "joint")
    assert t.numel() == 1 and t.requires_grad and t.item() == 0
    assert groups["shift"] == [t]
    torch.testing.assert_close(original, nanowhale.snap(model, head), atol=0, rtol=0)
    groups, t = nanowhale.setup(model, head, 41, "source")
    assert not block.proj.lora_a.requires_grad and set(groups) == {"classifier", "shift"}
    original["model"].pop(next(iter(original["model"])))
    with pytest.raises(ValueError, match="adapter keys"):
        nanowhale.restore(model, head, original)


def test_capture_restores_layer_on_forward_error():
    class Broken:
        def __call__(self, *args, **kwargs):
            raise ValueError("failed evaluation")

        def hc_post(self):
            pass

    block = Broken()
    block.layers = [block]
    data = torch.ones(2, 2, dtype=torch.long)
    with pytest.raises(ValueError, match="failed evaluation"):
        nanowhale.batch(block, (data, data), torch.arange(2), True)
    assert "hc_post" not in vars(block)
