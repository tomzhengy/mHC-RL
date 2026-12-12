import hashlib
import json

import pytest
import torch
from safetensors.torch import save_file

from rl.deepseek import stream as s


def _tiny_checkpoint(root, monkeypatch):
    torch.manual_seed(413)
    cfg = s.v4.DeepseekV4Config(
        vocab_size=64,
        hidden_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=3,
        num_attention_heads=4,
        head_dim=16,
        q_lora_rank=16,
        o_groups=2,
        o_lora_rank=8,
        n_routed_experts=4,
        num_experts_per_tok=2,
        index_n_heads=2,
        index_head_dim=8,
        index_topk=4,
        partial_rotary_factor=0.25,
        num_hash_layers=1,
        compress_ratios=[0, 4, 128],
        max_position_embeddings=256,
    )
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    model = s.v4.DeepseekV4Model(cfg).eval()
    with torch.no_grad():
        model.layers[0].mlp.gate.tid2eid[:, 1] = 1
        for name, param in model.named_parameters():
            if (
                param.ndim > 1
                and "_hc." not in name
                and not name.startswith("hc_head.")
                and not name.endswith("position_bias")
            ):
                param.data = param.data.bfloat16()

    weights = {}

    def write(name, tensors):
        save_file({key: value.contiguous().clone() for key, value in tensors.items()}, root / name)
        weights.update(dict.fromkeys(tensors, name))

    write("embed.safetensors", {"embed.weight": model.embed_tokens.weight})
    for idx, layer in enumerate(model.layers):
        data = {}
        prefix = f"layers.{idx}."
        for key, value in layer.state_dict().items():
            if not key.startswith("mlp.experts."):
                data[prefix + s._NAMES[key]] = value
        for i in range(cfg.n_routed_experts):
            expert = layer.mlp.experts
            gate, up = expert.gate_up_proj[i].chunk(2, dim=0)
            for j, tensor in enumerate((gate, expert.down_proj[i], up), 1):
                data[f"{prefix}ffn.experts.{i}.w{j}.weight"] = tensor
        write(f"layer{idx}.safetensors", data)

    write(
        "head.safetensors",
        {
            **{
                key.replace("hc_", "hc_head_"): value
                for key, value in model.hc_head.state_dict().items()
            },
            "norm.weight": model.norm.weight,
        },
    )
    (root / "config.json").write_text(cfg.to_json_string(use_diff=False))
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weights}))
    monkeypatch.setattr(
        s,
        "_METADATA",
        {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in s._METADATA},
    )
    monkeypatch.setenv("DEEPSEEK_WEIGHTS", str(root))
    return model


@torch.no_grad()
def test_extract_native_parity_resume_and_identity(tmp_path, monkeypatch):
    model = _tiny_checkpoint(tmp_path, monkeypatch)
    ids = torch.randint(0, 64, (5, 11))
    mask = (torch.arange(11)[None] < torch.tensor([11, 9, 3, 6, 10])[:, None]).long()
    idx = torch.arange(len(ids)), mask.sum(1) - 1
    expected = {}

    def streams(_, args):
        expected["streams"] = args[0][idx]

    def branch(_, args, output):
        expected["branch"] = output[idx]

    model.layers[-1].ffn_hc.register_forward_pre_hook(streams)
    model.layers[-1].mlp.register_forward_hook(branch)
    expected["features"] = model(ids, attention_mask=mask, use_cache=False).last_hidden_state[idx]
    workdir = tmp_path / "work"
    load = s._load_layer

    def interrupt(*args):
        if args[1] == 1:
            raise InterruptedError()
        return load(*args)

    monkeypatch.setattr(s, "_load_layer", interrupt)
    with pytest.raises(InterruptedError):
        s.extract(ids, mask, workdir, 2, "cpu")
    assert (workdir / "resume.safetensors").exists()
    with pytest.raises(ValueError, match="identity"):
        s.extract(ids + 1, mask, workdir, 2, "cpu")
    (tmp_path / "layer0.safetensors").unlink()
    monkeypatch.setattr(s, "_load_layer", load)
    got = s.extract(ids, mask, workdir, 2, "cpu")
    for key, tensor in expected.items():
        torch.testing.assert_close(got[key], tensor, rtol=0, atol=0)
    for key, tensor in model.layers[-1].ffn_hc.state_dict().items():
        torch.testing.assert_close(got[f"hc_{key}"], tensor)
    for key, tensor in model.hc_head.state_dict().items():
        torch.testing.assert_close(got[key.replace("hc_", "head_")], tensor)
    torch.testing.assert_close(got["norm"], model.norm.weight)
    assert not (workdir / "resume.safetensors").exists()
    (tmp_path / "head.safetensors").unlink()
    torch.testing.assert_close(s.extract(ids, mask, workdir, 2, "cpu"), got)
    with pytest.raises(ValueError, match="identity"):
        s.extract(ids.flip(0), mask, workdir, 2, "cpu")


def test_block_scale():
    weight = torch.randint(-10, 10, (256, 384)).float().to(torch.float8_e4m3fn)
    scale = torch.arange(1, 7).view(2, 3).float() / 7
    expanded = scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
    torch.testing.assert_close(s._dequantize(weight, scale), (weight.float() * expanded).bfloat16())
    with pytest.raises(ValueError, match="128x128"):
        s._dequantize(weight, scale.T)


def test_malformed_mask(tmp_path):
    ids = torch.ones((1, 3), dtype=torch.long)
    for mask in [[[1, 0, 1]], [[0, 0, 0]], [[1, 2, 0]]]:
        with pytest.raises(ValueError, match="right-padded"):
            s.extract(ids, torch.tensor(mask), tmp_path, 1, "cpu")
