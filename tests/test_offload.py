import weakref
from copy import deepcopy

import pytest
import torch
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint

from rl.deepseek import offload, stream


def _stage(root, monkeypatch):
    torch.manual_seed(421)
    cfg = stream.v4.DeepseekV4Config(
        vocab_size=128,
        hidden_size=128,
        moe_intermediate_size=256,
        num_hidden_layers=3,
        num_attention_heads=4,
        head_dim=32,
        q_lora_rank=64,
        o_groups=2,
        o_lora_rank=32,
        n_routed_experts=4,
        num_experts_per_tok=2,
        index_n_heads=2,
        index_head_dim=16,
        index_topk=4,
        partial_rotary_factor=0.25,
        num_hash_layers=1,
        compress_ratios=[0, 4, 128],
        max_position_embeddings=256,
    )
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "grouped_mm"
    model = stream.v4.DeepseekV4Model(cfg).eval().requires_grad_(False)
    model.layers[0].mlp.gate.tid2eid[:, 1] = 1
    for name, p in model.named_parameters():
        if (
            p.ndim > 1
            and "_hc." not in name
            and not name.startswith("hc_head.")
            and not name.endswith("position_bias")
        ):
            p.data = p.data.bfloat16()

    save_file({"embed.weight": model.embed_tokens.weight}, root / "embedding")
    for i, layer in enumerate(model.layers):
        prefix = f"layers.{i}."
        data = {
            prefix + stream._NAMES[key]: value
            for key, value in layer.state_dict().items()
            if not key.startswith("mlp.experts.")
        }
        # write the native split fp8 format. load the reference via explicit expanded fp32 scales.
        experts = layer.mlp.experts
        for j in range(cfg.n_routed_experts):
            gate, up = experts.gate_up_proj[j].chunk(2, dim=0)
            for k, target in enumerate((gate, experts.down_proj[j], up), 1):
                name = f"{prefix}ffn.experts.{j}.w{k}."
                fp8 = torch.randn(target.shape).mul_(64).clamp_(-448, 448).to(torch.float8_e4m3fn)
                scale = (1 + torch.rand(target.shape[0] // 128, target.shape[1] // 128)) * 0.0002
                target.copy_(
                    fp8.float() * scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
                )
                data[name + "weight"] = fp8
                data[name + "scale"] = scale
        save_file(data, root / str(i))
    save_file(
        {
            "hc_head_fn": model.hc_head.hc_fn,
            "hc_head_base": model.hc_head.hc_base,
            "hc_head_scale": model.hc_head.hc_scale,
            "norm.weight": model.norm.weight,
        },
        root / "head",
    )
    monkeypatch.setattr(
        stream, "_manifest", lambda fetch: (deepcopy(cfg), ["embedding", "0", "1", "2", "head"])
    )
    monkeypatch.setenv("DEEPSEEK_WEIGHTS", str(root))
    return model


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_fp8_offload_matches_full_native_backward(tmp_path, monkeypatch, device):
    reference = _stage(tmp_path, monkeypatch).to(device)
    cfg, embedding, layers, head, norm = offload.load_backbone(tmp_path / "run", device, 1)
    assert embedding.device.type == device
    assert not any(p.requires_grad for p in layers.parameters())
    for i, layer in enumerate(layers):
        experts = layer.mlp.experts
        storage = device if i == 0 else "cpu"
        assert experts.gate_up_proj.device.type == storage
        assert experts.gate_up_proj.dtype == torch.float8_e4m3fn
        assert experts.down_proj_scale.dtype == torch.float32
        if storage == "cpu" and device == "cuda":
            assert experts.down_proj.is_pinned()
        for side in (layer, reference.layers[i]):
            side.attn_hc.fn.requires_grad_(True)
            side.ffn_hc.fn.requires_grad_(True)
            side.self_attn.o_b_proj.weight.requires_grad_(True)

    ids = torch.randint(0, 128, (4, 12), device=device)
    mask = (
        torch.arange(12, device=device)[None] < torch.tensor([12, 10, 8, 7], device=device)[:, None]
    ).long()
    rows = torch.arange(len(ids), device=device)
    last = mask.sum(1) - 1
    expected = reference(ids, attention_mask=mask, use_cache=False).last_hidden_state[rows, last]
    expected.float().sum().backward()

    allocated = []
    unpack = offload._unpack

    def track(*args):
        tensor = unpack(*args)
        allocated.append(weakref.ref(tensor))
        return tensor

    monkeypatch.setattr(offload, "_unpack", track)
    x = embedding[ids]
    args = {
        "config": cfg,
        "inputs_embeds": x,
        "attention_mask": mask,
        "cache": None,
        "position_ids": None,
    }
    masks = {
        "sliding_attention": stream.v4.create_sliding_window_causal_mask(**args),
        "compression": stream.v4.create_compression_mask(**args),
    }
    positions = (masks["compression"][:, 1:] - 1).clamp_min(0)
    rotary = stream.v4.DeepseekV4RotaryEmbedding(cfg).to(device)
    embeddings = {k: rotary(x, position_ids=positions, layer_type=k) for k in ("main", "compress")}
    streams = x.unsqueeze(2).expand(-1, -1, cfg.hc_mult, -1).contiguous().requires_grad_(True)
    for layer in layers:

        def run(hidden, layer=layer):
            return layer(
                hidden,
                input_ids=ids,
                attention_mask=masks,
                position_ids=positions,
                position_embeddings=embeddings,
                cache=None,
            )

        streams = checkpoint(run, streams, use_reentrant=True, preserve_rng_state=False)
        assert all(ref() is None for ref in allocated)
    actual = norm(head(streams))[rows, last]
    actual.float().sum().backward()
    assert len(allocated) == 4 * len(layers)
    assert all(ref() is None for ref in allocated)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for name, p in layers.named_parameters():
        if p.requires_grad:
            assert torch.isfinite(p.grad).all() and p.grad.norm() > 0
            torch.testing.assert_close(
                p.grad, reference.layers.get_parameter(name).grad, rtol=0, atol=0
            )


def test_dequantization_chunk_boundaries():
    weight = torch.randn(66, 128, 256).to(torch.float8_e4m3fn)
    scale = torch.rand(66, 1, 2)
    actual = offload._unpack(weight, scale, torch.device("cpu"))
    expected = weight.float() * scale.repeat_interleave(128, dim=2)
    torch.testing.assert_close(actual, expected.bfloat16(), rtol=0, atol=0)


def test_pageable_host_fallback(tmp_path, monkeypatch):
    model = _stage(tmp_path, monkeypatch)
    original = torch.empty

    def capped(*args, **kwargs):
        if kwargs.get("pin_memory"):
            raise RuntimeError("locked memory limit")
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", capped)
    with (
        offload.safe_open(tmp_path / "0", framework="pt", device="cpu") as shard,
        pytest.warns(UserWarning, match="pageable host"),
    ):
        experts = offload._FrozenExperts(
            model.layers[0].mlp.experts,
            shard,
            "layers.0.ffn.experts.",
            storage=torch.device("cpu"),
            pin=True,
        )
    assert not experts.gate_up_proj.is_pinned()
