"""stream the pinned deepseek v4 flash base checkpoint one decoder layer at a time."""

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import transformers
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor
from transformers.models.deepseek_v4 import modeling_deepseek_v4 as v4

MODEL_ID = "deepseek-ai/DeepSeek-V4-Flash-Base"
REVISION = "8855555deef230a27a21a8d6f294b7b7497759b6"
_METADATA = {
    "config.json": "90c592a2dc666e9352a9bc28387414486f074351c7f57a1028bd528e0d0243bc",
    "model.safetensors.index.json": "788f9273a5cee65e3770fdf6b78574c30ff5de9b57f7a3282e61551179db186c",
}


def _manifest(fetch):
    docs = []
    for name, digest in _METADATA.items():
        data = fetch(name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"{name} does not match {MODEL_ID} at {REVISION}")
        docs.append(json.loads(data))
    cfg = v4.DeepseekV4Config.from_dict(docs[0])
    weights = docs[1]["weight_map"]
    layers = [weights[f"layers.{i}.hc_ffn_fn"] for i in range(cfg.num_hidden_layers)]
    # each decoder layer occupies exactly one shard. the last mtp shard is unused.
    for key, filename in weights.items():
        if key.startswith("layers.") and layers[int(key.split(".")[1])] != filename:
            raise ValueError(f"unexpected sharding for {key}")
    return cfg, [weights["embed.weight"], *layers, weights["hc_head_fn"]]


def _dequantize(weight: Tensor, scale: Tensor) -> Tensor:
    rows, cols = weight.shape
    if weight.dtype != torch.float8_e4m3fn or (rows, cols) != tuple(x * 128 for x in scale.shape):
        raise ValueError("expected an fp8 weight with 128x128 block scales")
    blocks = weight.float().view(rows // 128, 128, cols // 128, 128)
    blocks.mul_(scale[:, None, :, None])
    return blocks.view(rows, cols).bfloat16()


# map native transformers names to the original checkpoint layout.
_NAMES = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "self_attn.sinks": "attn.attn_sink",
    "self_attn.q_a_proj.weight": "attn.wq_a.weight",
    "self_attn.q_a_norm.weight": "attn.q_norm.weight",
    "self_attn.q_b_proj.weight": "attn.wq_b.weight",
    "self_attn.kv_proj.weight": "attn.wkv.weight",
    "self_attn.kv_norm.weight": "attn.kv_norm.weight",
    "self_attn.o_a_proj.weight": "attn.wo_a.weight",
    "self_attn.o_b_proj.weight": "attn.wo_b.weight",
    "self_attn.compressor.indexer.q_b_proj.weight": "attn.indexer.wq_b.weight",
    "self_attn.compressor.indexer.scorer.weights_proj.weight": "attn.indexer.weights_proj.weight",
    "mlp.gate.weight": "ffn.gate.weight",
    "mlp.gate.tid2eid": "ffn.gate.tid2eid",
    "mlp.gate.e_score_correction_bias": "ffn.gate.bias",
    "mlp.shared_experts.gate_proj.weight": "ffn.shared_experts.w1.weight",
    "mlp.shared_experts.down_proj.weight": "ffn.shared_experts.w2.weight",
    "mlp.shared_experts.up_proj.weight": "ffn.shared_experts.w3.weight",
}
for side in ("attn", "ffn"):
    for field in ("fn", "base", "scale"):
        _NAMES[f"{side}_hc.{field}"] = f"hc_{side}_{field}"
for channel in ("", "indexer."):
    for field, source in (
        ("position_bias", "ape"),
        ("kv_proj.weight", "wkv.weight"),
        ("gate_proj.weight", "wgate.weight"),
        ("kv_norm.weight", "norm.weight"),
    ):
        _NAMES[f"self_attn.compressor.{channel}{field}"] = f"attn.{channel}compressor.{source}"


def _load_layer(cfg, idx, path, device, rotary, *, expert_loader=None):
    with torch.device("meta"):
        layer = v4.DeepseekV4DecoderLayer(cfg, idx)
    # the rotary frequencies are nonpersistent buffers, absent from the checkpoint.
    for name, module in list(layer.named_modules()):
        if isinstance(module, v4.DeepseekV4RotaryEmbedding):
            layer.set_submodule(name, rotary)
    state = {}
    prefix = f"layers.{idx}."
    with safe_open(path, framework="pt", device="cpu") as shard:

        def read(name):
            value = shard.get_tensor(prefix + name).to(device)
            if value.dtype == torch.float8_e4m3fn:
                scale = shard.get_tensor(prefix + name.removesuffix("weight") + "scale")
                return _dequantize(value, scale.to(device))
            return value

        if expert_loader is not None:
            layer.mlp.experts = expert_loader(layer.mlp.experts, shard, prefix + "ffn.experts.")

        # allocate the two large expert stacks once. avoid a second 13 gb copy for cat.
        for key, tensor in layer.state_dict().items():
            if key.startswith("mlp.experts."):
                state[key] = torch.empty(tensor.shape, device=device, dtype=torch.bfloat16)
            else:
                value = read(_NAMES[key])
                state[key] = value.float() if key.endswith("norm.weight") else value
        if expert_loader is None:
            for i in range(cfg.n_routed_experts):
                gate, up = state["mlp.experts.gate_up_proj"][i].chunk(2, dim=0)
                gate.copy_(read(f"ffn.experts.{i}.w1.weight"))
                up.copy_(read(f"ffn.experts.{i}.w3.weight"))
                state["mlp.experts.down_proj"][i].copy_(read(f"ffn.experts.{i}.w2.weight"))
    layer.load_state_dict(state, strict=True, assign=True)
    return layer.requires_grad_(False).eval()


def _run_layer(layer, rotary, hidden, ids, mask, batch_size, capture):
    cfg = layer.self_attn.config
    streams, branch = [], []
    if capture:

        def before_ffn(_, args):
            streams.append(args[0][rows, last])

        def after_ffn(_, args, output):
            branch.append(output[rows, last])

        pre = layer.ffn_hc.register_forward_pre_hook(before_ffn)
        post = layer.mlp.register_forward_hook(after_ffn)

    for offset in range(0, len(ids), batch_size):
        batch = slice(offset, offset + batch_size)
        x = hidden[batch]
        rows = torch.arange(len(x), device=x.device)
        last = mask[batch].sum(1) - 1
        kwargs = {
            "config": cfg,
            "inputs_embeds": x[:, :, 0],
            "attention_mask": mask[batch],
            "cache": None,
            "position_ids": None,
        }
        masks = {
            "sliding_attention": v4.create_sliding_window_causal_mask(**kwargs),
            "compression": v4.create_compression_mask(**kwargs),
        }
        positions = (masks["compression"][:, 1:] - 1).clamp_min(0)
        embeddings = {
            kind: rotary(x, position_ids=positions, layer_type=kind)
            for kind in ("main", "compress")
        }
        x.copy_(
            layer(
                x,
                input_ids=ids[batch],
                attention_mask=masks,
                position_ids=positions,
                position_embeddings=embeddings,
                cache=None,
            )
        )
    if capture:
        pre.remove()
        post.remove()
        return {
            "streams": torch.cat(streams),
            "branch": torch.cat(branch),
            **{f"hc_{key}": value for key, value in layer.ffn_hc.state_dict().items()},
        }


def _load_head(cfg, path, device):
    head = v4.DeepseekV4HyperHead(cfg).to(device)
    norm = v4.DeepseekV4RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps).to(device)
    with safe_open(path, framework="pt", device="cpu") as shard:
        head.load_state_dict(
            {key: shard.get_tensor(key.replace("hc_", "hc_head_")) for key in head.state_dict()}
        )
        norm.weight.copy_(shard.get_tensor("norm.weight"))
    return head, norm


def _finish(cfg, path, captured, hidden, mask):
    device = hidden.device
    head, norm = _load_head(cfg, path, device)
    last = hidden[torch.arange(len(mask), device=device), mask.sum(1) - 1]
    captured["features"] = norm(head(last.unsqueeze(1))).squeeze(1)
    captured["norm"] = norm.weight.detach()
    captured.update({k.replace("hc_", "head_"): v for k, v in head.state_dict().items()})
    return {k: v.contiguous().cpu() for k, v in captured.items()}


def _save(path, identity, tensors, next_layer):
    temp = path.with_suffix(".tmp")
    save_file(tensors, temp, metadata={"identity": identity, "next_layer": str(next_layer)})
    temp.replace(path)


def _load(path, identity):
    with safe_open(path, framework="pt", device="cpu") as cache:
        meta = cache.metadata()
        if meta["identity"] != identity:
            raise ValueError(f"cache identity mismatch at {path}, use a separate workdir")
        keys = cache.keys()
        return int(meta["next_layer"]), {key: cache.get_tensor(key) for key in keys}


@torch.no_grad()
def extract(
    input_ids: Tensor, attention_mask: Tensor, workdir: Path, batch_size: int, device: str
) -> dict[str, Tensor]:
    """return last-token streams, frozen ffn branch, final features and trainable weights."""
    if input_ids.ndim != 2 or input_ids.shape != attention_mask.shape or not input_ids.numel():
        raise ValueError("expected nonempty [batch, length] inputs and matching attention mask")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    ids, mask = input_ids.cpu().long(), attention_mask.cpu().long()
    if (
        not (mask[:, 0] == 1).all()
        or not ((mask == 0) | (mask == 1)).all()
        or (mask.diff() > 0).any()
    ):
        raise ValueError("expected nonempty right-padded examples")
    source = os.environ.get("DEEPSEEK_WEIGHTS")
    version = (
        MODEL_ID,
        REVISION,
        source,
        transformers.__version__,
        torch.__version__,
        ids.shape,
        1,
    )
    digest = hashlib.sha256(repr(version).encode())
    for tensor in (ids, mask):
        digest.update(tensor.numpy().tobytes())
    identity = digest.hexdigest()
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    final = workdir / "features.safetensors"
    resume = workdir / "resume.safetensors"
    if final.exists():
        return _load(final, identity)[1]

    def fetch(name):
        if source:
            return Path(source) / name
        return Path(
            hf_hub_download(
                MODEL_ID, filename=name, revision=REVISION, local_dir=workdir / f"shards-{REVISION}"
            )
        )

    cfg, names = _manifest(fetch)
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "grouped_mm" if torch.device(device).type == "cuda" else "eager"
    rotary = v4.DeepseekV4RotaryEmbedding(cfg).to(device)
    ids, mask = ids.to(device), mask.to(device)
    start = 0
    if resume.exists():
        start, cache = _load(resume, identity)
        hidden = cache.pop("hidden").to(device)
        print(f"resuming decoder at layer {start}", flush=True)
    else:
        path = fetch(names[0])
        with safe_open(path, framework="pt", device="cpu") as shard:
            embedded = shard.get_tensor("embed.weight").to(device)[ids]
        hidden = embedded.unsqueeze(2).expand(-1, -1, cfg.hc_mult, -1).contiguous()
        del embedded
        if not source:
            path.unlink()

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(fetch, names[start + 1])
        for idx in range(start, cfg.num_hidden_layers):
            print(f"loading decoder layer {idx + 1}/{cfg.num_hidden_layers}", flush=True)
            path = pending.result()
            pending = pool.submit(fetch, names[idx + 2])
            layer = _load_layer(cfg, idx, path, device, rotary)
            last = idx == cfg.num_hidden_layers - 1
            captured = _run_layer(layer, rotary, hidden, ids, mask, batch_size, last)
            del layer
            if not torch.isfinite(hidden).all():
                raise FloatingPointError(f"nonfinite hidden states at layer {idx}")
            if not last:
                _save(resume, identity, {"hidden": hidden.cpu()}, idx + 1)
            if not source:
                path.unlink()
        path = pending.result()
        result = _finish(cfg, path, captured, hidden, mask)
        if not source:
            path.unlink()
    if not all(torch.isfinite(x).all() for x in result.values()):
        raise FloatingPointError("nonfinite extracted features")
    _save(final, identity, result, cfg.num_hidden_layers)
    resume.unlink(missing_ok=True)
    return result
