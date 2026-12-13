"""frozen fp8 expert storage for checkpointed full-depth adapter training."""

import os
import warnings
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor, nn
from torch.func import functional_call

from . import stream


def _unpack(weight: Tensor, scale: Tensor, device: torch.device) -> Tensor:
    # e4m3 values are exactly representable in bf16. multiply by fp32 scales
    # in-place, rounding only the result, with no full-sized fp32 intermediate.
    count, rows, cols = weight.shape
    out = torch.empty(weight.shape, dtype=torch.bfloat16, device=device)
    scale = scale.to(device, non_blocking=True)
    # bound host transfers to 256 mib and keep each gpu operation below 2^31 elements.
    chunk = 16 if weight.device != device else 64
    for start in range(0, count, chunk):
        section = slice(start, start + chunk)
        block = out[section]
        block.copy_(weight[section].to(device, non_blocking=True))
        blocks = block.view(-1, rows // 128, 128, cols // 128, 128)
        blocks.mul_(scale[section, :, None, :, None])
    return out


class _FrozenExperts(nn.Module):
    """materialize only the current layer's two expert projections during forward and replay."""

    def __init__(self, native, shard, prefix, *, storage: torch.device, pin: bool):
        super().__init__()
        self.native = native
        self._cache = None
        for name in ("gate_up_proj", "down_proj"):
            count, rows, cols = getattr(native, name).shape
            # functional_call supplies these frozen weights without retaining any bf16 stack.
            setattr(native, name, None)
            for key, shape, dtype in (
                (name, (count, rows, cols), torch.float8_e4m3fn),
                (name + "_scale", (count, rows // 128, cols // 128), torch.float32),
            ):
                try:
                    value = torch.empty(shape, dtype=dtype, device=storage, pin_memory=pin)
                except RuntimeError:
                    if not pin:
                        raise
                    # a host can cap locked pages below the total amount of free ram.
                    warnings.warn(
                        "pinned allocation failed, using pageable host memory", stacklevel=2
                    )
                    pin = False
                    value = torch.empty(shape, dtype=dtype, device=storage)
                self.register_buffer(key, value, persistent=False)

        def read(key, weight, scale):
            for field, target in (("weight", weight), ("scale", scale)):
                value = shard.get_tensor(f"{prefix}{key}.{field}")
                if value.dtype != target.dtype or value.shape != target.shape:
                    raise ValueError(f"unexpected fp8 checkpoint tensor {prefix}{key}.{field}")
                target.copy_(value)

        for i in range(native.num_experts):
            gate, up = self.gate_up_proj[i].chunk(2, dim=0)
            gate_scale, up_scale = self.gate_up_proj_scale[i].chunk(2, dim=0)
            read(f"{i}.w1", gate, gate_scale)
            read(f"{i}.w3", up, up_scale)
            read(f"{i}.w2", self.down_proj[i], self.down_proj_scale[i])

    @contextmanager
    def shared_weights(self):
        """share the same bf16 tensors across replicas for one layer call."""
        if self._cache is not None:
            raise RuntimeError("expert weights are already shared")
        self._cache = {}
        try:
            yield
        finally:
            self._cache = None

    def forward(self, hidden_states, top_k_index, top_k_weights):
        params = self._cache if self._cache is not None else {}
        if not params:
            device = hidden_states.device
            params["gate_up_proj"] = _unpack(self.gate_up_proj, self.gate_up_proj_scale, device)
            params["down_proj"] = _unpack(self.down_proj, self.down_proj_scale, device)
        return functional_call(self.native, params, (hidden_states, top_k_index, top_k_weights))


@torch.no_grad()
def load_backbone(
    workdir: Path, device: str, resident_layers: int
) -> tuple[stream.v4.DeepseekV4Config, Tensor, nn.ModuleList, nn.Module, nn.Module]:
    """load pre-staged flash base weights. checkpoint each whole layer during training."""
    root = Path(os.environ.get("DEEPSEEK_WEIGHTS", workdir))
    cfg, names = stream._manifest(root.joinpath)
    if not 0 <= resident_layers <= cfg.num_hidden_layers:
        raise ValueError(f"resident_layers must be between 0 and {cfg.num_hidden_layers}")
    target = torch.device(device)
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "grouped_mm"
    rotary = stream.v4.DeepseekV4RotaryEmbedding(cfg).to(target)
    with safe_open(root / names[0], framework="pt", device="cpu") as shard:
        embedding = shard.get_tensor("embed.weight").to(target)
    layers = nn.ModuleList()
    for idx, name in enumerate(names[1:-1]):
        storage = target if idx < resident_layers else torch.device("cpu")
        pin = target.type == "cuda" and storage.type == "cpu"
        print(f"loading layer {idx + 1}/{cfg.num_hidden_layers}, experts on {storage}", flush=True)
        loader = partial(_FrozenExperts, storage=storage, pin=pin)
        layer = stream._load_layer(cfg, idx, root / name, target, rotary, expert_loader=loader)
        layers.append(layer)
    head, norm = stream._load_head(cfg, root / names[-1], target)
    return (
        cfg,
        embedding,
        layers,
        head.requires_grad_(False).eval(),
        norm.requires_grad_(False).eval(),
    )
