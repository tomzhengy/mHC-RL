"""train attention adapters and optional native mixing and post gates across the decoder."""

import math
from functools import partial

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.parametrize import register_parametrization
from torch.utils.checkpoint import checkpoint
from transformers.models.deepseek_v4 import modeling_deepseek_v4 as v4

from .tune import _TrainRows


class _LoRA(nn.Module):
    def __init__(self, base: nn.Linear, rank: int):
        super().__init__()
        self.base = base
        self.scale = 16.0 / rank
        factory = {"device": base.weight.device, "dtype": torch.float32}
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, **factory))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, **factory))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: Tensor) -> Tensor:
        y = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_a), self.lora_b)
        return y + (self.scale * delta).to(y.dtype)


class AllLayerClassifier(nn.Module):
    def __init__(
        self,
        cfg,
        embedding_weight,
        layers,
        head,
        norm,
        classes: int,
        rank: int = 8,
        *,
        checkpointed: bool = True,
    ):
        super().__init__()
        if rank < 1 or len(layers) != cfg.num_hidden_layers:
            raise ValueError("expected a positive rank and the complete decoder stack")
        self.cfg = cfg
        self.checkpointed = checkpointed
        self.register_buffer("embedding_weight", embedding_weight.detach(), persistent=False)
        self.layers = layers
        self.head = head
        self.norm = norm
        device = embedding_weight.device
        self.rotary = v4.DeepseekV4RotaryEmbedding(cfg).to(device)
        self.requires_grad_(False)

        for layer in self.layers:
            for name in ("q_a_proj", "kv_proj", "o_b_proj"):
                projection = getattr(layer.self_attn, name)
                setattr(layer.self_attn, name, _LoRA(projection, rank))
            for hc in (layer.attn_hc, layer.ffn_hc):
                # keep pre, base, and scale fixed. rows are ordered post then mix.
                rows = _TrainRows(hc.fn, cfg.hc_mult, len(hc.fn))
                register_parametrization(hc, "fn", rows)
        self.classifier = nn.Linear(cfg.hidden_size, classes, device=device, dtype=torch.float32)
        self.set_mhc(False)

    def _adapters(self):
        for name, param in self.named_parameters():
            if name.endswith((".lora_a", ".lora_b")):
                yield name, param, "lora"
            elif name.endswith(".parametrizations.fn.0.rows"):
                yield name, param, "mhc"
            elif name.startswith("classifier."):
                yield name, param, "classifier"

    def param_groups(self) -> dict[str, list[nn.Parameter]]:
        groups = {"lora": [], "mhc": [], "classifier": []}
        for _, param, group in self._adapters():
            groups[group].append(param)
        return groups

    def set_mhc(self, enabled: bool):
        for param in self.param_groups()["mhc"]:
            param.grad = None
            param.requires_grad_(enabled)

    def snapshot(self) -> dict[str, Tensor]:
        return {name: param.detach().to("cpu", copy=True) for name, param, _ in self._adapters()}

    @torch.no_grad()
    def restore(self, snapshot: dict[str, Tensor]):
        expected = {name: param for name, param, _ in self._adapters()}
        if expected.keys() != snapshot.keys() or any(
            param.shape != snapshot[name].shape for name, param in expected.items()
        ):
            raise ValueError("adapter snapshot keys or tensor shapes do not match")
        for name, param in expected.items():
            param.copy_(snapshot[name])
            param.grad = None

    def _prepare(self, ids: Tensor, mask: Tensor):
        device = self.embedding_weight.device
        ids, mask = ids.to(device), mask.to(device, dtype=torch.long)
        if ids.ndim != 2 or ids.shape != mask.shape or not ids.numel():
            raise ValueError("expected matching nonempty [batch, length] ids and mask")
        lengths = mask.sum(1)
        expected = torch.arange(ids.size(1), device=device) < lengths[:, None]
        if (lengths == 0).any() or not torch.equal(mask, expected):
            raise ValueError("expected nonempty right-padded sequences")
        x = F.embedding(ids, self.embedding_weight)
        args = {
            "config": self.cfg,
            "inputs_embeds": x,
            "attention_mask": mask,
            "cache": None,
            "position_ids": None,
        }
        masks = {
            "sliding_attention": v4.create_sliding_window_causal_mask(**args),
            "compression": v4.create_compression_mask(**args),
        }
        positions = (masks["compression"][:, 1:] - 1).clamp_min(0)
        rotary = {
            key: self.rotary(x, position_ids=positions, layer_type=key)
            for key in ("main", "compress")
        }
        kwargs = {
            "input_ids": ids,
            "attention_mask": masks,
            "position_ids": positions,
            "position_embeddings": rotary,
            "cache": None,
        }
        hidden = x.unsqueeze(2).expand(-1, -1, self.cfg.hc_mult, -1).contiguous()
        return hidden, kwargs, lengths

    def _finish(self, hidden: Tensor, lengths: Tensor) -> Tensor:
        last = hidden[torch.arange(len(lengths), device=hidden.device), lengths - 1]
        features = self.norm(self.head(last.unsqueeze(1)))[:, 0]
        return self.classifier(features.float())

    def forward(self, ids: Tensor, mask: Tensor) -> Tensor:
        hidden, kwargs, lengths = self._prepare(ids, mask)
        recompute = self.training and self.checkpointed and torch.is_grad_enabled()
        if recompute:
            # reentrant checkpointing needs a differentiable input despite the frozen embedding.
            hidden.requires_grad_(True)
        for layer in self.layers:
            if recompute:
                hidden = checkpoint(partial(layer, **kwargs), hidden, use_reentrant=True)
            else:
                hidden = layer(hidden, **kwargs)
        return self._finish(hidden, lengths)
