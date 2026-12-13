"""run independent adapters in lockstep, sharing each layer's frozen expert weights."""

from contextlib import nullcontext
from copy import deepcopy
from functools import partial

import torch
from torch import Tensor
from torch.nn.utils.parametrize import is_parametrized, register_parametrization
from torch.utils.checkpoint import checkpoint
from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4HyperConnection

from .all_layers import AllLayerClassifier
from .offload import _FrozenExperts


def _copy_hc(source, cfg, memo):
    # deepcopy alone shares the dynamic class. removing a parametrization in one
    # replica would also delete its property on the other replicas.
    with torch.device("meta"):
        target = DeepseekV4HyperConnection(cfg)
    for key in ("fn", "base", "scale"):
        if is_parametrized(source, key):
            transforms = source.parametrizations[key]
            setattr(target, key, deepcopy(transforms.original, memo))
            for fn in transforms:
                register_parametrization(target, key, deepcopy(fn, memo))
        else:
            setattr(target, key, deepcopy(getattr(source, key), memo))
    return target.train(source.training)


@torch.no_grad()
def replicate(model: AllLayerClassifier, count: int) -> list[AllLayerClassifier]:
    """copy trainable adapters only. configure their trainability before replicating."""
    if type(count) is not int or count < 1:
        raise ValueError("expected a positive replica count")
    shared = {id(p): p for p in model.parameters() if not p.requires_grad}
    shared.update({id(b): b for b in model.buffers()})
    shared.update({id(m): m for m in model.modules() if isinstance(m, _FrozenExperts)})
    models = [model]
    for _ in range(count - 1):
        memo = shared.copy()
        for layer in model.layers:
            for hc in (layer.attn_hc, layer.ffn_hc):
                memo[id(hc)] = _copy_hc(hc, model.cfg, memo)
        models.append(deepcopy(model, memo))
    return models


def _run_layer(layers, kwargs, *inputs):
    experts = layers[0].mlp.experts
    context = nullcontext()
    if isinstance(experts, _FrozenExperts):
        if any(layer.mlp.experts is not experts for layer in layers):
            raise ValueError("expected replicas of one frozen backbone")
        context = experts.shared_weights()
    with context:
        return tuple(layer(x, **kw) for layer, x, kw in zip(layers, inputs, kwargs, strict=True))


def forward(models: list[AllLayerClassifier], inputs: list[tuple[Tensor, Tensor]]) -> list[Tensor]:
    """preserve each replica's batch shape. backpropagate the sum of their losses once."""
    if not models or len(models) != len(inputs):
        raise ValueError("expected one input batch per replica")
    if any(model.training != models[0].training for model in models):
        raise ValueError("replicas must agree on training or evaluation mode")
    training = models[0].training and torch.is_grad_enabled()
    with torch.set_grad_enabled(training):
        prepared = [model._prepare(*batch) for model, batch in zip(models, inputs, strict=True)]
        hidden, kwargs, lengths = zip(*prepared, strict=True)
        if training:
            for x in hidden:
                x.requires_grad_(True)
        for layers in zip(*(model.layers for model in models), strict=True):
            run = partial(_run_layer, layers, kwargs)
            hidden = checkpoint(run, *hidden, use_reentrant=True) if training else run(*hidden)
        return [model._finish(x, n) for model, x, n in zip(models, hidden, lengths, strict=True)]
