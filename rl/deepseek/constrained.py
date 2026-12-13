"""low-dimensional updates to native deepseek v4 hyper-connections."""

import torch
from torch import Tensor, nn
from torch.nn.utils.parametrize import (
    is_parametrized,
    register_parametrization,
    remove_parametrizations,
)

from .all_layers import AllLayerClassifier
from .suffix_bias import PairShift

_FIELDS = {"mix_bias": "base", "post_scale": "scale"}
FLASH_PAIR = (1, 4)


class _SliceDelta(nn.Module):
    def __init__(self, original: Tensor, start: int, stop: int):
        super().__init__()
        self.start, self.stop = start, stop
        self.delta = nn.Parameter(torch.zeros_like(original[start:stop]))

    def forward(self, original: Tensor) -> Tensor:
        values = original[self.start : self.stop] + self.delta
        return torch.cat((original[: self.start], values, original[self.stop :]))


def _sites(model):
    for i, layer in enumerate(model.layers):
        for side in ("attn_hc", "ffn_hc"):
            yield i, side, getattr(layer, side)


@torch.no_grad()
def configure(
    model: AllLayerClassifier,
    mode: str,
    depth: int | None = None,
    *,
    pair: tuple[int, int] | None = None,
) -> dict[str, list[nn.Parameter]]:
    """reset mhc to the pretrained values and enable only the requested deltas."""
    modes = {
        "lora": (),
        "last_bias": ("mix_bias",),
        "joint_scalar": ("shift",),
        "mix_bias": ("mix_bias",),
        "post_scale": ("post_scale",),
        "both": ("mix_bias", "post_scale"),
    }
    if mode not in modes:
        raise ValueError(f"unknown constrained mode {mode!r}")
    count = len(model.layers)
    if depth is None:
        depth = count
    if type(depth) is not int or not 1 <= depth <= count:
        raise ValueError(f"depth must be between 1 and {count}")

    if mode == "joint_scalar":
        last = model.layers[-1].ffn_hc
        mixer = PairShift(last.hc_mult, FLASH_PAIR if pair is None else pair).to(last.base)
    elif pair is not None:
        raise ValueError("a stream pair is only valid for joint_scalar")

    groups = {key: [] for key in modes[mode]}
    for i, side, hc in _sites(model):
        hc.requires_grad_(False)
        hc.zero_grad(set_to_none=True)
        # the all-layer classifier may still hold a previous full-row update.
        fn = hc.parametrizations.fn
        fn[0].rows.copy_(fn.original[fn[0].start : fn[0].stop])
        for key, field in _FIELDS.items():
            if is_parametrized(hc, field):
                remove_parametrizations(hc, field, leave_parametrized=False)
            if i < count - depth or key not in groups:
                continue
            if mode == "last_bias" and (i != count - 1 or side != "ffn_hc"):
                continue
            # base packs pre, post, then the n by n mixing logits before sinkhorn.
            n = hc.hc_mult
            start, stop = (2 * n, 2 * n + n * n) if key == "mix_bias" else (1, 2)
            update = _SliceDelta(getattr(hc, field), start, stop)
            register_parametrization(hc, field, update)
            groups[key].append(update.delta)
    if mode == "joint_scalar":
        register_parametrization(last, "base", mixer)
        groups["shift"].append(mixer.shift)
    return groups


def extras(model: AllLayerClassifier) -> dict[str, nn.Parameter]:
    """return the active deltas separately from the existing classifier and lora snapshot."""
    params = {}
    for i, side, hc in _sites(model):
        for key, field in _FIELDS.items():
            if not is_parametrized(hc, field):
                continue
            update = getattr(hc.parametrizations, field)[0]
            prefix = f"layers.{i}.{side}"
            if isinstance(update, PairShift):
                params[prefix + ".shift"] = update.shift
            else:
                params[f"{prefix}.{key}"] = update.delta
    return params
