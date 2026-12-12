"""extract last-token features from the independently pretrained minnow pico pilot."""

from pathlib import Path

import torch
from torch import Tensor
from transformers import AutoModelForCausalLM

MODEL = "Calandracas/minnow-pico-50M-base"
REVISION = "9829bc05dfb76e90df1233f23412d61438f8bd7b"


@torch.no_grad()
def extract(
    input_ids: Tensor, attention_mask: Tensor, workdir: Path, batch_size: int, device: str
) -> dict[str, Tensor]:
    """use the hub cache for this small checkpoint, without staging shards in workdir."""
    if batch_size < 1 or input_ids.ndim != 2 or not input_ids.numel():
        raise ValueError("expected a positive batch size and a nonempty [batch, length] input")
    if attention_mask.shape != input_ids.shape:
        raise ValueError("attention mask and ids must have the same shape")
    lengths = attention_mask.long().sum(1)
    expected = torch.arange(input_ids.size(1), device=lengths.device) < lengths[:, None]
    if (lengths == 0).any() or not torch.equal(attention_mask, expected):
        raise ValueError("expected nonempty, right-padded prompts")

    # loading just the backbone misroutes model.norm.weight in transformers 5.27.1.
    lm, info = AutoModelForCausalLM.from_pretrained(
        MODEL,
        revision=REVISION,
        trust_remote_code=False,
        dtype=torch.float32,
        attn_implementation="eager",
        experts_implementation="eager",
        output_loading_info=True,
    )
    if any(info.values()):
        raise RuntimeError(f"incomplete pilot checkpoint: {info}")
    model = lm.base_model.eval().requires_grad_(False).to(device)
    layer = model.layers[-1]
    hc, head = layer.ffn_hc, model.hc_head

    batches = {"streams": [], "branch": [], "features": []}

    def save_streams(module, args):
        batches["streams"].append(args[0][rows, last].cpu())

    def save_branch(module, args, output):
        batches["branch"].append(output[rows, last].cpu())

    with hc.register_forward_pre_hook(save_streams), layer.mlp.register_forward_hook(save_branch):
        for start in range(0, len(input_ids), batch_size):
            batch = slice(start, start + batch_size)
            width = int(lengths[batch].max())
            rows = torch.arange(len(lengths[batch]), device=device)
            last = lengths[batch].to(device) - 1
            outputs = model(
                input_ids=input_ids[batch, :width].to(device),
                attention_mask=attention_mask[batch, :width].to(device),
                use_cache=False,
            )
            batches["features"].append(outputs.last_hidden_state[rows, last].cpu())

    return {
        **{key: torch.cat(parts) for key, parts in batches.items()},
        "hc_fn": hc.fn.detach().cpu(),
        "hc_base": hc.base.detach().cpu(),
        "hc_scale": hc.scale.detach().cpu(),
        "head_fn": head.hc_fn.detach().cpu(),
        "head_base": head.hc_base.detach().cpu(),
        "head_scale": head.hc_scale.detach().cpu(),
        "norm": model.norm.weight.detach().cpu(),
    }
