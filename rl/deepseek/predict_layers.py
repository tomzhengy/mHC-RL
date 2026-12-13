"""classify requests with a saved all-layer adapter and local flash base weights."""

import argparse
import json
import os
import sys
from contextlib import nullcontext, redirect_stdout
from pathlib import Path

import torch
from transformers import AutoTokenizer

from . import banking, lowdim, stream
from .all_layers import AllLayerClassifier
from .offload import load_backbone


def _validate_order(order: str) -> str:
    if sorted(order) != list("1234"):
        raise ValueError("expected a permutation of 1234")
    return order


def final_ffn_permutation(model: AllLayerClassifier, order: str):
    """replace the last residual mixer only. each digit names the source for that slot."""
    sources = [int(digit) - 1 for digit in _validate_order(order)]
    if model.cfg.hc_mult != len(sources):
        raise ValueError("the final ffn permutation requires four streams")

    def replace_mixer(module, inputs, outputs):
        post, mix, pre = outputs
        # mix has source rows and destination columns. keep both gates untouched.
        matrix = torch.eye(4, dtype=mix.dtype, device=mix.device)[sources].T
        return post, matrix.expand_as(mix), pre

    return model.layers[-1].ffn_hc.register_forward_hook(replace_mixer)


@torch.no_grad()
def predict(
    weights: Path,
    checkpoint: Path,
    texts: list[str],
    resident_layers: int = 34,
    *,
    permutation: str | None = None,
) -> list[str]:
    if permutation is not None:
        _validate_order(permutation)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved.get("revision") != stream.REVISION:
        raise ValueError("checkpoint revision does not match the pinned flash base weights")
    classes = saved["classes"]
    if (
        not isinstance(classes, list)
        or not classes
        or not all(isinstance(name, str) for name in classes)
    ):
        raise ValueError("expected class names in the checkpoint")
    # match the backbone loader's local path override and keep progress off stdout.
    weights = Path(os.environ.get("DEEPSEEK_WEIGHTS", weights))
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    # the five task checkpoints use a different readout prompt from banking77.
    suffix = "\nIntent:" if saved.get("task", "banking77") == "banking77" else "\nLabel:"
    ids, mask = banking.pad(tokenizer, banking.encode(tokenizer, texts, suffix_text=suffix))
    with redirect_stdout(sys.stderr):
        backbone = load_backbone(weights, "cuda", resident_layers)
    model = AllLayerClassifier(*backbone, classes=len(classes), rank=8).eval()
    if saved.get("arm") in ("lora", "both", "last_bias", "joint_scalar"):
        lowdim.configure(model, saved["arm"])
        lowdim.restore(model, saved)
    else:
        model.restore(saved["snapshot"])
    with final_ffn_permutation(model, permutation) if permutation is not None else nullcontext():
        logits = model(ids, mask)
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite prediction logits")
    return [classes[i] for i in logits.argmax(dim=1).tolist()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--resident-layers", type=int, default=34)
    parser.add_argument(
        "--final-ffn-permutation",
        type=_validate_order,
        help="override the final residual mixer, including any learned shift. "
        "2431 sends streams 2, 4, 3, 1 to slots 1 through 4. omit for native routing.",
    )
    parser.add_argument("--text", action="extend", nargs="+", required=True)
    args = parser.parse_args()
    labels = predict(
        args.weights,
        args.checkpoint,
        args.text,
        args.resident_layers,
        permutation=args.final_ffn_permutation,
    )
    print(json.dumps(labels))


if __name__ == "__main__":
    main()
