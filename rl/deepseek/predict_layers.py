"""classify requests with a saved all-layer adapter and local flash base weights."""

import argparse
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

import torch
from transformers import AutoTokenizer

from . import banking, lowdim, stream
from .all_layers import AllLayerClassifier
from .offload import load_backbone


@torch.no_grad()
def predict(
    weights: Path, checkpoint: Path, texts: list[str], resident_layers: int = 34
) -> list[str]:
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
    logits = model(ids, mask)
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite prediction logits")
    return [classes[i] for i in logits.argmax(dim=1).tolist()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--resident-layers", type=int, default=34)
    parser.add_argument("--text", action="extend", nargs="+", required=True)
    args = parser.parse_args()
    print(json.dumps(predict(args.weights, args.checkpoint, args.text, args.resident_layers)))


if __name__ == "__main__":
    main()
