"""recompute paired banking77 results from saved logits, with offline split verification."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean

import torch
from transformers import AutoTokenizer

from . import banking, paired, stream
from .tune import _metrics


def _digest(*tensors):
    return hashlib.sha256(b"".join(x.numpy().tobytes() for x in tensors)).hexdigest()


def _recipe(root, expected):
    recipe = json.loads((root / "recipe.json").read_text())
    for key, value in expected.items():
        if recipe.get(key) != value:
            raise ValueError(f"{root}: mismatched {key}")
    seeds = recipe["seeds"]
    if not seeds or any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("expected distinct integer seeds")
    return seeds


def _read(path, labels, indices, classes, arms):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    for key, expected in (("labels", labels), ("indices", indices)):
        value = saved[key]
        if value.dtype != torch.long or not torch.equal(value, expected):
            raise ValueError(f"{path}: mismatched {key}")
    scores = {}
    for arm in arms:
        x = saved["logits"].get(arm)
        if x is None or x.shape != (len(labels), classes) or x.dtype != torch.float32:
            raise ValueError(f"{path}: missing or invalid {arm} logits")
        if not torch.isfinite(x).all():
            raise ValueError(f"{path}: nonfinite {arm} logits")
        scores[arm] = x
    return scores


def _compare(labels, runs, arm_name="both"):
    by_seed = []
    bootstrap = []
    for seed, scores in runs.items():
        metrics = {}
        for arm, logits in scores.items():
            entry = _metrics(logits.double(), labels)
            entry["accuracy"] = (logits.argmax(1) == labels).double().mean().item()
            metrics[arm] = entry
        metrics["delta"] = {k: v - metrics["lora"][k] for k, v in metrics[arm_name].items()}
        by_seed.append({"seed": seed, **metrics})
        # the existing paired bootstrap calls its alternative arm joint. draw each
        # request once per sample position and reuse it across every seed and arm.
        bootstrap.append(
            {"labels": labels, "logits": {"lora": scores["lora"], "joint": scores[arm_name]}}
        )
    means = {
        arm: {key: fmean(row[arm][key] for row in by_seed) for key in by_seed[0][arm]}
        for arm in ("lora", arm_name, "delta")
    }
    return {
        "requests": len(labels),
        "per_seed": by_seed,
        "mean": means,
        "paired_accuracy_delta_ci95": paired._compare(bootstrap)["paired_item_ci95"],
    }


def assess(output, reference, data, tokenizer, last_bias=None):
    for split in banking.DIGESTS:
        if not (data / f"{split}.csv").is_file():
            raise FileNotFoundError(data / f"{split}.csv")
    ids, mask, y, splits, classes = banking.prepare(data, tokenizer, False)
    x, w, labels, indices = banking.fresh(data, tokenizer)
    common = {
        "model": stream.MODEL_ID,
        "revision": stream.REVISION,
        "dataset_revision": banking.DATA_REVISION,
        "classes": classes,
        "split_sizes": {name: len(rows) for name, rows in splits.items()},
        "prompt_sha256": _digest(ids, mask),
        "smoke": False,
    }
    fresh = {
        "fresh_size": len(indices),
        "fresh_rows_hash": _digest(indices),
        "fresh_sampling_seed": 20261212,
        "epochs": 2,
    }
    seeds = _recipe(output, common | fresh)
    count = len(classes)
    primary = {
        seed: _read(output / str(seed) / "fresh.pt", labels, indices, count, ("lora", "both"))
        for seed in seeds
    }
    results = {
        "prompt_sha256": common["prompt_sha256"],
        "fresh_rows_hash": fresh["fresh_rows_hash"],
        "fresh_prompt_sha256": _digest(x, w),
        "comparison": "each variant minus lora, accuracy and macro F1 in fractions, lower NLL is better",
        "interval": "paired request bootstrap with 10000 draws, conditional on the observed seeds",
        "fresh": _compare(labels, primary),
    }
    if last_bias is not None:
        extra_seeds = _recipe(last_bias, common | fresh | {"arm": "last_bias"})
        if set(extra_seeds) != set(seeds):
            raise ValueError("unpaired last bias seeds")
        extra = {}
        for seed, scores in primary.items():
            path = last_bias / str(seed) / "fresh.pt"
            extra[seed] = {"lora": scores["lora"]} | _read(
                path, labels, indices, count, ("last_bias",)
            )
        results["fresh_last_bias_exploratory"] = _compare(labels, extra, "last_bias")
    if reference is not None:
        if not set(seeds).issubset(_recipe(reference, common)):
            raise ValueError("missing reference seed")
        rows = splits["test"]
        secondary = {}
        for seed in seeds:
            path = Path(str(seed)) / "predictions.pt"
            a = _read(reference / path, y[rows], rows, count, ("lora",))
            b = _read(output / path, y[rows], rows, count, ("both",))
            secondary[seed] = a | b
        results["official_secondary"] = _compare(y[rows], secondary)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="lowdim run directory")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--weights", type=Path, help="local tokenizer directory, defaults to cache")
    parser.add_argument("--last-bias", type=Path, help="optional last-bias ablation directory")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument(
        "--reference", type=Path, help="all-layer run for secondary test comparison"
    )
    choice.add_argument(
        "--fresh-only", action="store_true", help="score only the unused train rows"
    )
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(
        args.weights or stream.MODEL_ID, revision=stream.REVISION, local_files_only=True
    )
    results = assess(args.output, args.reference, args.data, tokenizer, args.last_bias)
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
