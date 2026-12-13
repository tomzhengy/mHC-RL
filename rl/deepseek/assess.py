"""recompute paired banking77 results from saved logits, with offline split verification."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean

import torch
from transformers import AutoTokenizer

from . import banking, paired, stream
from .constrained import FLASH_PAIR
from .lowdim import SCALAR_RATES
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


def _read(path, labels, indices, classes, arms, *, seeds=None):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    for key, expected in (("labels", labels), ("indices", indices)):
        value = saved[key]
        if value.dtype != torch.long or not torch.equal(value, expected):
            raise ValueError(f"{path}: mismatched {key}")
    shape = (len(labels), classes)
    if seeds is not None:
        if saved.get("seeds") != seeds:
            raise ValueError(f"{path}: mismatched seed order")
        shape = (len(seeds), *shape)
    scores = {}
    for arm in arms:
        x = saved["logits"].get(arm)
        if x is None or x.shape != shape or x.dtype != torch.float32:
            raise ValueError(f"{path}: missing or invalid {arm} logits")
        if not torch.isfinite(x).all():
            raise ValueError(f"{path}: nonfinite {arm} logits")
        scores[arm] = x
    return scores


def _compare(labels, runs, arm_name="both", baseline="lora"):
    by_seed = []
    bootstrap = []
    for seed, scores in runs.items():
        metrics = {}
        for arm, logits in scores.items():
            entry = _metrics(logits.double(), labels)
            entry["accuracy"] = (logits.argmax(1) == labels).double().mean().item()
            metrics[arm] = entry
        metrics["delta"] = {k: v - metrics[baseline][k] for k, v in metrics[arm_name].items()}
        by_seed.append({"seed": seed, **metrics})
        # the existing paired bootstrap calls its alternative arm joint. draw each
        # request once per sample position and reuse it across every seed and arm.
        bootstrap.append(
            {"labels": labels, "logits": {"lora": scores[baseline], "joint": scores[arm_name]}}
        )
    means = {
        arm: {key: fmean(row[arm][key] for row in by_seed) for key in by_seed[0][arm]}
        for arm in (baseline, arm_name, "delta")
    }
    return {
        "requests": len(labels),
        "per_seed": by_seed,
        "mean": means,
        "paired_accuracy_delta_ci95": paired._compare(bootstrap)["paired_item_ci95"],
    }


def _against_transfer(folder, joint, labels, indices, count):
    config = json.loads((folder / "summary.json").read_text())
    if (
        config.get("pair") != list(FLASH_PAIR)
        or config.get("freeze_head") is not False
        or config.get("selected_rate") != SCALAR_RATES["shift"]
    ):
        raise ValueError("expected a matching scalar transfer from a continued classifier")
    saved = _read(
        folder / "predictions.pt", labels, indices, count, ("lora", "transfer"), seeds=list(joint)
    )
    paired_runs = {}
    for i, (seed, run) in enumerate(joint.items()):
        # the offline transfer replays the last block from cached features. compare
        # its unmodified logits to the original control before pairing treatments.
        actual, replay = run["lora"], saved["lora"][i]
        error = (actual - replay).norm(dim=1)
        if (error > 0.02 * actual.norm(dim=1)).any() or not torch.equal(
            actual.argmax(1), replay.argmax(1)
        ):
            raise ValueError(f"seed {seed}: mismatched transfer control")
        paired_runs[seed] = {"transfer": saved["transfer"][i], "joint_scalar": run["joint_scalar"]}
    return _compare(labels, paired_runs, "joint_scalar", "transfer")


def assess(output, reference, data, tokenizer, last_bias=None, joint_scalar=None, transfer=None):
    if transfer is not None and joint_scalar is None:
        raise ValueError("transfer comparison requires joint scalar predictions")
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
    for arm, folder in (("last_bias", last_bias), ("joint_scalar", joint_scalar)):
        if folder is None:
            continue
        expected = common | fresh | {"arm": arm}
        if arm == "joint_scalar":
            expected.update(pair=list(FLASH_PAIR), lr=SCALAR_RATES)
        extra_seeds = _recipe(folder, expected)
        if set(extra_seeds) != set(seeds):
            raise ValueError(f"unpaired {arm} seeds")
        extra = {}
        for seed, scores in primary.items():
            path = folder / str(seed) / "fresh.pt"
            extra[seed] = {"lora": scores["lora"]} | _read(path, labels, indices, count, (arm,))
        results[f"fresh_{arm}_exploratory"] = _compare(labels, extra, arm)
        if arm == "joint_scalar" and transfer is not None:
            results["comparison"] = (
                "deltas use lora as baseline except for joint minus transfer, which uses "
                "the transferred scalar. Accuracy and macro F1 are fractions. Lower NLL is better."
            )
            results["fresh_joint_minus_transfer_exploratory"] = _against_transfer(
                transfer, extra, labels, indices, count
            )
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
    parser.add_argument(
        "--joint-scalar", type=Path, help="optional jointly trained scalar run directory"
    )
    parser.add_argument(
        "--transfer", type=Path, help="compare joint scalar against a suffix_bias --pair 1 4 run"
    )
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
    results = assess(
        args.output,
        args.reference,
        args.data,
        tokenizer,
        args.last_bias,
        args.joint_scalar,
        args.transfer,
    )
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
