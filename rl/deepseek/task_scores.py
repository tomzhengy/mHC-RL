"""paired comparisons of lora, jointly learned routing and transferred routing."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from .pair_sweep import _exact_p, _holm

TASKS = ("sst2", "trec", "emotion", "agnews", "snli")
ARMS = ("lora", "joint", "transfer")
SUPPLEMENTARY = ("joint04", "fixed6")
SUPPLEMENTARY_ARMS = ("lora", "joint", *SUPPLEMENTARY)
SUPPLEMENTARY_PAIRS = ((2, 0), (3, 0), (2, 1), (3, 1), (2, 3))
SEEDS = (41, 42, 43)
MEASURES = ("accuracy", "nll")
PAIRS = ((1, 0), (2, 0), (1, 2))


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_task(root, name, data=None):
    file = root / name / "predictions.pt"
    record = torch.load(file, weights_only=True, map_location="cpu")
    labels = record["labels"]
    logits = record["logits"]
    if tuple(record["seeds"]) != SEEDS:
        raise ValueError(f"{name} requires seeds {SEEDS} in that order")
    if labels.dtype != torch.long or labels.ndim != 1 or labels.numel() < 2:
        raise ValueError(f"invalid labels for {name}")
    count = len(labels)
    expected_classes = None
    fingerprint = {"predictions_sha256": digest(file)}
    if data is not None and name in TASKS:
        source = data / (name + ".json")
        supplied = json.loads(source.read_text())
        expected_classes = len(supplied["classes"])
        ordered = torch.tensor([r[1] for r in supplied["test"]], dtype=torch.long)
        if not torch.equal(labels, ordered):
            raise ValueError(f"reference label mismatch for {name}")
        fingerprint["reference_sha256"] = digest(source)
    arms = ARMS
    if name in TASKS and any(arm in logits for arm in SUPPLEMENTARY):
        if not all(arm in logits for arm in SUPPLEMENTARY):
            raise ValueError(f"{name} requires both supplementary arms joint04 and fixed6")
        arms += SUPPLEMENTARY
    entries = []
    for arm in arms:
        scores = logits[arm]
        if not isinstance(scores, torch.Tensor) or scores.dtype != torch.float32:
            raise ValueError(f"invalid scores for {name} {arm}")
        if scores.ndim != 3 or scores.shape[:2] != (len(SEEDS), count):
            raise ValueError(f"unexpected shape for {name} {arm}")
        classes = scores.shape[2]
        if expected_classes is None:
            expected_classes = classes
        if (
            classes != expected_classes
            or classes < 2
            or labels.min() < 0
            or labels.max() >= classes
        ):
            raise ValueError(f"invalid class count or label range for {name} {arm}")
        if not scores.isfinite().all():
            raise ValueError(f"nonfinite logits for {name} {arm}")
        correct = (scores.argmax(2) == labels).double()
        index = labels[None, :, None].expand(len(SEEDS), -1, -1)
        nll = -scores.double().log_softmax(2).gather(2, index).squeeze(-1)
        entries.append(torch.stack([correct, nll], dim=-1))
    # axis order is request, seed, arm and metric.
    values = torch.stack(entries, dim=2).transpose(0, 1).contiguous().numpy()
    return values, dict(
        **fingerprint,
        requests=count,
        classes=expected_classes,
        label_counts=torch.bincount(labels, minlength=expected_classes).tolist(),
    )


def sign_p(weights):
    """two-sided sign-flip test of the sum over paired request totals."""
    return _exact_p(np.asarray(weights, dtype=np.int64)[None, :])


def holm(raw):
    results = {name: {"exact_p": value} for name, value in raw.items()}
    _holm(results.values())
    return {name: result["holm_p"] for name, result in results.items()}


def resample_weights(rng, draws, size):
    indices = rng.integers(size, size=(draws, size), dtype=np.int64)
    indices += np.arange(draws)[:, None] * size
    return np.bincount(indices.ravel(), minlength=draws * size).reshape(draws, size) / size


def item_draws(values, seed_weights, rng):
    draws = len(seed_weights)
    fixed = np.empty((draws, *values.shape[2:]), dtype=np.float64)
    crossed = np.empty_like(fixed)
    for start in range(0, draws, 128):
        block = slice(start, min(start + 128, draws))
        freq = resample_weights(rng, block.stop - start, len(values))
        sample = np.einsum("bn,nsam->bsam", freq, values)
        fixed[block] = sample.mean(1)
        crossed[block] = np.einsum("bs,bsam->bam", seed_weights[block], sample)
    return fixed, crossed


def summary(estimates, draws, arms=ARMS, pairs=PAIRS):
    means = estimates.mean(0)
    metrics = {
        arm: {name: float(means[j, m]) for m, name in enumerate(MEASURES)}
        for j, arm in enumerate(arms)
    }
    per_seed = []
    for seed, row in zip(SEEDS, estimates, strict=True):
        per_seed.append(
            {
                "seed": seed,
                **{
                    arm: {name: float(row[j, m]) for m, name in enumerate(MEASURES)}
                    for j, arm in enumerate(arms)
                },
            }
        )
    deltas = {}
    for a, b in pairs:
        key = arms[a] + "_minus_" + arms[b]
        deltas[key] = {}
        for i, name in enumerate(MEASURES):
            diff = estimates[:, a, i] - estimates[:, b, i]
            d = {
                "mean": float(diff.mean()),
                "by_seed": diff.tolist(),
                "ci95": {
                    mode: np.quantile(v[:, a, i] - v[:, b, i], [0.025, 0.975]).tolist()
                    for mode, v in draws.items()
                },
            }
            deltas[key][name] = d
    return {"metrics": metrics, "by_seed": per_seed, "contrasts": deltas}


def task_report(values, info, seed_weights, rng, arms=ARMS, pairs=PAIRS):
    estimates = values.mean(0)
    fixed, crossed = item_draws(values, seed_weights, rng)
    draws = {"requests": fixed, "requests_seeds": crossed}
    stats = summary(estimates, draws, arms, pairs)
    for a, b in pairs:
        key = arms[a] + "_minus_" + arms[b]
        diff = (values[:, :, a, 0] - values[:, :, b, 0]).astype(np.int64)
        d = stats["contrasts"][key]["accuracy"]
        d["wins_by_seed"] = (diff > 0).sum(0).tolist()
        d["losses_by_seed"] = (diff < 0).sum(0).tolist()
        if "transfer" not in (arms[a], arms[b]):
            weights = diff.sum(1)
            d["nonzero_requests"] = int((weights != 0).sum())
            d["exact_p"] = sign_p(weights)
    return {**info, **stats}, estimates, draws


def _panel(records, source, seed_weights, task_weights, arms, pairs):
    indices = [(ARMS + SUPPLEMENTARY).index(arm) for arm in arms]
    tasks, estimates, samples = {}, [], []
    tests = {}
    for i, (name, (values, info)) in enumerate(records.items()):
        # recreating the generator pairs each supplementary bootstrap with the primary one.
        row, score, dist = task_report(
            values.take(indices, axis=2),
            info,
            seed_weights,
            np.random.default_rng(source[i + 2]),
            arms,
            pairs,
        )
        tasks[name] = row
        estimates.append(score)
        samples.append(dist)
        for key, contrast in row["contrasts"].items():
            if "exact_p" in contrast["accuracy"]:
                tests.setdefault(key, []).append(contrast["accuracy"])

    for family in tests.values():
        _holm(family)
    if len(tests) > 1:
        pooled = [test for family in tests.values() for test in family]
        for i, value in holm({i: test["exact_p"] for i, test in enumerate(pooled)}).items():
            pooled[i]["holm_all_25_p"] = value
    all_draws = {k: np.stack([d[k] for d in samples]) for k in samples[0]}
    combined = {k: v.mean(0) for k, v in all_draws.items()}
    combined["requests_seeds_tasks"] = np.einsum(
        "bt,tbam->bam", task_weights, all_draws["requests_seeds"]
    )
    task_means = np.stack(estimates).mean(1)
    # all possible resamples of five tasks, retaining their full data and seeds.
    task_orders = np.array(list(product(range(len(TASKS)), repeat=len(TASKS))))
    combined["tasks_only"] = task_means[task_orders].mean(1)
    overall = summary(np.stack(estimates).mean(0), combined, arms, pairs)
    return {"overall": overall, "tasks": tasks}


def analyze(root, draws=20000, rng_seed=20261213, data=None):
    if draws < 1000:
        raise ValueError("at least 1000 draws required")
    source = np.random.SeedSequence(rng_seed).spawn(len(TASKS) + 3)
    seed_weights = resample_weights(np.random.default_rng(source[0]), draws, len(SEEDS))
    task_weights = resample_weights(np.random.default_rng(source[1]), draws, len(TASKS))
    records = {name: read_task(root, name, data) for name in TASKS}
    widths = {values.shape[2] for values, _ in records.values()}
    if len(widths) != 1:
        raise ValueError("supplementary arms must be present on all five tasks or none")
    primary = _panel(records, source, seed_weights, task_weights, ARMS, PAIRS)
    result = {
        "method": {
            "tasks": list(TASKS),
            "seeds": list(SEEDS),
            "draws": draws,
            "rng_seed": rng_seed,
            "primary": "Equal-weight mean joint minus LoRA accuracy across five tasks. Accuracy in fractions. Log loss in nats, lower is better.",
            "prespecified_interval": "requests. Percentile 95% intervals resample test requests with replacement independently within task, paired over all conditions and seeds.",
            "sensitivity": "requests_seeds adds one shared with-replacement draw of the three seed indices for all tasks per replicate. requests_seeds_tasks additionally resamples the five task identities, reusing each task's paired bootstrap estimate when it appears multiple times. tasks_only enumerates all 3125 ordered task resamples with requests and seeds held fixed.",
            "caution": "Only five selected tasks and three seeds. Random task and seed intervals are sensitivity analyses. Intervals are pointwise. Each training split is fixed.",
            "tests": "For joint minus LoRA accuracy only, swap conditions by request jointly over seeds and compute the two-sided exact probability of an absolute seed-summed change at least as large as observed. Holm adjustment across the five tasks only. Transfer contrasts are descriptive. Banking77 is a separate reused task.",
            "reference_check": "test label order and class count checked for the five tasks"
            if data
            else "no external label file supplied",
            "score_sha256": digest(Path(__file__)),
        },
        "primary": primary["overall"]["contrasts"]["joint_minus_lora"]["accuracy"],
        **primary,
    }
    if widths != {len(ARMS)}:
        result["supplementary"] = {
            "method": "Exploratory comparisons using the same paired intervals and exact tests. Holm adjustment across five tasks per accuracy contrast (holm_p) and separately across all 25 supplementary accuracy tests (holm_all_25_p).",
            **_panel(
                records,
                source,
                seed_weights,
                task_weights,
                SUPPLEMENTARY_ARMS,
                SUPPLEMENTARY_PAIRS,
            ),
        }
    if (root / "banking77" / "predictions.pt").exists():
        values, info = read_task(root, "banking77")
        result["banking77"] = task_report(
            values, info, seed_weights, np.random.default_rng(source[-1])
        )[0]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--draws", type=int, default=20000)
    parser.add_argument("--rng-seed", type=int, default=20261213)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = analyze(args.root, args.draws, args.rng_seed, args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temp.replace(args.output)
    print(
        json.dumps(
            {"primary": result["primary"], "metrics": result["overall"]["metrics"]}, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
