"""paired screening of each final-block stream pair with a fixed or continued head."""

import json
from itertools import combinations

import numpy as np
import torch

from . import paired, tune


def _exact_p(changes):
    # each request contributes one sign. retain dependence across all seed replicas.
    totals = changes.sum(0).tolist()
    observed = abs(sum(totals))
    if not observed:
        return 1.0
    distribution = [1]
    for weight in map(abs, totals):
        if weight:
            high = [0] * weight + distribution
            low = distribution + [0] * weight
            distribution = [a + b for a, b in zip(high, low, strict=True)]
    span = len(distribution) - 1
    return sum(c for i, c in enumerate(distribution) if abs(2 * i - span) >= observed) / sum(
        distribution
    )


def _holm(results):
    running = 0.0
    for i, entry in enumerate(sorted(results, key=lambda x: x["exact_p"])):
        running = max(running, min(1.0, (len(results) - i) * entry["exact_p"]))
        entry["holm_p"] = running


def _compare(control, scores, labels):
    changes = (scores.argmax(-1) == labels).long() - (control.argmax(-1) == labels).long()
    samples = [
        {"labels": labels, "logits": {"lora": a, "joint": b}}
        for a, b in zip(control, scores, strict=True)
    ]
    return {
        "accuracy": (scores.argmax(-1) == labels).double().mean().item(),
        "control_accuracy": (control.argmax(-1) == labels).double().mean().item(),
        "delta_accuracy": changes.double().mean().item(),
        "per_seed_delta": changes.double().mean(1).tolist(),
        "paired_item_ci95": paired._compare(samples)["paired_item_ci95"],
        "exact_p": _exact_p(changes),
    }


def run(weights, heads, cache, y, splits, output, holdout, fresh):
    from .suffix_bias import _classifier, _fit, _score

    n = len(weights["head_base"])
    trials, validation, selected = {}, {}, {}
    for mode in ("fixed", "continued"):
        for pair in (None, *combinations(range(1, n + 1), 2)):
            key = mode + ("_control" if pair is None else f"_{pair[0]}{pair[1]}")
            trials[key] = [
                _fit(
                    weights,
                    head,
                    cache,
                    y,
                    splits,
                    seed,
                    0.1 if pair else 0.0,
                    pair,
                    mode == "fixed",
                )
                for seed, head in heads.items()
            ]
            validation[key] = float(np.mean([x["val_nll"] for x in trials[key]]))
        candidates = [k for k in trials if k.startswith(mode + "_") and not k.endswith("_control")]
        selected[mode] = min(candidates, key=validation.get)
    # record validation decisions before touching the holdout.
    output.mkdir(exist_ok=False, parents=True)
    (output / "selection.json").write_text(
        json.dumps({"validation_nll": validation, "selected": selected}, indent=2, allow_nan=False)
        + "\n"
    )
    _, _, labels, indices = fresh()
    frozen = torch.load(holdout / "suffix/frozen.pt", map_location="cpu", weights_only=True)
    native, _ = _classifier(weights, next(iter(heads.values())), 0.0)
    tune._replay(native, frozen["streams"], frozen["branch"], frozen["features"], 128)
    rows = torch.arange(len(labels))
    for seed in heads:
        file = torch.load(holdout / str(seed) / "fresh.pt", map_location="cpu", weights_only=True)
        if not torch.equal(file["indices"], indices) or not torch.equal(file["labels"], labels):
            raise ValueError("mismatched paired request order")
    logits, results = {}, {}
    for key, fits in trials.items():
        scores = []
        for fit in fits:
            model, _ = _classifier(fit["weights"], fit["classifier"], 0.0)
            scores.append(_score(model, frozen, rows))
        logits[key] = torch.stack(scores)
        if key.endswith("_control"):
            continue
        baseline = logits[key.split("_")[0] + "_control"]
        results[key] = _compare(baseline, logits[key], labels)
        results[key]["shifts"] = [x["shift"] for x in fits]
    _holm(results.values())
    torch.save(
        {"labels": labels, "indices": indices, "seeds": list(heads), "logits": logits},
        output / "predictions.pt",
    )
    (output / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print({k: results[k] for k in selected.values()})
