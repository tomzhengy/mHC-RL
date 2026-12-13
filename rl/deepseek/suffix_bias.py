"""fit and transfer only the final feed-forward block's residual mixing biases."""

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrize import register_parametrization
from transformers import AutoTokenizer

from . import banking, paired, stream, tune

GRID = (1e-4, 1e-3, 1e-2, 1e-1)


class PairShift(nn.Module):
    """shift a single symmetric stream pair before sinkhorn, leaving the gates fixed."""

    def __init__(self, n, pair):
        super().__init__()
        i, j = pair
        if not 1 <= i < j <= n:
            raise ValueError("expected two distinct ascending one-based stream indices")
        v = torch.zeros(n)
        v[i - 1], v[j - 1] = 1, -1
        # add to both cross routes and subtract from both self routes.
        self.register_buffer(
            "direction", torch.cat([torch.zeros(2 * n), -torch.outer(v, v).flatten()])
        )
        self.shift = nn.Parameter(torch.zeros(()))

    def forward(self, base):
        return base + self.shift * self.direction


def _classifier(weights, head, rate, pair=None, freeze_head=False):
    model = tune.SuffixClassifier(weights, len(head["bias"]), "head")
    model.classifier.load_state_dict(head)
    model.classifier.requires_grad_(not freeze_head)
    groups = [] if freeze_head else [{"params": list(model.classifier.parameters()), "lr": 1e-4}]
    if rate:
        n = model.hc.hc_mult
        if pair is None:
            bias = tune._TrainRows(model.hc.base, 2 * n, len(model.hc.base))
        else:
            bias = PairShift(n, pair)
        register_parametrization(model.hc, "base", bias)
        groups.append({"params": list(bias.parameters()), "lr": rate})
    return model, groups


@torch.no_grad()
def _score(model, cache, rows):
    return torch.cat([model(cache["streams"][i], cache["branch"][i]) for i in rows.split(128)])


def _fit(weights, head, cache, labels, splits, seed, rate, pair=None, freeze_head=False):
    model, groups = _classifier(weights, head, rate, pair, freeze_head)
    opt = torch.optim.AdamW(groups, weight_decay=0.0) if groups else None
    train, val = splits["train"], splits["val"]
    generator = torch.Generator().manual_seed(seed)
    best = None
    for epoch in range(1, 4 if opt else 2):
        batches = train[torch.randperm(len(train), generator=generator)].split(64) if opt else ()
        for rows in batches:
            opt.zero_grad(set_to_none=True)
            scores = model(cache["streams"][rows], cache["branch"][rows])
            loss = F.cross_entropy(scores, labels[rows])
            loss.backward()
            for group in groups:
                torch.nn.utils.clip_grad_norm_(group["params"], 1.0, error_if_nonfinite=True)
            opt.step()
        nll = F.cross_entropy(_score(model, cache, val), labels[val])
        if not torch.isfinite(nll):
            raise ValueError("nonfinite validation loss")
        if best is None or nll.item() < best["val_nll"]:
            best = {
                "epoch": epoch,
                "val_nll": nll.item(),
                "lr": rate,
                "arm": "head",
                "weights": {**weights, "hc_base": model.hc.base.detach().clone()},
                "classes": model.classifier.out_features,
                "classifier": deepcopy(model.classifier.state_dict()),
            }
            if pair is not None and rate:
                best["pair"] = list(pair)
                best["shift"] = model.hc.parametrizations.base[0].shift.item()
    return best


def fit_grid(weights, heads, cache, labels, splits, pair=None, freeze_head=False):
    # each seed selects its epoch independently. select one shared rate using validation only.
    rates = GRID if pair is None else (0.1,)
    trials = {
        rate: {
            s: _fit(weights, h, cache, labels, splits, s, rate, pair, freeze_head)
            for s, h in heads.items()
        }
        for rate in (0.0, *rates)
    }
    losses = {
        rate: sum(c["val_nll"] for c in group.values()) / len(group)
        for rate, group in trials.items()
    }
    best = min(rates, key=losses.get)
    return {"control": trials[0.0], "bias": trials[best]}, losses


def transfer_shift(ref, trial, weights):
    """pack the exact scalar change with the original lora classifier for full inference."""
    if ref["arm"] != "lora" or ref["revision"] != stream.REVISION:
        raise ValueError("expected a pinned lora control")
    old = ref["snapshot"]
    last = max(int(k.split(".")[1]) for k in old if k.startswith("layers."))
    prefix = f"layers.{last}.ffn_hc"
    n = len(weights["head_base"])
    if not torch.equal(old[prefix + ".parametrizations.fn.0.rows"], weights["hc_fn"][n:]):
        raise ValueError("unexpected change to the last ffn projection")
    shift = PairShift(n, trial["pair"]).direction * trial["shift"]
    if not torch.equal(weights["hc_base"] + shift, trial["weights"]["hc_base"]):
        raise ValueError("scalar shift does not reconstruct the evaluated mixing biases")
    snapshot = {k: v for k, v in old.items() if not k.endswith(".parametrizations.fn.0.rows")}
    snapshot[prefix + ".mix_bias"] = shift[2 * n :].clone()
    return {
        **ref,
        "arm": "last_bias",
        "snapshot": snapshot,
        "transfer": {"pair": trial["pair"], "shift": trial["shift"]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "heads", "reference", "holdout", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument(
        "--pair",
        nargs=2,
        type=int,
        metavar=("I", "J"),
        help="fit one scalar on this stream pair at rate 0.1, using one-based indices",
    )
    parser.add_argument("--freeze-head", action="store_true", help="keep the warm classifier fixed")
    parser.add_argument(
        "--all-pairs",
        action="store_true",
        help="evaluate both head settings and adjust the full pair family with Holm",
    )
    args = parser.parse_args()
    if args.all_pairs and (args.freeze_head or args.pair):
        parser.error("--all-pairs runs both head settings over every pair")
    tokenizer = AutoTokenizer.from_pretrained(stream.MODEL_ID, revision=stream.REVISION)
    ids, mask, y, splits, names = banking.prepare(args.data, tokenizer, False)
    digest = hashlib.sha256(ids.numpy().tobytes() + mask.numpy().tobytes()).hexdigest()
    recipe = json.loads((args.holdout / "recipe.json").read_text())
    if recipe["prompt_sha256"] != digest or recipe["smoke"] or recipe["classes"] != names:
        raise ValueError("mismatched holdout")
    cache = load_file(args.features)
    weights = {k: v for k, v in cache.items() if k not in ("streams", "branch", "features")}
    seeds = recipe["seeds"]
    heads = {s: paired._warm_start(args.heads, s, names, digest) for s in seeds}
    for s in seeds:
        head = torch.load(args.heads / f"head-{s}.pt", map_location="cpu", weights_only=True)
        torch.testing.assert_close(head["weights"], weights, atol=0, rtol=0)
    control, _ = _classifier(weights, heads[seeds[0]], 0.0)
    tune._replay(control, cache["streams"], cache["branch"], cache["features"], 128)
    if args.all_pairs:
        from . import pair_sweep

        return pair_sweep.run(
            weights,
            heads,
            cache,
            y,
            splits,
            args.output,
            args.holdout,
            lambda: banking.fresh(args.data, tokenizer),
        )
    selected, losses = fit_grid(weights, heads, cache, y, splits, args.pair, args.freeze_head)
    args.output.mkdir(exist_ok=False, parents=True)
    for arm, group in selected.items():
        for seed, checkpoint in group.items():
            torch.save(checkpoint, args.output / f"{arm}-{seed}.pt")
    _, _, labels, indices = banking.fresh(args.data, tokenizer)
    rows = torch.arange(len(labels))
    logits = {k: [] for k in ("control", "bias", "lora", "transfer")}
    for key in ["frozen", *seeds]:
        values = torch.load(
            args.holdout / "suffix" / f"{key}.pt", map_location="cpu", weights_only=True
        )
        tune._replay(control, values["streams"], values["branch"], values["features"], 128)
        for seed in seeds if key == "frozen" else [key]:
            if key == "frozen":
                for arm in ("control", "bias"):
                    model = tune.load_model(args.output / f"{arm}-{seed}.pt")
                    logits[arm].append(_score(model, values, rows))
                continue
            paired_run = torch.load(
                args.holdout / str(seed) / "fresh.pt", map_location="cpu", weights_only=True
            )
            if not torch.equal(paired_run["indices"], indices) or not torch.equal(
                paired_run["labels"], labels
            ):
                raise ValueError("fresh sample mismatch")
            ref = torch.load(
                args.reference / str(seed) / "lora.pt", map_location="cpu", weights_only=True
            )
            if ref["arm"] != "lora" or ref["epoch"] != 2 or ref["revision"] != stream.REVISION:
                raise ValueError("incompatible lora control")
            if ref["seed"] != seed or ref["classes"] != names:
                raise ValueError("mismatched lora seed or class order")
            classifier = {k: ref["snapshot"]["classifier." + k] for k in ("weight", "bias")}
            for arm, source in (("lora", "control"), ("transfer", "bias")):
                model, _ = _classifier(selected[source][seed]["weights"], classifier, 0.0)
                logits[arm].append(_score(model, values, rows))
            diff = (paired_run["logits"]["lora"] - logits["lora"][-1]).norm(dim=1)
            if not (diff <= 0.02 * paired_run["logits"]["lora"].norm(dim=1)).all():
                raise ValueError("lora replay failed")
            if args.pair:
                adapted = transfer_shift(ref, selected["bias"][seed], weights)
                torch.save(adapted, args.output / f"transfer-{seed}.pt")
    scores = {k: torch.stack(v) for k, v in logits.items()}
    torch.save(
        {"logits": scores, "indices": indices, "labels": labels, "seeds": seeds},
        args.output / "predictions.pt",
    )
    summary = {
        "validation_nll": losses,
        "selected_rate": selected["bias"][seeds[0]]["lr"],
        "accuracy": {k: (v.argmax(-1) == labels).double().mean().item() for k, v in scores.items()},
    }
    summary["freeze_head"] = args.freeze_head
    if args.pair:
        summary["pair"] = args.pair
        summary["shifts"] = [selected["bias"][s]["shift"] for s in seeds]
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
