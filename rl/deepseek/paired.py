"""compare end-to-end lora with and without all-layer hyper-connection updates."""

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from torch.nn import functional as F
from transformers import AutoTokenizer

from . import banking, stream
from .all_layers import AllLayerClassifier
from .offload import load_backbone
from .tune import _metrics

RATES = {"classifier": 1e-4, "lora": 5e-5, "mhc": 2e-6}


def _compare(predictions):
    targets = predictions[0]["labels"]
    if not all(torch.equal(run["labels"], targets) for run in predictions):
        raise ValueError("test labels differ between seeds")
    # resample requests jointly across seeds so the effective test size stays unchanged.
    correct = {
        arm: torch.stack([p["logits"][arm].argmax(1) == targets for p in predictions])
        for arm in ("lora", "joint")
    }
    delta = (correct["joint"].double() - correct["lora"].double()).numpy()
    values = delta.mean(axis=0)
    rng = np.random.default_rng(1234)
    draws = np.concatenate(
        [rng.choice(values, size=(100, len(values))).mean(axis=1) for _ in range(100)]
    )
    return {
        "accuracy": {arm: x.double().mean().item() for arm, x in correct.items()},
        "joint_minus_lora": values.mean().item(),
        "per_seed_delta": delta.mean(axis=1).tolist(),
        "paired_item_ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
    }


def _warm_start(directory, seed, names, digest):
    info = json.loads((directory / "summary.json").read_text())
    expected = {
        "model": stream.MODEL_ID,
        "revision": stream.REVISION,
        "classes": names,
        "dataset_revision": banking.DATA_REVISION,
        "prompt_sha256": digest,
        "smoke": False,
    }
    for k, v in expected.items():
        if info[k] != v:
            raise ValueError(f"mismatched classifier provenance: {k}")
    path = directory / f"head-{seed}.pt"
    if not any(
        r["seed"] == seed and r["checkpoint"] == path.name for r in info["arms"]["head"]["runs"]
    ):
        raise ValueError("classifier seed missing from source run")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["arm"] != "head" or checkpoint["classes"] != len(names):
        raise ValueError("expected a head-only warm start")
    return checkpoint["classifier"]


def _step(model, groups, optimizer, ids, mask, targets):
    optimizer.zero_grad(set_to_none=True)
    scores = model(ids, mask)
    loss = F.cross_entropy(scores, targets.to(scores.device))
    loss.backward()
    norms = {}
    for name, params in groups.items():
        if any(p.grad is None for p in params):
            raise RuntimeError(f"disconnected {name} parameters")
        # independent clipping prevents the extra group from changing lora's clip factor.
        norms[name] = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
    if not torch.isfinite(loss):
        raise ValueError("nonfinite training loss")
    optimizer.step()
    return scores.detach().cpu(), loss.item(), norms


@torch.no_grad()
def _evaluate(model, ids, mask, rows, batch_size):
    model.eval()
    scores = torch.cat([model(ids[i], mask[i]).cpu() for i in rows.split(batch_size)])
    if not torch.isfinite(scores).all():
        raise ValueError("nonfinite evaluation")
    return scores


def _changes(original, selected, n):
    diffs = {k: selected[k] - value for k, value in original.items()}
    updates = {
        "lora_b": [v for k, v in diffs.items() if k.endswith(".lora_b")],
        "post": [v[:n] for k, v in diffs.items() if k.endswith(".rows")],
        "mix": [v[n:] for k, v in diffs.items() if k.endswith(".rows")],
    }
    return {k: sum(bool(t.count_nonzero()) for t in tensors) for k, tensors in updates.items()}


def train_pair(model, data, output, seed, epochs, batch_size, eval_batch_size, *, smoke=False):
    ids, mask, labels, splits, names = data
    train, val, test = [splits[k] for k in ("train", "val", "test")]
    if min(
        len(train), len(val), len(test), epochs, batch_size, eval_batch_size
    ) < 1 or not torch.equal(
        torch.cat((train, val, test)).sort().values, torch.arange(len(labels))
    ):
        raise ValueError("expected positive budgets and nonoverlapping, exhaustive splits")
    if smoke:
        # use validation examples as mock test data. never evaluate test prompts in the probe.
        epochs = 1
        val, test = val[:eval_batch_size], val[-min(len(val), eval_batch_size) :]
    output.mkdir(parents=True, exist_ok=False)
    initial = model.snapshot()
    generator = torch.Generator().manual_seed(seed)
    orders = [train[torch.randperm(len(train), generator=generator)] for _ in range(epochs)]
    if smoke:
        orders = [orders[0][: 2 * batch_size]]
    first = None
    results, predictions = {}, {}
    for arm in ("lora", "joint"):
        torch.manual_seed(seed)
        model.restore(initial)
        model.set_mhc(arm == "joint")
        groups = {k: v for k, v in model.param_groups().items() if v[0].requires_grad}
        if {p for p in model.parameters() if p.requires_grad} != {
            p for g in groups.values() for p in g
        }:
            raise ValueError("unexpected trainable parameters")
        counts = {name: sum(p.numel() for p in group) for name, group in groups.items()}
        optimizer = torch.optim.AdamW(
            [{"params": group, "lr": RATES[name]} for name, group in groups.items()],
            weight_decay=0.0,
        )
        best_loss, history = float("inf"), []
        dst = output / f"{arm}.pt"
        print(f"{seed} {arm} trainable {counts}", flush=True)
        for epoch, order in enumerate(orders, 1):
            model.train()
            steps = []
            for step, rows in enumerate(order.split(batch_size), 1):
                start = time.monotonic()
                scores, loss, norms = _step(
                    model, groups, optimizer, ids[rows], mask[rows], labels[rows]
                )
                if epoch == step == 1:
                    if first is None:
                        first = scores
                    else:
                        torch.testing.assert_close(scores, first, rtol=0, atol=0)
                elapsed = time.monotonic() - start
                steps.append({"loss": loss, "seconds": elapsed, "grad_norms": norms})
                print(
                    f"{seed} {arm} epoch {epoch} step {step} loss {loss:.5f} {elapsed:.2f}s",
                    flush=True,
                )
            start = time.monotonic()
            validation = _evaluate(model, ids, mask, val, eval_batch_size)
            metrics = _metrics(validation, labels[val])
            history.append({"epoch": epoch, "steps": steps, "val": metrics})
            print(f"{seed} {arm} validation {metrics} {time.monotonic() - start:.2f}s", flush=True)
            if metrics["nll"] < best_loss:
                best_loss = metrics["nll"]
                tmp = dst.with_suffix(".tmp")
                torch.save(
                    {
                        "snapshot": model.snapshot(),
                        "arm": arm,
                        "seed": seed,
                        "epoch": epoch,
                        "classes": names,
                        "revision": stream.REVISION,
                    },
                    tmp,
                )
                tmp.replace(dst)
        del optimizer
        selected = torch.load(dst, map_location="cpu", weights_only=True)
        changed = _changes(initial, selected["snapshot"], model.cfg.hc_mult)
        if arm == "lora" and (changed["post"] or changed["mix"]):
            raise RuntimeError("frozen hyper-connections moved")
        if changed["lora_b"] != len(model.layers) * 3 or (
            arm == "joint" and not (changed["post"] and changed["mix"])
        ):
            raise RuntimeError(f"missing updates: {changed}")
        results[arm] = {
            "epoch": selected["epoch"],
            "history": history,
            "updated_sites": changed,
            "trainable": counts,
        }
        print(f"{seed} {arm} selected epoch {selected['epoch']} updates {changed}", flush=True)
    # select both checkpoints before scoring either on held-out examples.
    for arm, result in results.items():
        selected = torch.load(output / f"{arm}.pt", map_location="cpu", weights_only=True)
        model.restore(selected["snapshot"])
        start = time.monotonic()
        predictions[arm] = _evaluate(model, ids, mask, test, eval_batch_size)
        result["test"] = _metrics(predictions[arm], labels[test])
        print(f"{seed} {arm} evaluation complete in {time.monotonic() - start:.2f}s", flush=True)
    saved = {"labels": labels[test], "indices": test, "logits": predictions}
    torch.save(saved, output / "predictions.pt")
    (output / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    model.restore(initial)
    model.set_mhc(False)
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument(
        "--heads", type=Path, required=True, help="prior frozen-head run on the same prompts"
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--resident-layers", type=int, default=34)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.epochs, args.seeds = 1, args.seeds[:1]
    if (
        len(set(args.seeds)) != len(args.seeds)
        or min(args.epochs, args.batch_size, args.eval_batch_size) < 1
    ):
        parser.error("expected distinct seeds and positive budgets")
    args.weights = Path(os.environ.get("DEEPSEEK_WEIGHTS", args.weights))
    tokenizer = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
    data = banking.prepare(args.data, tokenizer, False)
    ids, mask, _, splits, names = data
    digest = hashlib.sha256(ids.numpy().tobytes() + mask.numpy().tobytes()).hexdigest()
    heads = {s: _warm_start(args.heads, s, names, digest) for s in args.seeds}
    args.output.mkdir(parents=True, exist_ok=False)
    recipe = dict(
        model=stream.MODEL_ID,
        revision=stream.REVISION,
        dataset_revision=banking.DATA_REVISION,
        prompt_sha256=digest,
        split_sizes={k: len(v) for k, v in splits.items()},
        classes=names,
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        lr=RATES,
        warm_start="head-only",
        optimizer="AdamW",
        weight_decay=0.0,
        group_clip_norm=1.0,
        rank=8,
        alpha=16,
        selection="minimum validation nll",
        **vars(args),
    )
    (args.output / "recipe.json").write_text(json.dumps(recipe, indent=2, default=str) + "\n")
    model = AllLayerClassifier(
        *load_backbone(args.weights, "cuda", args.resident_layers), classes=len(names)
    )
    runs = []
    for seed in args.seeds:
        torch.manual_seed(seed)
        # train_pair restores the starting point including zero b matrices and native mixing.
        for name, p in model.named_parameters():
            if name.endswith(".lora_a"):
                torch.nn.init.kaiming_uniform_(p, a=math.sqrt(5))
        model.classifier.load_state_dict(heads[seed])
        runs.append(
            train_pair(
                model,
                data,
                args.output / str(seed),
                seed,
                args.epochs,
                args.batch_size,
                args.eval_batch_size,
                smoke=args.smoke,
            )
        )
        print(f"peak gpu GiB {torch.cuda.max_memory_allocated() / 2**30:.2f}", flush=True)
    comparison = _compare(runs)
    (args.output / "summary.json").write_text(
        json.dumps(comparison, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(comparison), flush=True)


if __name__ == "__main__":
    main()
