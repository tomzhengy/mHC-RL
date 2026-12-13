"""paired all-layer flash lora, joint scalar and frozen-backbone scalar transfer."""

import argparse
import hashlib
import math
import os
from contextlib import ExitStack
from pathlib import Path

import torch
import transformers
from torch import nn
from transformers import AutoTokenizer

from . import lowdim, nanowhale, parallel, stream, suffix_bias, tune
from .all_layers import AllLayerClassifier
from .constrained import FLASH_PAIR, configure, extras
from .offload import load_backbone

TASKS = ("sst2", "trec", "agnews", "emotion", "snli")
SEEDS = (41, 42, 43)
GRAD_TOLERANCE = {"atol": 1e-7, "rtol": 1e-5}
ROUTING_CONTROLS = ("joint04", "fixed6")
FAST_RATES = {**lowdim.SCALAR_RATES, "shift": 0.4}
FIXED_SHIFT = 6.0


def _partition(data, smoke):
    ids, mask, labels, splits, classes = data
    train, val, test = (splits[k] for k in ("train", "val", "test"))
    if smoke:
        # all three miniature splits come from the training partition.
        train, val, test = train[:8], train[8:12], train[12:16]
    all_rows = torch.cat((train, val, test))
    if (
        not min(len(train), len(val), len(test))
        or len(all_rows.unique()) != len(all_rows)
        or all_rows.min() < 0
        or all_rows.max() >= len(ids)
    ):
        raise ValueError("expected nonempty disjoint splits")
    if not smoke and not torch.equal(labels[train].unique(), torch.arange(len(classes))):
        raise ValueError("training must cover all classes")
    fitting = torch.cat((train, val))
    index = torch.arange(len(fitting))
    fit = (
        ids[fitting],
        mask[fitting],
        labels[fitting],
        {"train": index[: len(train)], "val": index[len(train) :]},
        classes,
    )
    return fit, test


@torch.no_grad()
def _reset(model, classes):
    # only the frozen backbone survives between tasks.
    model.zero_grad(set_to_none=True)
    model.classifier = nn.Linear(
        model.cfg.hidden_size,
        len(classes),
        device=model.embedding_weight.device,
        dtype=torch.float32,
    )
    configure(model, "joint_scalar")
    for name, p in lowdim._adapters(model).items():
        if name.endswith(".lora_b"):
            p.zero_()
    last = model.layers[-1].ffn_hc
    weights = {"norm": model.norm.weight.cpu().clone()}
    for key in ("fn", "base", "scale"):
        weights["hc_" + key] = getattr(last, key).cpu().clone()
        weights["head_" + key] = getattr(model.head, "hc_" + key).cpu().clone()
    return weights


def _prepare(model, fit, seeds, output, smoke):
    ids, mask, y, splits, classes = fit
    weights = _reset(model, classes)
    _, (cache,) = lowdim._score([model], ids, mask, capture=True)
    heads, sources, records = {}, {}, {}
    for seed in seeds:
        torch.manual_seed(seed)
        shell = tune.SuffixClassifier(weights, len(classes), "head")
        if not heads:
            _, replay = tune._replay(
                shell, cache["streams"], cache["branch"], cache["features"], 128
            )
        warm = tune._fit(
            shell,
            lambda i, shell=shell: shell.classify(cache["features"][i]),
            y,
            splits["train"],
            splits["val"],
            seed,
            2 if smoke else 60,
            128,
        )
        heads[seed] = shell.classifier.state_dict()
        source = suffix_bias._fit(
            weights, heads[seed], cache, y, splits, seed, lowdim.SCALAR_RATES["shift"], FLASH_PAIR
        )
        lowdim._save(output / f"{seed}-source.pt", source)
        sources[seed] = source["shift"]
        records[seed] = {
            "warm": warm,
            "source": {k: source[k] for k in ("epoch", "shift", "val_nll")},
        }
    return heads, sources, records, replay


def _first_batch_hooks(stack, models, reference, control):
    # verify shared gradients before the first joint optimizer step. hooks self-remove
    # after one invocation to avoid synchronization on the remaining batches.
    def install(key, register, is_output=False):
        def observe(*args):
            handle.remove()
            tensor = args[-1] if is_output else args[0].grad
            value = tensor.detach().to("cpu", copy=True)
            if control:
                reference[key] = value
            elif is_output:
                torch.testing.assert_close(value, reference.pop(key), atol=0, rtol=0)
            else:
                torch.testing.assert_close(value, reference.pop(key), **GRAD_TOLERANCE)

        handle = stack.enter_context(register(observe))

    for i, model in enumerate(models):
        install((i, "logits"), model.classifier.register_forward_hook, True)
        for name, p in lowdim._adapters(model).items():
            install((i, name), p.register_post_accumulate_grad_hook)


def _train(models, fit, heads, output, records, smoke, task, routing_controls=False):
    seeds = list(heads)
    initial = []
    for m, seed in zip(models, seeds, strict=True):
        torch.manual_seed(seed)
        for key, p in lowdim._adapters(m).items():
            if key.endswith(".lora_a"):
                nn.init.kaiming_uniform_(p, a=math.sqrt(5))
        m.classifier.load_state_dict(heads[seed])
        initial.append(lowdim._snapshot(m))
    common = {
        "revision": stream.REVISION,
        "classes": fit[-1],
        "pair": list(FLASH_PAIR),
        "task": task,
    }
    reference = {}
    additional = ROUTING_CONTROLS if routing_controls else ()
    for arm in ("lora", "joint", *additional):
        control = arm == "lora"
        fixed = arm == "fixed6"
        for m, snapshot in zip(models, initial, strict=True):
            lowdim.restore(m, dict(common, arm="joint_scalar", snapshot=snapshot))
            if fixed:
                (shift,) = extras(m).values()
                shift.requires_grad_(False).fill_(FIXED_SHIFT)
        with ExitStack() as stack:
            # both learned shifts start at zero. a fixed nonzero shift changes the first logits.
            check = reference if control else reference.copy()
            if not fixed:
                _first_batch_hooks(stack, models, check, control)
            _, history = lowdim._fit(
                models,
                seeds,
                fit,
                steps=1 if smoke else None,
                controls=control or fixed,
                rates=FAST_RATES if arm == "joint04" else lowdim.SCALAR_RATES,
            )
        if not (control or fixed) and check:
            raise ValueError("missing first-batch gradient or logits")
        for m, seed, steps in zip(models, seeds, history, strict=True):
            snapshot = lowdim._snapshot(m)
            (shift_key,) = extras(m)
            shift = snapshot[shift_key].item()
            if control:
                del snapshot[shift_key]
            sites = sum(
                bool(p.count_nonzero()) for k, p in snapshot.items() if k.endswith(".lora_b")
            )
            if sites != 3 * len(m.layers) or (shift == 0) != control:
                raise ValueError("incomplete lora updates or unexpected scalar")
            counts = {k: sum(p.numel() for p in v) for k, v in lowdim._groups(m).items()}
            if fixed and (shift != FIXED_SHIFT or "shift" in counts):
                raise ValueError("expected the scalar to remain frozen at +6")
            records[seed][arm] = {
                "steps": steps,
                "shift": shift,
                "updated_sites": sites,
                "trainable": counts,
            }
            saved = dict(
                common,
                arm="lora" if control else "joint_scalar",
                condition=arm,
                seed=seed,
                epoch=steps[-1]["epoch"],
                snapshot=snapshot,
            )
            lowdim._save(output / f"{seed}-{arm}.pt", saved)


@torch.no_grad()
def _evaluate(models, data, test, sources, output, routing_controls=False):
    ids, mask, y = data[:3]
    seeds = list(sources)
    logits = {}
    additional = ROUTING_CONTROLS if routing_controls else ()
    for arm in ("joint", "lora", "transfer", *additional):
        for model, seed in zip(models, seeds, strict=True):
            if arm == "transfer":
                # transplant only the source shift. retain the fitted lora and classifier.
                saved = lowdim._load(output / f"{seed}-lora.pt")
                (key,) = extras(model)
                saved["snapshot"][key] = torch.tensor(sources[seed], dtype=torch.float32)
                saved.update(arm="joint_scalar", condition="transfer")
                lowdim._save(output / f"{seed}-transfer.pt", saved)
            lowdim.restore(model, lowdim._load(output / f"{seed}-{arm}.pt"))
        # identical full-depth inference for each arm avoids suffix replay rounding effects.
        scores, _ = lowdim._score(models, ids[test], mask[test])
        logits[arm] = torch.stack(scores)
    return {"seeds": seeds, "indices": test, "labels": y[test], "logits": logits}


def run_task(
    model, task, data, output, *, smoke=False, resident_layers=None, routing_controls=False
):
    fit, test = _partition(data, smoke)
    seeds = SEEDS[:1] if smoke else SEEDS
    output.mkdir(exist_ok=False, parents=True)
    heads, sources, records, replay = _prepare(model, fit, seeds, output, smoke)
    models = parallel.replicate(model, len(seeds))
    _train(models, fit, heads, output, records, smoke, task, routing_controls)
    scores = _evaluate(models, data, test, sources, output, routing_controls)
    digest = hashlib.sha256()
    for x in data[:3]:
        digest.update(x.numpy().tobytes())
    metadata = {
        "task": task,
        "model": stream.MODEL_ID,
        "revision": stream.REVISION,
        "layers": len(model.layers),
        "resident_layers": resident_layers,
        "streams": model.cfg.hc_mult,
        "sinkhorn_iters": model.cfg.hc_sinkhorn_iters,
        "seeds": list(seeds),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "classes": data[-1],
        "tokens_mask_labels_sha256": digest.hexdigest(),
        "split_sizes": {**{k: len(v) for k, v in fit[3].items()}, "test": len(test)},
        "smoke": smoke,
        "warm_epochs": 2 if smoke else 60,
        "warm_batch": 128,
        "warm_lr": tune.HEAD_LR,
        "source_epochs": 3,
        "warm_and_source_selection": "minimum validation nll",
        "paired_selection": "fixed final epoch",
        "batch_size": 64,
        "epochs": 1 if smoke else 2,
        "rates": lowdim.SCALAR_RATES,
        "pair": list(FLASH_PAIR),
        "rank": 8,
        "alpha": 16,
        "optimizer": "AdamW",
        "weight_decay": 0,
        "group_clip_norm": 1,
        "first_batch_parity": True,
        "evaluation": "native",
        "first_gradient_tolerance": GRAD_TOLERANCE,
        "replay": replay,
        "runs": records,
    }
    if routing_controls:
        metadata["routing_controls"] = {
            "joint04": {"rates": FAST_RATES, "initial_shift": 0.0},
            "fixed6": {"frozen_shift": FIXED_SHIFT},
        }
        metadata["first_batch_parity_arms"] = ["lora", "joint", "joint04"]
    lowdim._json(output / "training.json", metadata)
    lowdim._save(output / "predictions.pt", scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "output", "data"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--resident-layers", type=int, default=34)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--routing-controls",
        action="store_true",
        help="also train matched models with scalar learning rate 0.4 and a shift fixed at +6",
    )
    args = parser.parse_args()
    if len(set(args.tasks)) != len(args.tasks):
        parser.error("expected distinct tasks")
    weights = Path(os.environ.get("DEEPSEEK_WEIGHTS", args.weights))
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    datasets = {k: nanowhale.inputs(k, tokenizer, args.data, args.smoke) for k in args.tasks}
    if any((args.output / k).exists() for k in args.tasks):
        parser.error("output task directory already exists")
    model = AllLayerClassifier(*load_backbone(weights, "cuda", args.resident_layers), classes=2)
    if len(model.layers) != 43 or model.cfg.hc_mult != 4 or model.cfg.hc_sinkhorn_iters != 20:
        raise ValueError("expected native 43-layer four-stream flash base")
    for task, data in datasets.items():
        print(f"starting {task}", flush=True)
        run_task(
            model,
            task,
            data,
            args.output / task,
            smoke=args.smoke,
            resident_layers=args.resident_layers,
            routing_controls=args.routing_controls,
        )
        print(f"{task} peak GPU GiB {torch.cuda.max_memory_allocated() / 2**30:.2f}", flush=True)


if __name__ == "__main__":
    main()
