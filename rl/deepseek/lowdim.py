"""paired low-dimensional mhc updates against validated, fixed-epoch lora controls."""

import argparse
import hashlib
import json
import math
import os
import time
from contextlib import ExitStack
from pathlib import Path

import torch
import transformers
from torch.nn import functional as F
from transformers import AutoTokenizer

from . import banking, paired, parallel, stream
from .all_layers import AllLayerClassifier
from .constrained import FLASH_PAIR, configure, extras
from .offload import load_backbone
from .suffix_bias import PairShift
from .tune import _metrics

_SHARED_RATES = {"lora": 5e-5, "classifier": 1e-4}
RATES = {**_SHARED_RATES, "mix_bias": 1e-3, "post_scale": 1e-4}
LAST_RATES = {**_SHARED_RATES, "mix_bias": 0.1}
SCALAR_RATES = {**_SHARED_RATES, "shift": 0.1}


def _save(path, data):
    temp = path.with_suffix(".tmp")
    torch.save(data, temp)
    temp.replace(path)


def _json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def _adapters(model):
    return {k: p for k, p, g in model._adapters() if g != "mhc"}


def _snapshot(model):
    return {
        name: p.detach().to("cpu", copy=True)
        for name, p in (_adapters(model) | extras(model)).items()
    }


@torch.no_grad()
def restore(model, checkpoint):
    """load a compact constrained checkpoint or the lora subset of a prior control."""
    if checkpoint["revision"] != stream.REVISION or checkpoint["arm"] not in (
        "lora",
        "both",
        "last_bias",
        "joint_scalar",
    ):
        raise ValueError("expected a matched lora or constrained checkpoint")
    if checkpoint["arm"] == "joint_scalar":
        last = model.layers[-1].ffn_hc
        update = getattr(last.parametrizations, "base", (None,))[0]
        if (
            checkpoint.get("pair") != list(FLASH_PAIR)
            or not isinstance(update, PairShift)
            or not torch.equal(
                update.direction.cpu(), PairShift(last.hc_mult, FLASH_PAIR).direction
            )
        ):
            raise ValueError("mismatched joint scalar stream pair")
    params = _adapters(model)
    delta = extras(model)
    if checkpoint["arm"] != "lora":
        params.update(delta)
    else:
        for p in delta.values():
            p.zero_()
    state = checkpoint["snapshot"]
    # original full snapshots can include unchanged frozen rows.
    frozen = {k: p for k, p, g in model._adapters() if g == "mhc"}
    if (state.keys() - params.keys()) and checkpoint["arm"] == "lora":
        for key in state.keys() - params.keys():
            if key not in frozen or not torch.equal(frozen[key].detach().cpu(), state[key]):
                raise ValueError("unexpected change to frozen parameters")
        state = {k: v for k, v in state.items() if k not in frozen}
    if params.keys() != state.keys():
        raise ValueError("checkpoint keys do not match configured adapters")
    for name, p in params.items():
        value = state[name]
        if value.shape != p.shape or value.dtype != p.dtype or not torch.isfinite(value).all():
            raise ValueError(f"invalid adapter tensor {name}")
        p.copy_(value)
        p.grad = None


def _groups(model):
    groups = {k: v for k, v in model.param_groups().items() if k != "mhc"}
    for name, p in extras(model).items():
        if p.requires_grad:
            groups.setdefault(name.split(".")[-1], []).append(p)
    flat = {p for params in groups.values() for p in params}
    if flat != {p for p in model.parameters() if p.requires_grad}:
        raise ValueError("unexpected trainable parameters")
    return groups


def _fit(models, seeds, data, *, steps=None, controls=False, rates=RATES):
    ids, mask, y, splits, _ = data
    train = splits["train"]
    streams = [torch.Generator().manual_seed(s) for s in seeds]
    for m in models:
        m.train()
        for p in extras(m).values():
            p.requires_grad_(not controls)
    groups = [_groups(m) for m in models]
    optimizers = [
        torch.optim.AdamW([{"params": ps, "lr": rates[k]} for k, ps in g.items()], weight_decay=0)
        for g in groups
    ]
    history = [[] for m in models]
    first = None
    for epoch in (1, 2):
        orders = [train[torch.randperm(len(train), generator=g)].split(64) for g in streams]
        for step, rows in enumerate(zip(*orders, strict=True), 1):
            start = time.monotonic()
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
            scores = parallel.forward(models, [(ids[idx], mask[idx]) for idx in rows])
            if first is None:
                first = torch.stack([x.detach().cpu() for x in scores])
            losses = torch.stack(
                [F.cross_entropy(x, y[i].to(x.device)) for x, i in zip(scores, rows, strict=True)]
            )
            if not torch.isfinite(losses).all():
                raise FloatingPointError("nonfinite loss")
            # each replica receives its own unscaled gradient, with separate norm clipping.
            losses.sum().backward()
            for opt, g, h, loss in zip(optimizers, groups, history, losses.tolist(), strict=True):
                norms = {}
                for name, params in g.items():
                    if any(p.grad is None for p in params):
                        raise ValueError(f"disconnected {name} parameter")
                    norms[name] = torch.nn.utils.clip_grad_norm_(
                        params, 1.0, error_if_nonfinite=True
                    ).item()
                opt.step()
                h.append({"epoch": epoch, "step": step, "loss": loss, "grad_norms": norms})
                if "shift" in g:
                    h[-1]["shift"] = g["shift"][0].item()
            print(
                f"{'probe' if controls else 'fit'} epoch {epoch} batch {step} {losses.tolist()} {time.monotonic() - start:.2f}s",
                flush=True,
            )
            if steps and len(history[0]) >= steps:
                return first, history
    return first, history


@torch.no_grad()
def _score(models, ids, mask, *, capture=False):
    """optionally record final ffn inputs for post-hoc bias-only experiments."""
    buffers = [{k: [] for k in ("streams", "branch", "features")} for m in models]
    scores = [[] for m in models]
    for m in models:
        m.eval()

    def install(m, buf, stack):
        def collect(_, args, out):
            buf["streams"].append(args[0][rows, last].cpu())

        def branch(_, args, out):
            buf["branch"].append(out[rows, last].cpu())

        def features(_, args, out):
            buf["features"].append(out[:, 0].cpu())

        stack.enter_context(m.layers[-1].ffn_hc.register_forward_hook(collect))
        stack.enter_context(m.layers[-1].mlp.register_forward_hook(branch))
        stack.enter_context(m.norm.register_forward_hook(features))

    with ExitStack() as stack:
        if capture:
            for m, buf in zip(models, buffers, strict=True):
                install(m, buf, stack)
        for i in range(0, len(ids), 128):
            start = time.monotonic()
            x, w = ids[i : i + 128], mask[i : i + 128]
            rows = torch.arange(len(x), device=models[0].embedding_weight.device)
            last = w.sum(1).to(rows.device) - 1
            batch = parallel.forward(models, [(x, w)] * len(models))
            for pieces, logits in zip(scores, batch, strict=True):
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("nonfinite logits")
                pieces.append(logits.cpu())
            if i % 512 == 0:
                print(f"eval {i + len(x)}/{len(ids)} {time.monotonic() - start:.2f}s", flush=True)
    return [torch.cat(x) for x in scores], [
        {k: torch.cat(v) for k, v in buf.items() if v} for buf in buffers
    ]


def _check_reference(path, data, digest, seeds):
    old = json.loads((path / "recipe.json").read_text())
    expected = {
        "model": stream.MODEL_ID,
        "revision": stream.REVISION,
        "dataset_revision": banking.DATA_REVISION,
        "prompt_sha256": digest,
        "classes": data[-1],
        "smoke": False,
        "rank": 8,
        "alpha": 16,
        "batch_size": 64,
        "eval_batch_size": 128,
        "warm_start": "head-only",
        "optimizer": "AdamW",
        "weight_decay": 0,
        "group_clip_norm": 1.0,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
    }
    for name, value in expected.items():
        if old[name] != value:
            raise ValueError(f"mismatched control recipe: {name}")
    for k in ("lora", "classifier"):
        if old["lr"][k] != RATES[k]:
            raise ValueError(f"mismatched learning rate: {k}")
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds).issubset(old["seeds"]):
        raise ValueError("expected distinct seeds from the control")
    controls = []
    for seed in seeds:
        folder = path / str(seed)
        saved = _load(folder / "lora.pt")
        for k, v in {
            "epoch": 2,
            "seed": seed,
            "arm": "lora",
            "revision": stream.REVISION,
            "classes": data[-1],
        }.items():
            if saved[k] != v:
                raise ValueError(f"mismatched control checkpoint: {k}")
        metrics = json.loads((folder / "metrics.json").read_text())["lora"]
        if metrics["epoch"] != 2 or any(metrics["updated_sites"][k] for k in ("mix", "post")):
            raise ValueError("expected epoch two with frozen mhc")
        controls.append((saved, metrics["history"][0]["steps"][:2]))
    expected.update(
        seeds=seeds,
        split_sizes={k: len(v) for k, v in data[3].items()},
        lr=RATES,
        selection="fixed epoch matching prior controls",
        epochs=2,
    )
    return controls, expected


def run(
    model, data, fresh, heads, controls, output, *, smoke=False, last_bias=False, joint_scalar=False
):
    names = data[-1]
    seeds = list(heads)
    if last_bias and joint_scalar:
        raise ValueError("choose one final ffn intervention")
    arm, rates = "both", RATES
    if last_bias:
        arm, rates = "last_bias", LAST_RATES
    if joint_scalar:
        arm, rates = "joint_scalar", SCALAR_RATES
    metadata = {"arm": arm, "revision": stream.REVISION}
    if joint_scalar:
        metadata["pair"] = list(FLASH_PAIR)
    configure(model, arm)
    models = parallel.replicate(model, len(seeds))
    for m, seed in zip(models, seeds, strict=True):
        torch.manual_seed(seed)
        for k, p in m.named_parameters():
            if k.endswith(".lora_a"):
                torch.nn.init.kaiming_uniform_(p, a=math.sqrt(5))
        m.classifier.load_state_dict(heads[seed])
    initial = [_snapshot(m) for m in models]
    baseline, probes = _fit(models, seeds, data, controls=True, steps=2)
    for m, snap, (_, ref), probe in zip(models, initial, controls, probes, strict=True):
        if ref is not None:
            for measured, target in zip(probe, ref, strict=True):
                for key in ("loss", "grad_norms"):
                    torch.testing.assert_close(measured[key], target[key], rtol=1e-5, atol=1e-7)
        restore(m, {"snapshot": snap, **metadata})
    print("matched control probe, starting fresh optimizers", flush=True)
    first, history = _fit(models, seeds, data, steps=2 if smoke else None, rates=rates)
    torch.testing.assert_close(first, baseline, atol=0, rtol=0)
    for seed, m, steps, probe in zip(seeds, models, history, probes, strict=True):
        folder = output / str(seed)
        folder.mkdir()
        snapshot = _snapshot(m)
        counts = {group: sum(x.numel() for x in params) for group, params in _groups(m).items()}
        keys = ("lora_b", "shift") if joint_scalar else ("lora_b", "mix_bias", "post_scale")
        updates = {
            key: sum(bool(x.count_nonzero()) for k, x in snapshot.items() if k.endswith("." + key))
            for key in keys
        }
        n = len(m.layers)
        if joint_scalar:
            valid = counts["shift"] == updates["shift"] == 1
        elif last_bias:
            valid = updates["mix_bias"] == 1 and updates["post_scale"] == 0
        else:
            valid = updates["post_scale"] == 2 * n and updates["mix_bias"] >= 2 * n - 1
        if updates["lora_b"] != 3 * n or not valid:
            raise ValueError(f"incomplete parameter updates: {updates}")
        print(f"{seed} trainable {counts}, changed sites {updates}", flush=True)
        _save(
            folder / f"{arm}.pt",
            {
                **metadata,
                "classes": names,
                "seed": seed,
                "epoch": steps[-1]["epoch"],
                "snapshot": snapshot,
            },
        )
        _json(
            folder / "training.json",
            {"trainable": counts, "updated_sites": updates, "probe": probe, "steps": steps},
        )
    # never score test or fresh inputs in the reduced pipeline.
    ids, mask, y, splits, _ = data
    if smoke:
        rows = splits["val"][:128]
        fresh = (ids[rows], mask[rows], y[rows], rows)
    x, w, labels, indices = fresh
    if last_bias or joint_scalar:
        # reuse the prespecified lora control scores from the main paired experiment.
        for m, seed in zip(models, seeds, strict=True):
            restore(m, _load(output / str(seed) / f"{arm}.pt"))
        joint, _ = _score(models, x, w)
        for seed, b in zip(seeds, joint, strict=True):
            _save(
                output / str(seed) / "fresh.pt",
                {"labels": labels, "indices": indices, "logits": {arm: b}},
            )
        print("last block holdout complete", flush=True)
        return
    for m, (saved, _) in zip(models, controls, strict=True):
        restore(m, saved)
    native = parallel.replicate(models[0], 2)[1]
    with torch.no_grad():
        for k, p in native.named_parameters():
            if k.endswith(".lora_b"):
                p.zero_()
    print("scoring controls and caching final block", flush=True)
    scores, cache = _score([*models, native], x, w, capture=True)
    suffix = output / "suffix"
    suffix.mkdir()
    for seed, tensors in zip([*seeds, "frozen"], cache, strict=True):
        _save(suffix / f"{seed}.pt", tensors)
    del native, cache
    for seed, m in zip(seeds, models, strict=True):
        restore(m, _load(output / str(seed) / "both.pt"))
    print("scoring constrained adapters on new requests", flush=True)
    joint, _ = _score(models, x, w)
    for seed, a, b in zip(seeds, scores[:-1], joint, strict=True):
        _save(
            output / str(seed) / "fresh.pt",
            {"labels": labels, "indices": indices, "logits": {"lora": a, "both": b}},
        )
    print("paired holdout complete", flush=True)
    rows = splits["val"][:128] if smoke else splits["test"]
    test, _ = _score(models, ids[rows], mask[rows])
    for seed, s in zip(seeds, test, strict=True):
        folder = output / str(seed)
        _save(
            folder / "predictions.pt", {"labels": y[rows], "indices": rows, "logits": {"both": s}}
        )
        _json(
            folder / "metrics.json",
            {"both": {"test": _metrics(s, y[rows]), "epoch": history[0][-1]["epoch"]}},
        )
    print("secondary evaluation complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "heads", "reference", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[41, 42, 43])
    parser.add_argument("--resident-layers", type=int, default=34)
    parser.add_argument("--smoke", action="store_true")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument(
        "--last-bias",
        action="store_true",
        help="only add final ffn mixing biases to lora for a fresh holdout ablation",
    )
    choice.add_argument(
        "--joint-scalar",
        action="store_true",
        help="jointly train lora and one zero-initialized final ffn shift on streams 1 and 4",
    )
    args = parser.parse_args()
    weights = Path(os.environ.get("DEEPSEEK_WEIGHTS", args.weights))
    tok = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    data = banking.prepare(args.data, tok, False)
    ids, mask = data[:2]
    digest = hashlib.sha256(ids.numpy().tobytes() + mask.numpy().tobytes()).hexdigest()
    heads = {s: paired._warm_start(args.heads, s, data[-1], digest) for s in args.seeds}
    controls, recipe = _check_reference(args.reference, data, digest, args.seeds)
    fresh = None if args.smoke else banking.fresh(args.data, tok)
    if fresh is not None:
        recipe.update(
            fresh_rows_hash=hashlib.sha256(fresh[3].numpy().tobytes()).hexdigest(),
            fresh_size=len(fresh[3]),
            fresh_sampling_seed=20261212,
        )
    if args.smoke:
        recipe.update(smoke=True, epochs=1, max_steps=2)
    if args.last_bias:
        recipe.update(arm="last_bias", lr=LAST_RATES)
    if args.joint_scalar:
        recipe.update(arm="joint_scalar", pair=list(FLASH_PAIR), lr=SCALAR_RATES)
    recipe.update(resident_layers=args.resident_layers)
    args.output.mkdir(parents=True, exist_ok=False)
    _json(args.output / "recipe.json", recipe)
    model = AllLayerClassifier(
        *load_backbone(weights, "cuda", args.resident_layers), classes=len(data[-1])
    )
    run(
        model,
        data,
        fresh,
        heads,
        controls,
        args.output,
        smoke=args.smoke,
        last_bias=args.last_bias,
        joint_scalar=args.joint_scalar,
    )
    print(f"peak GPU GiB {torch.cuda.max_memory_allocated() / 2**30:.2f}", flush=True)


if __name__ == "__main__":
    main()
