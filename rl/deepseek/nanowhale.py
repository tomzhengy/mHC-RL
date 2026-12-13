"""paired end-to-end and transferred final mixer changes on four-stream nanowhale."""

import argparse
import hashlib
import json
import math
import time
from copy import deepcopy
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from . import banking, tune
from .all_layers import _LoRA
from .suffix_bias import PairShift

START = time.monotonic()
MODEL = "HuggingFaceTB/nanowhale-100m-base"
REV = "8ea74cc04bebfe7feeec74b29018884eec0265d3"
FILES = {
    "config.json": "db983080add70846ba3818786d391fa27b25b1bb20fb94e1550807e1102790d8",
    "tokenizer.json": "8421075aceec0741baf15179b6c337f443f9029e53ea88d8c1e909dd0d69b70b",
    "tokenizer_config.json": "f829b42325608e714d58da87aa1f5ebf9cc82e3dd6a93eb8811a13d9d03e5a12",
    "modeling_deepseek_v4.py": "ffad5944f427d6241b619a14f49cdde5a7c081f00ab08bb05fbdffe6646c1d1a",
    "configuration_deepseek_v4.py": "f9565745ab619710776b258e26b831adf826ada56d2d4d7796f25e4ec31c2e99",
    "model.safetensors": "50b1afd7059d1f1e0be6513ebbb88030deb1de10d200f392c7b736d37f2fb532",
}
SEEDS = [41, 42, 43]
RATES = {"lora": 5e-5, "classifier": 1e-4, "shift": 0.1}


def log(*x):
    print(round(time.monotonic() - START, 1), *x, flush=True)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(p, obj):
    p.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def load(p):
    return torch.load(p, weights_only=True, map_location="cpu")


def get_model(path):
    # this checkpoint uses its own attention, routing convention and two sinkhorn passes.
    # verify both python files and the weights before loading the pinned implementation.
    if path is None:
        path = Path(snapshot_download(MODEL, revision=REV, allow_patterns=list(FILES)))
    for name, sha in FILES.items():
        if digest(path / name) != sha:
            raise ValueError(f"unexpected nanowhale file: {name}")
    model_cls = get_class_from_dynamic_module(
        "modeling_deepseek_v4.DeepseekV4Model", str(path), local_files_only=True
    )
    cfg = model_cls.config_class.from_pretrained(path, local_files_only=True)
    assert cfg.hc_mult == 4 and cfg.num_hidden_layers == 8
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    raw = model_cls(cfg)
    weights = load_file(path / "model.safetensors")
    raw.load_state_dict(
        {k[6:]: v for k, v in weights.items() if k.startswith("model.")}, strict=True
    )
    raw.eval().requires_grad_(False)
    return raw, tok


def inputs(task, tok, root, smoke):
    if task == "banking77":
        ids, mask, y, splits, names = banking.prepare(root / "banking77", tok, False)
    else:
        f = json.loads((root / (task + ".json")).read_text())
        names = f["classes"]
        req = []
        splits = {}
        for key in ["train", "val", "test"]:
            splits[key] = torch.arange(len(req), len(req) + len(f[key]))
            req.extend(f[key])
        suffix = tok.encode("\nLabel:", add_special_tokens=False)
        seqs = [
            [tok.bos_token_id] + s + suffix
            for s in tok([x[0] for x in req], add_special_tokens=False)["input_ids"]
        ]
        if max(map(len, seqs)) > banking.MAX_LENGTH:
            raise ValueError("prompt too long")
        ids, mask = banking.pad(tok, seqs)
        y = torch.tensor([x[1] for x in req])
    groups = [{ids[i].numpy().tobytes() for i in rows} for rows in splits.values()]
    if len(set.union(*groups)) != sum(map(len, groups)):
        raise ValueError("overlapping tokenized prompts across splits")
    if set(y.tolist()) != set(range(len(names))):
        raise ValueError("unexpected class mapping")
    if smoke:
        rows = splits["train"]
        splits = {"train": rows[:64], "val": rows[64:80], "test": rows[80:96]}
    return ids, mask, y, splits, names


def batch(model, data, rows, cache=False):
    ids, mask = data[:2]
    pos = mask[rows].sum(1) - 1
    sample = torch.arange(len(pos))
    last = model.layers[-1]
    old = last.hc_post
    saved = []
    if cache:
        # the last token of the second residual merge is sufficient to rescore a transfer.
        def record(branch, streams, post, comb):
            saved.append((streams[sample, pos].clone(), branch[sample, pos].clone()))
            return old(branch, streams, post, comb)

        last.hc_post = record
    try:
        feats = model(ids[rows, : pos.max().item() + 1], return_dict=True).last_hidden_state[
            sample, pos
        ]
    finally:
        if cache:
            del last.hc_post
    if cache:
        assert len(saved) == 2
        return feats, *saved[-1]
    return feats


def suffix(model, streams, branch):
    block = model.layers[-1]
    x = streams[:, None]
    _, post, mix = block.hc_pre(x, block.hc_ffn_fn, block.hc_ffn_scale, block.hc_ffn_base)
    y = block.hc_post(branch[:, None], x, post, mix)
    return model.norm(model.hc_head(y))[:, 0]


@torch.no_grad()
def capture(model, data, rows):
    chunks = []
    for idx in rows.split(64):
        v = batch(model, data, idx, True)
        torch.testing.assert_close(suffix(model, *v[1:]), v[0], rtol=3e-5, atol=1e-5)
        chunks.append(v)
    return tuple(torch.cat(x) for x in zip(*chunks, strict=True))


def warmup(model, cache, data, seed, smoke):
    y, splits, names = data[2:]
    torch.manual_seed(seed)
    shell = nn.Module()
    shell.classifier = nn.Linear(320, len(names))
    val = tune._fit(
        shell,
        lambda i: shell.classifier(cache[0][i]),
        y,
        splits["train"],
        splits["val"],
        seed,
        2 if smoke else 60,
        128,
    )
    return deepcopy(shell.classifier), val["epoch"]


def setup(model, head, seed, arm):
    torch.manual_seed(seed)
    shift = model.layers[-1].parametrizations.hc_ffn_base[0].shift
    # reset every adapter, including frozen ones, before preparing a matched arm.
    groups = {"classifier": list(head.parameters())}
    lora = []
    with torch.no_grad():
        shift.zero_()
        shift.requires_grad_(arm != "lora")
        for name, p in model.named_parameters():
            if name.endswith(".lora_a"):
                nn.init.kaiming_uniform_(p, a=math.sqrt(5))
            elif name.endswith(".lora_b"):
                p.zero_()
            else:
                continue
            p.requires_grad_(arm != "source")
            if p.requires_grad:
                lora.append(p)
    if arm != "source":
        groups["lora"] = lora
    if arm != "lora":
        groups["shift"] = [shift]
    for p in model.parameters():
        p.grad = None
    assert {p for p in [*head.parameters(), *model.parameters()] if p.requires_grad} == {
        p for g in groups.values() for p in g
    }
    return groups, shift


def snap(model, head):
    return {
        "classifier": deepcopy(head.state_dict()),
        "model": {
            k: v.detach().clone()
            for k, v in model.named_parameters()
            if k.endswith((".lora_a", ".lora_b", ".shift"))
        },
    }


@torch.no_grad()
def restore(model, head, state):
    head.load_state_dict(state["classifier"])
    keys = {k for k, _ in model.named_parameters() if k.endswith((".lora_a", ".lora_b", ".shift"))}
    if state["model"].keys() != keys:
        raise ValueError("mismatched adapter keys")
    for name, p in model.named_parameters():
        if name in state["model"]:
            p.copy_(state["model"][name])


def train(model, head, cache, data, seed, arm, out, first):
    y, splits, names = data[2:]
    groups, shift = setup(model, head, seed, arm)
    # the source model fits the scalar with a classifier on frozen features.
    source = arm == "source"
    opt = torch.optim.AdamW(
        [{"params": ps, "lr": RATES[k]} for k, ps in groups.items()], weight_decay=0.0
    )

    def run(idx):
        return head(
            suffix(model, cache[1][idx], cache[2][idx]) if source else batch(model, data, idx)
        )

    rng = torch.Generator().manual_seed(seed)
    tr = splits["train"]
    val = splits["val"]
    hist = []
    best = None
    for epoch in range(1, (3 if source else 2) + 1):
        losses = []
        for idx in tr[torch.randperm(len(tr), generator=rng)].split(64):
            opt.zero_grad(set_to_none=True)
            z = run(idx)
            loss = F.cross_entropy(z, y[idx])
            loss.backward()
            # extra trainable parameters must not affect the initial logits or shared gradients.
            if not hist and not losses and not source:
                check = [z.detach().clone()] + [
                    p.grad.clone() for k in ["classifier", "lora"] for p in groups[k]
                ]
                if arm == "lora":
                    first.extend(check)
                else:
                    torch.testing.assert_close(first, check, rtol=0, atol=0)
            norms = {
                k: nn.utils.clip_grad_norm_(ps, 1.0, error_if_nonfinite=True).item()
                for k, ps in groups.items()
            }
            assert all(p.grad is not None for group in groups.values() for p in group)
            opt.step()
            losses.append((loss.item(), norms, float(shift.detach())))
        with torch.no_grad():
            v = torch.cat([run(i) for i in val.split(64)])
            score = F.cross_entropy(v, y[val]).item()
        if not math.isfinite(score):
            raise ValueError("nonfinite validation score")
        hist.append({"epoch": epoch, "log": losses, "val_nll": score})
        if not source or best is None or score < best["val_nll"]:
            best = {
                "epoch": epoch,
                "val_nll": score,
                "shift": shift.item(),
                "state": snap(model, head),
            }
    if (best["shift"] == 0) != (arm == "lora"):
        raise ValueError("unexpected shift update")
    if not source:
        assert (
            sum(
                k.endswith("lora_b") and bool(v.count_nonzero())
                for k, v in best["state"]["model"].items()
            )
            == 24
        )
    path = out / f"{seed}-{arm}.pt"
    torch.save(dict(**best, seed=seed, arm=arm, classes=names, revision=REV), path)
    restore(model, head, load(path)["state"])
    with torch.no_grad():
        scores = torch.cat([run(i) for i in val.split(64)])
        assert F.cross_entropy(scores, y[val]).item() == best["val_nll"]
    best.pop("state")
    log(out.name, seed, arm, "shift", round(best["shift"], 4), "val", round(best["val_nll"], 4))
    return dict(
        **best,
        history=hist,
        trainable={k: sum(p.numel() for p in ps) for k, ps in groups.items()},
        sha256=digest(path),
    )


@torch.no_grad()
def evaluate(model, data, out, records):
    y, splits, names = data[2:]
    head = nn.Linear(320, len(names))
    logits = {k: [] for k in ("lora", "joint", "transfer")}
    shift = model.layers[-1].parametrizations.hc_ffn_base[0].shift
    test = splits["test"]
    for s, entry in records.items():
        for arm in ("lora", "joint"):
            path = out / f"{s}-{arm}.pt"
            if digest(path) != entry[arm]["sha256"]:
                raise ValueError("adapter digest mismatch")
            restore(model, head, load(path)["state"])
            feats, x, b = capture(model, data, test)
            logits[arm].append(head(feats))
            if arm == "lora":
                shift.fill_(entry["source"]["shift"])
                logits["transfer"].append(head(suffix(model, x, b)))
                torch.testing.assert_close(
                    logits["transfer"][-1][: min(len(test), 64)],
                    head(batch(model, data, test[:64])),
                    rtol=1e-4,
                    atol=3e-5,
                )
    scores = {k: torch.stack(v) for k, v in logits.items()}
    if not all(torch.isfinite(v).all() for v in scores.values()):
        raise ValueError("nonfinite holdout logits")
    torch.save(
        {"logits": scores, "labels": y[test], "seeds": list(records), "indices": test},
        out / "predictions.tmp",
    )
    (out / "predictions.tmp").replace(out / "predictions.pt")
    log(out.name, "complete")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--weights", type=Path, help="optional pinned local nanowhale model directory"
    )
    for name in ["data", "out"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["sst2", "trec", "agnews", "emotion", "snli"],
        choices=["sst2", "trec", "agnews", "emotion", "snli", "banking77"],
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    if args.threads < 1 or len(set(args.tasks)) != len(args.tasks):
        parser.error("expected positive thread count and distinct tasks")
    torch.set_num_threads(args.threads)
    model, tok = get_model(args.weights)
    for i, task in enumerate(args.tasks):
        out = args.out / task
        out.mkdir(exist_ok=False, parents=True)
        data = inputs(task, tok, args.data, args.smoke)
        ids, mask, _, splits, names = data
        rows = torch.cat((splits["train"], splits["val"]))
        assert torch.equal(rows, torch.arange(len(rows)))
        log(task, "start", list(map(len, splits.values())))
        if i:
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name.endswith((".lora_b", ".shift")):
                        p.zero_()
        cache = capture(model, data, rows)
        if not i:
            for layer in model.layers:
                for key in ("wq_a", "wkv", "wo_b"):
                    setattr(layer.attn, key, _LoRA(getattr(layer.attn, key), 8))
            nn.utils.parametrize.register_parametrization(
                model.layers[-1], "hc_ffn_base", PairShift(4, (1, 4))
            )
            with torch.no_grad():
                torch.testing.assert_close(
                    batch(model, data, rows[:64]), cache[0][:64], rtol=0, atol=0
                )
        records = {}
        for s in SEEDS[:1] if args.smoke else SEEDS:
            head, ep = warmup(model, cache, data, s, args.smoke)
            entry = {"warm_epoch": ep}
            first = []
            for arm in ("source", "lora", "joint"):
                entry[arm] = train(model, deepcopy(head), cache, data, s, arm, out, first)
            records[s] = entry
        dump(
            out / "training.json",
            {
                "records": records,
                "task": task,
                "classes": names,
                "model": MODEL,
                "revision": REV,
                "learning_rates": RATES,
                "smoke": args.smoke,
                "sha256": digest(Path(__file__)),
                "prompt_sha256": hashlib.sha256(
                    ids.numpy().tobytes() + mask.numpy().tobytes()
                ).hexdigest(),
                "splits": {k: len(v) for k, v in splits.items()},
            },
        )
        evaluate(model, data, out, records)


if __name__ == "__main__":
    main()
