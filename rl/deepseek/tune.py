"""paired fine-tuning of a native deepseek v4 final ffn suffix."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.parametrize import register_parametrization
from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
    DeepseekV4HyperConnection,
    DeepseekV4HyperHead,
    DeepseekV4RMSNorm,
)

ARMS = ("head", "mix", "adapter", "mix_post", "post")
HEAD_LR = 1e-3
EXTRA_LR = 1e-4


class _TrainRows(nn.Module):
    """keep the pre-gate projection bitwise fixed, even under optimizer weight decay."""

    def __init__(self, weight: Tensor, start: int, stop: int):
        super().__init__()
        self.start = start
        self.stop = stop
        self.rows = nn.Parameter(weight[start:stop].detach().clone())

    def forward(self, original: Tensor) -> Tensor:
        return torch.cat((original[: self.start], self.rows, original[self.stop :]))


class SuffixClassifier(nn.Module):
    def __init__(self, cache: dict, classes: int, arm: str):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}")
        self.arm = arm
        n, d = len(cache["head_base"]), len(cache["norm"])
        config = SimpleNamespace(
            hc_mult=n, hidden_size=d, hc_sinkhorn_iters=20, hc_eps=1e-6, rms_norm_eps=1e-6
        )
        self.hc = DeepseekV4HyperConnection(config)
        self.hc_head = DeepseekV4HyperHead(config)
        self.norm = DeepseekV4RMSNorm(d)
        self.hc.load_state_dict({k: cache[f"hc_{k}"] for k in ("fn", "base", "scale")})
        self.hc_head.load_state_dict(
            {f"hc_{k}": cache[f"head_{k}"] for k in ("fn", "base", "scale")}
        )
        self.norm.load_state_dict({"weight": cache["norm"]})
        self.requires_grad_(False)
        self.classifier = nn.Linear(d, classes)
        if arm in ("mix", "mix_post", "post"):
            start = 2 * n if arm == "mix" else n
            stop = 2 * n if arm == "post" else len(self.hc.fn)
            register_parametrization(self.hc, "fn", _TrainRows(self.hc.fn, start, stop))
        if arm == "adapter":
            # n³d extra parameters, exactly matching the n² mixing rows of width nd.
            rank, bias = divmod(n**3, 2)
            self.adapter = nn.Sequential(
                nn.Linear(d, rank, bias=False), nn.GELU(), nn.Linear(rank, d, bias=bool(bias))
            )
            nn.init.zeros_(self.adapter[-1].weight)
            if bias:
                nn.init.zeros_(self.adapter[-1].bias)

    def replay(self, streams: Tensor, branch: Tensor) -> Tensor:
        # pre is unchanged, so the original expert output is valid for every arm.
        residual = streams.unsqueeze(1)
        post, comb, _ = self.hc(residual)
        mixed = post.to(streams.dtype).unsqueeze(-1) * branch[:, None, None, :]
        mixed = mixed + comb.to(streams.dtype).transpose(-1, -2) @ residual
        return self.norm(self.hc_head(mixed))[:, 0]

    def classify(self, features: Tensor) -> Tensor:
        x = features.float()
        if self.arm == "adapter":
            x = x + self.adapter(x)
        return self.classifier(x)

    def forward(self, streams: Tensor, branch: Tensor) -> Tensor:
        return self.classify(self.replay(streams, branch))

    @torch.no_grad()
    def save(self, checkpoint: Path, weights: dict) -> dict:
        # merge tuned rows into a native projection for direct reuse in the backbone.
        projection = self.hc.fn.cpu()
        n = self.hc.hc_mult
        delta = projection - weights["hc_fn"].cpu()
        if delta[:n].count_nonzero():
            raise RuntimeError("pre-gate changed, invalidating cached expert outputs")
        data = {
            "weights": {**weights, "hc_fn": projection},
            "arm": self.arm,
            "classes": self.classifier.out_features,
            "classifier": self.classifier.state_dict(),
        }
        if self.arm == "adapter":
            data["adapter"] = self.adapter.state_dict()
        torch.save(data, checkpoint)
        return {
            "post_update_l2": delta[n : 2 * n].norm().item(),
            "mix_update_l2": delta[2 * n :].norm().item(),
        }


def load_model(checkpoint: Path, device: str = "cpu") -> SuffixClassifier:
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = SuffixClassifier(data["weights"], data["classes"], data["arm"])
    model.classifier.load_state_dict(data["classifier"])
    if model.arm == "adapter":
        model.adapter.load_state_dict(data["adapter"])
    return model.to(device).eval()


@torch.no_grad()
def predict(
    checkpoint: Path, streams: Tensor, branch: Tensor, device: str = "cpu", *, batch_size: int = 128
) -> Tensor:
    """return cpu class logits for the last token of each new prompt."""
    if streams.ndim != 3 or branch.shape != (len(streams), streams.shape[-1]) or not len(streams):
        raise ValueError("expected streams [batch, n, d] and branch [batch, d]")
    model = load_model(checkpoint, device)
    return torch.cat(
        [
            model(x.to(device), y.to(device)).cpu()
            for x, y in zip(streams.split(batch_size), branch.split(batch_size), strict=True)
        ]
    )


@torch.no_grad()
def _replay(model, streams, branch, reference, batch_size):
    features = torch.cat(
        [
            model.replay(x, y)
            for x, y in zip(streams.split(batch_size), branch.split(batch_size), strict=True)
        ]
    )
    error = (features.float() - reference.float()).norm(dim=1)
    relative = error / reference.float().norm(dim=1).clamp_min(1e-6)
    # different gemm batch shapes may round bf16 outputs differently.
    tolerance = max(1e-4, 2 * torch.finfo(reference.dtype).eps)
    if not (relative <= tolerance).all():
        raise ValueError(f"native suffix replay failed: max relative error {relative.max().item()}")
    return features, {"max_relative_error": relative.max().item(), "tolerance": tolerance}


def _fit(model, logits, labels, train_ids, val_ids, seed, epochs, batch_size):
    head = list(model.classifier.parameters())
    extras = [
        p
        for name, p in model.named_parameters()
        if p.requires_grad and not name.startswith("classifier.")
    ]
    optimizer = torch.optim.AdamW(
        [{"params": head, "lr": HEAD_LR}, {"params": extras, "lr": EXTRA_LR}], weight_decay=0.0
    )
    generator = torch.Generator().manual_seed(seed)
    best_loss, best_state = float("inf"), None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train_ids), generator=generator)
        for ids in train_ids[order].split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(logits(ids), labels[ids])
            loss.backward()
            nn.utils.clip_grad_norm_(head + extras, 1.0, error_if_nonfinite=True)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val = torch.cat([logits(ids) for ids in val_ids.split(batch_size)])
            val_loss = F.cross_entropy(val, labels[val_ids]).item()
        if not np.isfinite(val_loss):
            raise ValueError("nonfinite validation loss")
        history.append(val_loss)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return {"epoch": best_epoch, "val_nll": best_loss, "val_curve": history}


def _metrics(scores, targets):
    k = scores.shape[1]
    pred = scores.argmax(dim=1)
    matrix = torch.bincount(targets * k + pred, minlength=k**2).view(k, k)
    f1 = 2 * matrix.diag() / (matrix.sum(0) + matrix.sum(1)).clamp_min(1)
    return {
        "accuracy": (pred == targets).float().mean().item(),
        "macro_f1": f1.mean().item(),
        "nll": F.cross_entropy(scores, targets).item(),
    }


def _compare(scores, targets):
    # paired item bootstrap. seeds share each resample and do not inflate test n.
    correct = {arm: (x.argmax(-1) == targets).double().numpy() for arm, x in scores.items()}
    pairs = [
        ("mix", "head"),
        ("mix", "adapter"),
        ("mix_post", "mix"),
        ("mix_post", "head"),
        ("mix_post", "post"),
    ]
    differences = np.stack([correct[a] - correct[b] for a, b in pairs])
    delta = differences.mean(axis=1)
    rng = np.random.default_rng(1234)
    samples = np.concatenate(
        [
            delta[:, rng.integers(len(targets), size=(100, len(targets)))].mean(axis=-1)
            for _ in range(20)
        ],
        axis=1,
    )
    return {
        f"{a}_vs_{b}": {
            "accuracy_delta": float(delta[i].mean()),
            "paired_item_ci95": np.quantile(samples[i], [0.025, 0.975]).tolist(),
            "per_seed_delta": differences[i].mean(axis=1).tolist(),
        }
        for i, (a, b) in enumerate(pairs)
    }


def train(
    cache: dict,
    labels: Tensor,
    splits: dict[str, Tensor],
    output: Path,
    device: str,
    *,
    seeds: tuple[int, ...] = (41, 42, 43),
    epochs: int = 15,
    batch_size: int = 128,
) -> dict:
    if not seeds or len(set(seeds)) != len(seeds) or epochs < 1 or batch_size < 1:
        raise ValueError("need distinct seeds, positive epochs and positive batch size")
    ids = [splits[key].cpu() for key in ("train", "val", "test")]
    if any(not len(x) for x in ids) or not torch.equal(
        torch.cat(ids).sort().values, torch.arange(len(labels))
    ):
        raise ValueError("splits must form a disjoint nonempty partition")
    classes = len(labels[ids[0]].unique())
    if not torch.equal(labels.unique().cpu(), torch.arange(classes)) or classes < 2:
        raise ValueError("training must cover all contiguous zero-based class ids")
    streams, branch, reference = (
        cache[k].detach().to(device) for k in ("streams", "branch", "features")
    )
    if (
        streams.ndim != 3
        or branch.shape != reference.shape
        or branch.shape != (len(labels), streams.size(-1))
        or len(streams) != len(labels)
    ):
        raise ValueError("inconsistent streams, branch, features or label shape")
    weights = {
        k: cache[k]
        for k in ("hc_fn", "hc_base", "hc_scale", "head_fn", "head_base", "head_scale", "norm")
    }
    frozen, replay = _replay(
        SuffixClassifier(weights, classes, "head").to(device),
        streams,
        branch,
        reference,
        batch_size,
    )
    output.mkdir(parents=True, exist_ok=True)
    labels = labels.to(device)
    train_ids, val_ids, test_ids = (x.to(device) for x in ids)
    targets = labels[test_ids].cpu()
    arms, scores = {}, {}
    for arm in ARMS:
        runs, predictions = [], []
        for seed in seeds:
            torch.manual_seed(seed)
            model = SuffixClassifier(weights, classes, arm).to(device)

            def logits(idx, model=model):
                if model.arm in ("head", "adapter"):
                    return model.classify(frozen[idx])
                return model(streams[idx], branch[idx])

            run = _fit(model, logits, labels, train_ids, val_ids, seed, epochs, batch_size)
            name = f"{arm}-{seed}.pt"
            run.update(model.save(output / name, weights))
            with torch.no_grad():
                test = torch.cat([logits(idx) for idx in test_ids.split(batch_size)]).cpu()
            if not torch.isfinite(test).all():
                raise ValueError("nonfinite test scores")
            runs.append({"seed": seed, "checkpoint": name, **run, **_metrics(test, targets)})
            predictions.append(test)
        scores[arm] = torch.stack(predictions)
        arms[arm] = {
            "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "runs": runs,
            **{k: float(np.mean([r[k] for r in runs])) for k in ("accuracy", "macro_f1", "nll")},
        }
    torch.save(
        {"indices": ids[2], "labels": targets, "seeds": seeds, "logits": scores},
        output / "predictions.pt",
    )
    return {
        "replay": replay,
        "arms": arms,
        "primary": "mix_vs_head",
        "comparisons": _compare(scores, targets),
        "recipe": {
            "seeds": list(seeds),
            "batch_size": batch_size,
            "epochs": epochs,
            "head_lr": HEAD_LR,
            "extra_lr": EXTRA_LR,
            "optimizer": "AdamW",
            "weight_decay": 0,
            "clip_norm": 1.0,
            "selection": "minimum validation NLL",
        },
    }
