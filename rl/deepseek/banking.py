"""banking77, casanueva et al. (2020), cc by 4.0. use a fixed stratified training subset."""

import csv
import hashlib
import random
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen

import torch

DATA_REVISION = "57ec275d8078af65b7731c2a98be812d844a6d6b"
SOURCE = f"https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/{DATA_REVISION}/banking_data"
DIGESTS = {
    "train": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
}
MAX_LENGTH = 48


def _read(root: Path, split: str):
    path = root / f"{split}.csv"
    if not path.exists():
        with urlopen(f"{SOURCE}/{split}.csv", timeout=45) as src:
            content = src.read()
        if hashlib.sha256(content).hexdigest() != DIGESTS[split]:
            raise ValueError(f"unexpected download for {split}")
        root.mkdir(exist_ok=True, parents=True)
        path.write_bytes(content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[split]:
        raise ValueError(f"checksum failed for {path}")
    with path.open(encoding="utf-8", newline="") as src:
        return [(row["text"], row["category"]) for row in csv.DictReader(src)]


def encode(tokenizer, texts, *, suffix_text="\nIntent:"):
    # clip the request before appending the common readout tokens.
    suffix = tokenizer.encode(suffix_text, add_special_tokens=False)
    prefix = [tokenizer.bos_token_id]
    budget = MAX_LENGTH - len(suffix) - len(prefix)
    requests = tokenizer(texts, add_special_tokens=False, truncation=True, max_length=budget)
    return [prefix + ids + suffix for ids in requests["input_ids"]]


def pad(tokenizer, sequences):
    ids = torch.full((len(sequences), MAX_LENGTH), tokenizer.pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, seq in enumerate(sequences):
        ids[i, : len(seq)] = torch.tensor(seq)
        mask[i, : len(seq)] = 1
    return ids, mask


def _pool(root: Path, tokenizer):
    train, test = _read(root, "train"), _read(root, "test")
    names = sorted({name for _, name in train})
    if len(names) != 77 or len(test) != 3080 or {name for _, name in test} != set(names):
        raise ValueError("unexpected banking77 labels or split")
    text = [s for s, _ in test + train]
    encoded = encode(tokenizer, text)
    normalized = [" ".join(s.casefold().split()) for s in text]
    seen = set(normalized[: len(test)])
    prompts = {tuple(s) for s in encoded[: len(test)]}
    pool = defaultdict(list)
    for i, (_, name) in enumerate(train, len(test)):
        key = tuple(encoded[i])
        if normalized[i] in seen or key in prompts:
            continue
        seen.add(normalized[i])
        prompts.add(key)
        pool[name].append(i)
    return names, test + train, encoded, pool, len(test)


def _select(pool, names, test_size, smoke):
    # the smoke test only uses training rows, including for its mock evaluation.
    rng = random.Random(1234)
    selected = {"train": [], "val": [], "test": []}
    for name in names:
        rows = rng.sample(pool[name], 6 if smoke else 24)
        a, b = (3, 4) if smoke else (16, 24)
        selected["train"].extend(rows[:a])
        selected["val"].extend(rows[a:b])
        selected["test"].extend(rows[b:])
    if not smoke:
        selected["test"] = list(range(test_size))
    return selected


def prepare(root: Path, tokenizer, smoke: bool):
    names, records, encoded, pool, test_size = _pool(root, tokenizer)
    if smoke:
        names = names[:4]
    categories = {name: i for i, name in enumerate(names)}
    selected = _select(pool, names, test_size, smoke)
    indices = []
    splits = {}
    for key, rows in selected.items():
        splits[key] = torch.arange(len(indices), len(indices) + len(rows))
        indices.extend(rows)
    labels = [name for _, name in records]
    y = torch.tensor([categories[labels[i]] for i in indices])
    ids, mask = pad(tokenizer, [encoded[i] for i in indices])
    return ids, mask, y, splits, names


def fresh(root: Path, tokenizer, *, size: int = 3072):
    """sample unused requests from the de-duplicated train pool. indices refer to train.csv."""
    names, records, encoded, pool, offset = _pool(root, tokenizer)
    used = set()
    for smoke in (False, True):
        for rows in _select(pool, names[:4] if smoke else names, offset, smoke).values():
            used.update(rows)
    remaining = sorted(i for group in pool.values() for i in group if i not in used)
    if not 1 <= size <= len(remaining):
        raise ValueError("invalid fresh holdout size")
    selected = random.Random(20261212).sample(remaining, size)
    ids, mask = pad(tokenizer, [encoded[i] for i in selected])
    labels = torch.tensor([names.index(records[i][1]) for i in selected])
    return ids, mask, labels, torch.tensor(selected) - offset
