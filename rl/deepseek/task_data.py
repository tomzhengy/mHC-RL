"""reproduce the five held-out classification samples for the joint scalar study."""

import argparse
import hashlib
import json
import math
import random
import unicodedata
from collections import Counter
from itertools import islice
from pathlib import Path
from typing import NamedTuple

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

SEED = 20261213
CAP = 42
TRAIN, VAL, TEST = 512, 192, 1024

# minnow and nanowhale use the same tokenizer file. record both original filters.
TOKENIZERS = {
    "deepseek-ai/DeepSeek-V4-Flash-Base": "8855555deef230a27a21a8d6f294b7b7497759b6",
    "Calandracas/minnow-pico-50M-base": "9829bc05dfb76e90df1233f23412d61438f8bd7b",
}


class Source(NamedTuple):
    repo: str
    revision: str
    folder: str
    evaluation: str
    train_sha256: str
    test_sha256: str


SOURCES = {
    "sst2": Source(
        "nyu-mll/glue",
        "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c",
        "sst2",
        "validation",
        "66a253e67968acfabcbe49dbe9da964b42ac1c851c40ab760e8c8942efdb3229",
        "a1371f3b3a7b0bcefa8388799a9359dc3ce76c349cc0079507a7991364fd2a9b",
    ),
    "trec": Source(
        "CogComp/trec",
        "65752bf53af25bc935a0dce92fb5b6c930728450",
        "default",
        "test",
        "5ffb07b1cbd45e47b4dd1dd113dadd19e44eb260721114c6147e0ce6c1e47590",
        "6aa889b0289e02760644caa22ac9aa833e79e34fb1f1ced69f745a078550c56e",
    ),
    "agnews": Source(
        "fancyzhx/ag_news",
        "eb185aade064a813bc0b7f42de02595523103ca4",
        "data",
        "test",
        "fc508d6d9868594e3da960a8cfeb63ab5a4746598b93428c224397080c1f52ee",
        "71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb",
    ),
    "snli": Source(
        "stanfordnlp/snli",
        "cdb5c3d5eed6ead6e5a341c8e56e669bb666725b",
        "plain_text",
        "test",
        "ef9a7b25d97390a62aeda7abe26aec8640600f50b818eaeb9107097d60ac6620",
        "4696deda851c4d2385f26b58f2e13f9ed9f08ea7b42a3f4c2b97a9d08448878c",
    ),
    "emotion": Source(
        "dair-ai/emotion",
        "cab853a1dbdf4c42c2b3ef2173804746df8825fe",
        "split",
        "test",
        "10817f0f2ea42358bc62f69a09dfb8bd71701727df6d5a387bea742f3ea06417",
        "6f8407fa1ca9c310f55781f082ed73812f6551e8dda2c61973123a121869245b",
    ),
}

PROCEDURE = (
    "Shuffle both source splits independently using a shared deterministic Python RNG, "
    "evaluation first. Restrict to nonempty labeled examples fitting both tokenizer limits. "
    "Keep up to 1024 uniformly sampled eligible evaluation examples without class balancing. "
    "Round-robin sample 192 development and 512 training examples, balancing classes up to "
    "available eligible counts. Deduplicate normalized NFKC casefolded whitespace-collapsed "
    "text and both raw token representations. For SNLI keep distinct premises. "
    "For SST-2 retain at least five words to reduce fragments."
)


def _source(task, part, raw):
    spec = SOURCES[task]
    split = spec.evaluation if part == "test" else "train"
    filename = f"{split}/0000.parquet" if task == "trec" else f"{split}-00000-of-00001.parquet"
    remote = f"{spec.folder}/{filename}"
    if raw is None:
        path = Path(hf_hub_download(spec.repo, remote, repo_type="dataset", revision=spec.revision))
    else:
        path = raw / f"{task}-{part}.parquet"
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != (spec.test_sha256 if part == "test" else spec.train_sha256):
        raise ValueError(f"checksum mismatch for {path}")
    url = f"https://huggingface.co/datasets/{spec.repo}/resolve/{spec.revision}/{remote}"
    return path, {"url": url, "sha256": digest}


def _normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _eligible(task, table, label, tokenizers, rng, occupied, seen_ids, n):
    order = list(range(len(table)))
    rng.shuffle(order)
    column = "sentence" if task == "sst2" else "text"
    for i in order:
        category = table[label][i].as_py()
        if not 0 <= category < n:
            continue
        if task == "snli":
            premise = " ".join(table["premise"][i].as_py().split())
            hypothesis = " ".join(table["hypothesis"][i].as_py().split())
            text = f"Premise: {premise}\nHypothesis: {hypothesis}"
            key = _normalized(premise)
        else:
            text = " ".join(table[column][i].as_py().split())
            key = _normalized(text)
        if not key or key in occupied or (task == "sst2" and len(text.split()) < 5):
            continue
        ids = [tuple(tok.encode(text, add_special_tokens=False).ids) for tok in tokenizers]
        if any(
            not seq or len(seq) > CAP or seq in seen
            for seq, seen in zip(ids, seen_ids, strict=True)
        ):
            continue
        occupied.add(key)
        for seq, seen in zip(ids, seen_ids, strict=True):
            seen.add(seq)
        yield i, text, category, tuple(map(len, ids))


def _balanced(buckets, size, rng):
    out = []
    while len(out) < size:
        labels = [j for j, rows in enumerate(buckets) if rows]
        if not labels:
            raise ValueError("insufficient eligible training rows")
        rng.shuffle(labels)
        for label in labels[: size - len(out)]:
            out.append(buckets[label].pop())
    rng.shuffle(out)
    return out


def _prepare(task, tokenizers, raw=None):
    spec = SOURCES[task]
    rng = random.Random(SEED)
    label = "coarse_label" if task == "trec" else "label"
    meta = {
        "source": spec.repo,
        "revision": spec.revision,
        "configuration": spec.folder,
        "label": label,
        "train_source": "train",
        "val_source": "train",
        "test_source": spec.evaluation,
        "seed": SEED,
        "tokenizer_revisions": TOKENIZERS,
        "max_raw_tokens": CAP,
        "procedure": PROCEDURE,
        "source_files": {},
        "row_ids": {},
        "sha256": {},
        "counts": {},
        "label_counts": {},
        "max_lengths": {},
    }
    occupied = set()
    seen_ids = [set() for _ in tokenizers]
    result = {}
    chosen = {}
    # reserve the evaluation rows before taking a single training or development row.
    for part in ("test", "train"):
        path, meta["source_files"][part] = _source(task, part, raw)
        table = pq.read_table(path)
        features = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]
        names = features[label]["names"]
        if result.setdefault("classes", names) != names:
            raise ValueError(f"class order mismatch for {task}")
        n = len(names)
        rows = _eligible(task, table, label, tokenizers, rng, occupied, seen_ids, n)
        if part == "test":
            chosen["test"] = list(islice(rows, TEST))
        else:
            minimum = math.ceil(TRAIN / n) + math.ceil(VAL / n)
            buckets = [[] for _ in names]
            for row in rows:
                buckets[row[2]].append(row)
                if all(len(bucket) >= minimum for bucket in buckets):
                    break
            # when a rare class runs out, distribute the remaining slots among the others.
            chosen["val"] = _balanced(buckets, VAL, rng)
            chosen["train"] = _balanced(buckets, TRAIN, rng)
    for split, rows in chosen.items():
        counts = Counter(row[2] for row in rows)
        if len(counts) != n:
            raise ValueError(f"missing class in {task}/{split}")
        samples = [[text, category] for _, text, category, _ in rows]
        payload = json.dumps(samples, ensure_ascii=False, separators=(",", ":")).encode()
        meta["row_ids"][split] = [row[0] for row in rows]
        meta["counts"][split] = len(rows)
        meta["label_counts"][split] = [counts[j] for j in range(n)]
        meta["max_lengths"][split] = [max(r[3][i] for r in rows) for i in range(len(tokenizers))]
        meta["sha256"][split] = hashlib.sha256(payload).hexdigest()
        result[split] = samples
    result["metadata"] = meta
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--raw",
        type=Path,
        help="offline directory of <task>-{train,test}.parquet files, using cached tokenizers",
    )
    args = parser.parse_args()
    tokenizers = [
        Tokenizer.from_file(
            hf_hub_download(
                model, "tokenizer.json", revision=revision, local_files_only=args.raw is not None
            )
        )
        for model, revision in TOKENIZERS.items()
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    for task in SOURCES:
        result = _prepare(task, tokenizers, args.raw)
        output = args.output / f"{task}.json"
        tmp = output.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(output)
        print(task, result["metadata"]["counts"], flush=True)


if __name__ == "__main__":
    main()
