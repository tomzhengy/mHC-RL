"""run the paired experiment or classify new requests with a selected checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer

from . import banking, pilot, stream, tune


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["pilot", "flash"], required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=64, help="inference batch size")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--smoke", action="store_true")
    budget.add_argument("--epochs", type=int, help="maximum epochs before validation selection")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--text", action="append")
    args = parser.parse_args()
    if bool(args.text) != bool(args.checkpoint) or (
        args.text and (args.smoke or args.epochs is not None)
    ):
        parser.error("provide --text and --checkpoint together without training flags")
    if args.epochs is not None and args.epochs < 1:
        parser.error("epochs must be positive")

    official = args.model == "flash"
    engine = stream if official else pilot
    model = stream.MODEL_ID if official else pilot.MODEL
    tokenizer = AutoTokenizer.from_pretrained(model, revision=engine.REVISION)
    output = args.output
    summary = output / "summary.json"
    if args.text:
        metadata = json.loads(summary.read_text())
        if metadata["model"] != model or metadata["revision"] != engine.REVISION:
            parser.error("the selected model differs from the training run")
        names = metadata["classes"]
        ids, mask = banking.pad(tokenizer, banking.encode(tokenizer, args.text))
        if args.checkpoint.resolve() not in {
            (output / r["checkpoint"]).resolve()
            for arm in metadata["arms"].values()
            for r in arm["runs"]
        }:
            parser.error("choose a checkpoint from the specified output directory")
    else:
        if summary.exists():
            parser.error("output already contains a completed experiment")
        ids, mask, y, splits, names = banking.prepare(args.workdir / "data", tokenizer, args.smoke)
    key = hashlib.sha256(ids.numpy().tobytes() + mask.numpy().tobytes()).hexdigest()
    work = args.workdir / args.model / key[:16]
    print(f"extracting {len(ids)} prompts with {model} on {args.device}", flush=True)
    cache = engine.extract(ids, mask, work, args.batch_size, args.device)
    if args.text:
        logits = tune.predict(args.checkpoint, cache["streams"], cache["branch"], args.device)
        print(json.dumps([names[i] for i in logits.argmax(1)]))
        return

    print("checking native replay and fitting paired classifiers", flush=True)
    recipe = {"seeds": (41,), "epochs": 2} if args.smoke else {"epochs": args.epochs or 15}
    results = tune.train(cache, y, splits, output, args.device, **recipe)
    results.update(
        model=model,
        revision=engine.REVISION,
        smoke=args.smoke,
        classes=names,
        split_sizes={k: len(v) for k, v in splits.items()},
        dataset_revision=banking.DATA_REVISION,
        prompt_sha256=key,
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        device=str(args.device),
        inference_batch_size=args.batch_size,
    )
    # verify inference from disk before marking the run complete.
    restored = tune.predict(
        output / "mix-41.pt",
        cache["streams"][splits["test"]],
        cache["branch"][splits["test"]],
        args.device,
    )
    saved = torch.load(output / "predictions.pt", map_location="cpu", weights_only=True)
    torch.testing.assert_close(restored, saved["logits"]["mix"][0])
    tmp = summary.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    tmp.replace(summary)
    print(json.dumps(results["comparisons"], indent=2), flush=True)


if __name__ == "__main__":
    main()
