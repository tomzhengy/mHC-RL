"""stage flash base in two filesystems with one local, offline-readable view."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from . import stream

_METADATA = (*stream._METADATA, "tokenizer.json", "tokenizer_config.json", "LICENSE")


def _retry(name, operation):
    for attempt in range(1, 5):
        try:
            return operation()
        except Exception as exc:
            if attempt == 4:
                raise
            delay = 2**attempt
            print(f"{name} attempt {attempt} failed ({exc}), retrying in {delay}s", flush=True)
            time.sleep(delay)


def _sizes(metadata: Path) -> dict[str, int]:
    path = metadata / "sizes.json"
    if path.exists():
        return json.loads(path.read_text())
    info = _retry(
        "hub manifest",
        lambda: HfApi(token=False).model_info(
            stream.MODEL_ID, revision=stream.REVISION, files_metadata=True, token=False, timeout=30
        ),
    )
    if info.sha != stream.REVISION:
        raise ValueError("unexpected flash base revision")
    sizes = {entry.rfilename: entry.size for entry in info.siblings}
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(sizes))
    temp.replace(path)
    return sizes


def _fetch(name: str, directory: Path, size: int) -> Path:
    if not isinstance(size, int) or size <= 0:
        raise ValueError(f"missing hub file size for {name}")
    dest = directory / name
    if dest.is_file() and dest.stat().st_size == size:
        return dest

    def download():
        hf_hub_download(
            stream.MODEL_ID,
            filename=name,
            revision=stream.REVISION,
            local_dir=directory,
            token=False,
            force_download=dest.exists(),
        )
        if dest.stat().st_size != size:
            raise ValueError(f"expected {size} bytes for {name}, got {dest.stat().st_size}")
        return dest

    return _retry(name, download)


def _link(root: Path, path: Path):
    link = root / path.name
    if link.is_symlink():
        if link.resolve() == path:
            return
        link.unlink()
    link.symlink_to(path)


def stage(root: Path, scratch: Path, workers: int = 4):
    if not 1 <= workers <= 4:
        raise ValueError("expected 1 to 4 workers")
    root = root.resolve()
    home = root.parent / f".{root.name}.stage" / stream.REVISION
    scratch = scratch.resolve() / stream.REVISION
    metadata = home / "metadata"
    for directory in (root, metadata, scratch):
        directory.mkdir(parents=True, exist_ok=True)

    sizes = _sizes(metadata)
    for name in _METADATA:
        _link(root, _fetch(name, metadata, sizes[name]))
    _, shards = stream._manifest(lambda name: root / name)
    if len(shards) != 45 or len(set(shards)) != 45:
        raise ValueError("expected embedding, 43 distinct decoder shards and final head")

    started = time.monotonic()
    total = sum(sizes[name] for name in shards)
    done = 0
    print(f"staging {len(shards)} shards ({total / 2**30:.2f} GiB), {workers} workers", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = [
            pool.submit(_fetch, name, scratch if i < 33 else home, sizes[name])
            for i, name in enumerate(shards)
        ]
        for count, future in enumerate(as_completed(pending), 1):
            path = future.result()
            _link(root, path)
            done += sizes[path.name]
            print(
                f"[{count}/{len(shards)}] {path.name} ready, {done / 2**30:.2f} GiB "
                f"verified in {time.monotonic() - started:.1f}s",
                flush=True,
            )
    print(f"DEEPSEEK_WEIGHTS={root}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    stage(args.root, args.scratch, args.workers)
