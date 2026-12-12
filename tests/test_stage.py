from types import SimpleNamespace

import pytest

from rl.deepseek import stage


def test_split_reuse_and_repair(tmp_path, monkeypatch):
    root, scratch = tmp_path / "weights", tmp_path / "scratch"
    shards = [f"model-{i:05}-of-00046.safetensors" for i in range(1, 47)]
    names = [*stage._METADATA, *shards]
    entries = [SimpleNamespace(rfilename=name, size=3) for name in names]
    calls = []

    def info(self, repo, **kw):
        assert repo == stage.stream.MODEL_ID and kw["token"] is False
        return SimpleNamespace(sha=stage.stream.REVISION, siblings=entries)

    def download(repo, *, filename, revision, local_dir, token, force_download):
        assert repo == stage.stream.MODEL_ID and revision == stage.stream.REVISION
        assert token is False
        calls.append(filename)
        path = local_dir / filename
        assert force_download == path.exists()
        path.write_bytes(b"bad" if filename != shards[0] or force_download else b"")
        return str(path)

    def manifest(fetch):
        for name in stage.stream._METADATA:
            assert fetch(name).is_file()
        return None, shards[:-1]

    monkeypatch.setattr(stage.HfApi, "model_info", info)
    monkeypatch.setattr(stage, "hf_hub_download", download)
    monkeypatch.setattr(stage.stream, "_manifest", manifest)
    monkeypatch.setattr(stage.time, "sleep", lambda delay: None)
    stage.stage(root, scratch, 4)
    assert set(calls) == set(names[:-1])
    assert calls.count(shards[0]) == 2
    assert all((root / name).is_symlink() for name in names[:-1])
    assert not (root / shards[45]).exists()
    for i, name in enumerate(shards[:45]):
        assert (root / name).resolve().is_relative_to(scratch.resolve()) == (i < 33)

    calls.clear()
    monkeypatch.setattr(stage.HfApi, "model_info", lambda *a, **kw: pytest.fail("unexpected hub"))
    stage.stage(root, scratch)
    assert calls == []
    (root / shards[12]).unlink()
    (root / shards[35]).write_bytes(b"")
    stage.stage(root, scratch)
    assert calls == [shards[35]]
    assert (root / shards[12]).is_file()


def test_worker_cap(tmp_path):
    with pytest.raises(ValueError, match="workers"):
        stage.stage(tmp_path / "w", tmp_path / "s", 5)
