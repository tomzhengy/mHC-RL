import pytest
import torch

from rl.deepseek.pilot import extract
from rl.deepseek.tune import SuffixClassifier


@pytest.mark.parametrize("bad_mask", [[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 2, 0]])
def test_rejects_invalid_padding(tmp_path, bad_mask):
    with pytest.raises(ValueError, match="right-padded"):
        extract(torch.tensor([[0, 5, 6]]), torch.tensor([bad_mask]), tmp_path, 1, "cpu")


def test_pretrained_pilot_replay_and_padding(tmp_path):
    # the first and last rows have identical prompts but different padding and batch widths.
    ids = torch.tensor([[0, 33, 17, 4, 9], [0, 3, 5, 8, 10], [0, 33, 17, 2, 1]])
    masks = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
    c = extract(ids, masks, tmp_path, 2, "cpu")
    assert c["streams"].shape == (3, 3, 256)
    assert c["branch"].shape == c["features"].shape == (3, 256)
    assert all(v.device.type == "cpu" and not v.requires_grad for v in c.values())
    assert all(torch.isfinite(v).all() for v in c.values())
    assert not torch.all(c["norm"] == 1)
    for key in ("streams", "branch", "features"):
        torch.testing.assert_close(c[key][0], c[key][2], atol=2e-5, rtol=2e-5)

    model = SuffixClassifier(c, classes=2, arm="mix")
    replay = model.replay(c["streams"], c["branch"])
    torch.testing.assert_close(replay, c["features"], atol=2e-5, rtol=2e-5)
    replay.square().sum().backward()
    grad = model.hc.parametrizations.fn[0].rows.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.norm() > 0
