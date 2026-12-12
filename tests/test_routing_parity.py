import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from rl.routing import MultiStreamDecoder


@pytest.mark.parametrize("attention", ["eager", "sdpa"])
@pytest.mark.parametrize(
    "second",
    [[6, 7, 8, 9, 10], [0, 0, 6, 7, 8], [6, 7, 8, 0, 0]],
    ids=["unpadded", "left_padding", "right_padding"],
)
@torch.no_grad()
def test_qwen3_zero_gate_matches_native_batch(attention, second):
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        head_dim=8,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        max_position_embeddings=32,
        use_cache=False,
        pad_token_id=0,
        attn_implementation=attention,
    )
    torch.manual_seed(42)
    base = Qwen3ForCausalLM(config).eval()
    wrapped = MultiStreamDecoder(base).eval()
    ids = torch.tensor([[1, 2, 3, 4, 5], second])
    mask = ids.ne(0).long()
    expected = base(input_ids=ids, attention_mask=mask).logits
    actual = wrapped(input_ids=ids, attention_mask=mask, g=0.0).logits
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected)
