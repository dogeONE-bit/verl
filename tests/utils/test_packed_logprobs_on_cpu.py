# Copyright 2026 Individual Contributor
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Regression checks for the pure PyTorch fallback used by deterministic training."""

from unittest.mock import patch

import pytest
import torch

from verl.utils.tensor import torch_functional as verl_F


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rows", [1, 11])
def test_packed_logprobs_and_gradients(monkeypatch, dtype, rows):
    """Compare against the same per-token formula across an uneven last chunk."""
    monkeypatch.setenv("VERL_DISABLE_FLASH_ATTN_CE", "1")
    monkeypatch.setattr(verl_F, "NPU_CROSS_ENTROPY_LOSS_AVAILABLE", False)
    vocab = 37
    monkeypatch.setattr(verl_F, "_PACKED_LOGPROB_CHUNK_BYTES", 4 * vocab * 4)
    gen = torch.Generator().manual_seed(37)
    logits = torch.randn(rows, vocab, 2, generator=gen, dtype=dtype)[..., 1].requires_grad_()
    labels = torch.randint(vocab, (rows,), generator=gen)
    upstream = torch.randn(rows, generator=gen, dtype=dtype)

    actual = verl_F.logprobs_from_logits(logits, labels)
    if dtype in (torch.float32, torch.float64):
        expected = torch.stack([x[y] - x.logsumexp(-1) for x, y in zip(logits, labels, strict=True)])
    else:
        expected = torch.stack([x.log_softmax(-1)[y] for x, y in zip(logits, labels, strict=True)])

    torch.testing.assert_close(actual, expected)
    actual_grad = torch.autograd.grad(actual, logits, upstream)[0]
    expected_grad = torch.autograd.grad(expected, logits, upstream)[0]
    torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.parametrize("label_count", [3, 7])
def test_packed_logprobs_reject_mismatched_label_count(label_count):
    logits = torch.randn(5, 127, dtype=torch.bfloat16)
    labels = torch.zeros(label_count, dtype=torch.long)
    with pytest.raises(ValueError, match="one label per packed token"):
        verl_F.logprobs_from_logits_v2(logits, labels)


def test_flash_ce_still_bypasses_torch_fallback(monkeypatch):
    monkeypatch.delenv("VERL_DISABLE_FLASH_ATTN_CE", raising=False)
    monkeypatch.setattr(verl_F, "FLAH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE", True)
    logits, labels = torch.randn(5, 127), torch.arange(5)
    with patch.object(verl_F, "logprobs_from_logits_flash_attn", return_value=torch.ones(5)) as flash:
        result = verl_F.logprobs_from_logits(logits, labels, inplace_backward=False)
    flash.assert_called_once()
    assert flash.call_args.kwargs == {"inplace_backward": False}
    torch.testing.assert_close(result, torch.ones(5))


def test_packed_logprobs_batch_reductions_without_retaining_normalized_logits(monkeypatch):
    """A lower-precision training pass must not save all normalized vocabulary rows."""
    rows, vocab = 11, 37
    monkeypatch.setattr(verl_F, "_PACKED_LOGPROB_CHUNK_BYTES", 4 * vocab * 4)
    logits = torch.randn(rows, vocab, dtype=torch.bfloat16, requires_grad=True)
    labels = torch.randint(vocab, (rows,))
    saved = []

    def record(tensor):
        if tensor.ndim == 2 and tensor.shape[-1] == vocab:
            saved.append(tensor.untyped_storage().data_ptr())
        return tensor

    with (
        patch.object(verl_F.F, "log_softmax", wraps=verl_F.F.log_softmax) as normalize,
        torch.autograd.graph.saved_tensors_hooks(record, lambda x: x),
    ):
        output = verl_F.logprobs_from_logits_v2(logits, labels)

    assert [call.args[0].size(0) for call in normalize.call_args_list] == [4, 4, 3]
    assert set(saved) <= {logits.untyped_storage().data_ptr()}
    output.sum().backward()
    assert torch.isfinite(logits.grad).all()
