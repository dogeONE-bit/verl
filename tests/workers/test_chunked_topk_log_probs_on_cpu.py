# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""Compare chunked teacher-top-k log probabilities and gradients with dense FP32."""

import os
from types import SimpleNamespace

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import pytest
import torch
import torch.nn.functional as F

from verl.trainer.distillation.fsdp.losses import _chunked_topk_log_probs, compute_forward_kl_topk
from verl.utils.distributed.device import get_device_name, is_device_available


def _reference_topk_log_probs(logits: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
    """Reference: standard log_softmax + gather (the pre-patch code path)."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return torch.gather(log_probs, dim=-1, index=topk_ids)


@pytest.mark.parametrize(
    "B,T,V,K,dtype,atol",
    [
        # Small case: tight tolerance to verify correctness, not numerics.
        (2, 16, 128, 4, torch.float32, 5e-6),
        # Realistic vocab (Qwen-class V=152064) at modest seq.
        (2, 32, 152064, 8, torch.float32, 5e-6),
        # Larger top-K (OPD often uses K=64).
        (2, 32, 152064, 64, torch.float32, 5e-6),
    ],
)
def test_numerical_equivalence(B, T, V, K, dtype, atol):
    """Use realistic vocabulary sizes as well as small regression cases."""
    torch.manual_seed(42)
    logits = torch.randn(B, T, V, dtype=dtype)
    topk_ids = torch.randint(0, V, (B, T, K))

    ref = _reference_topk_log_probs(logits, topk_ids)
    out = _chunked_topk_log_probs(logits, topk_ids, chunk_size=4096)

    max_diff = (ref - out).abs().max().item()
    assert max_diff <= atol, (
        f"Numerical mismatch for B={B}, T={T}, V={V}, K={K}, dtype={dtype}: "
        f"max |ref - out| = {max_diff:.2e} > atol = {atol:.0e}"
    )


@pytest.mark.skipif(not is_device_available(), reason="GPU-only test for low-precision dtypes")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_numerical_equivalence_low_precision_on_gpu(dtype):
    """The reference upcasts before normalization, as under CUDA autocast."""
    torch.manual_seed(42)
    B, T, V, K = 2, 64, 152064, 64
    logits = torch.randn(B, T, V, dtype=dtype, device=get_device_name())
    topk_ids = torch.randint(0, V, (B, T, K), device=get_device_name())

    ref = _reference_topk_log_probs(logits, topk_ids)
    out = _chunked_topk_log_probs(logits, topk_ids, chunk_size=4096)

    torch.testing.assert_close(out, ref)


@pytest.mark.parametrize("chunk_size", [1, 64, 256, 1024, 4096, 16384, 99999999])
def test_chunk_size_invariance(chunk_size):
    """Result is independent of chunk_size (only changes memory/speed, not numerics)."""
    torch.manual_seed(123)
    B, T, V, K = 2, 64, 152064, 32
    logits = torch.randn(B, T, V, dtype=torch.float32)
    topk_ids = torch.randint(0, V, (B, T, K))

    # Single-chunk reference (chunk_size larger than N).
    out_single = _chunked_topk_log_probs(logits, topk_ids, chunk_size=99999999)
    out = _chunked_topk_log_probs(logits, topk_ids, chunk_size=chunk_size)

    max_diff = (out - out_single).abs().max().item()
    assert max_diff <= 5e-6, f"Result depends on chunk_size={chunk_size}: max diff vs single-chunk = {max_diff:.2e}"


def test_gradient_correctness():
    """Backward gradients match the reference implementation."""
    torch.manual_seed(7)
    B, T, V, K = 2, 16, 1024, 8

    # Build two identical input copies for autograd.
    logits1 = torch.randn(B, T, V, dtype=torch.float32, requires_grad=True)
    logits2 = logits1.detach().clone().requires_grad_(True)
    topk_ids = torch.randint(0, V, (B, T, K))

    ref = _reference_topk_log_probs(logits1, topk_ids)
    out = _chunked_topk_log_probs(logits2, topk_ids, chunk_size=4)

    # Forward equivalence (sanity).
    assert (ref - out).abs().max().item() <= 5e-6

    # Backward equivalence: scalar loss = sum.
    ref.sum().backward()
    out.sum().backward()

    grad_diff = (logits1.grad - logits2.grad).abs().max().item()
    assert grad_diff <= 1e-5, f"Gradient mismatch: max diff = {grad_diff:.2e}"


def test_handles_small_chunk_size():
    """Edge case: chunk_size smaller than N still produces correct output."""
    torch.manual_seed(0)
    B, T, V, K = 1, 1, 100, 5
    logits = torch.randn(B, T, V, dtype=torch.float32)
    topk_ids = torch.randint(0, V, (B, T, K))

    ref = _reference_topk_log_probs(logits, topk_ids)
    out = _chunked_topk_log_probs(logits, topk_ids, chunk_size=1)

    assert (ref - out).abs().max().item() <= 5e-6


def test_empty_input():
    """Edge case: N=0 (fully-padded micro-batch) returns empty tensor without error."""
    logits = torch.empty((0, 0, 1024), dtype=torch.float32)
    topk_ids = torch.empty((0, 0, 8), dtype=torch.long)
    out = _chunked_topk_log_probs(logits, topk_ids, chunk_size=4096)
    assert out.shape == (0, 0, 8)
    assert out.dtype == torch.float32


def test_chunked_topk_does_not_save_fp32_vocab_buffers():
    """Multiple chunks must not keep a full set of FP32 logits alive."""
    logits = torch.randn(1, 17, 256, dtype=torch.bfloat16, requires_grad=True)
    ids = torch.randint(256, (1, 17, 4))
    saved = []

    def record(t):
        if t.dtype == torch.float32:
            saved.append(t.numel())
        return t

    with torch.autograd.graph.saved_tensors_hooks(record, lambda t: t):
        out = _chunked_topk_log_probs(logits, ids, chunk_size=4)
    assert sum(saved) < logits.numel()
    out.sum().backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0


@pytest.mark.parametrize("use_task_rewards", [False, True])
def test_chunked_bf16_tail_preserves_gradient(use_task_rewards):
    """Rounding both selected log probabilities to BF16 would clamp away the tail."""
    logits = torch.tensor([0.0, 0.0, -10.0, -10.0], dtype=torch.bfloat16).repeat(1, 3, 1).requires_grad_()
    offsets = torch.tensor([0, 3])
    ids = torch.nested.nested_tensor_from_jagged(torch.tensor([[0, 1]]).repeat(3, 1), offsets)
    teacher = torch.nested.nested_tensor_from_jagged(torch.full((3, 2), 0.4).log(), offsets)
    config = SimpleNamespace(
        distillation_loss=SimpleNamespace(
            use_chunked_topk=True,
            chunked_topk_chunk_size=2,
            use_task_rewards=use_task_rewards,
            use_policy_gradient=False,
            tail_mass_eps=1e-6,
        )
    )
    result = compute_forward_kl_topk(logits, teacher, ids, config, "thd", include_tail=True)
    ref_logits = logits.detach().float().requires_grad_()
    student = ref_logits.softmax(-1)
    coarse = torch.cat([student[..., :2], student[..., 2:].sum(-1, keepdim=True)], dim=-1)
    target = torch.tensor([0.4, 0.4, 0.2])
    expected = (target * (target.log() - coarse.log())).sum(-1)
    assert (result["student_mass"] < 1).all()
    torch.testing.assert_close(result["distillation_losses"], expected, rtol=1e-3, atol=1e-4)
    if use_task_rewards:
        # The concurrent policy CE backward can reuse the logits as scratch.
        with torch.no_grad():
            logits.zero_()
    result["distillation_losses"].sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(logits.grad.float(), ref_logits.grad, rtol=1e-2, atol=1e-4)
