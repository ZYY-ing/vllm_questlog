# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Single-NPU KeyPoolNorm comparisons using synthetic tensors only."""

import pytest
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.hy_v4_flash.pool_norm import (
    _pool_norm_kernel,
    pool_with_inverse_norm,
)

pytestmark = pytest.mark.skipif(not is_950(), reason="Requires Ascend A5")

RATIO = 4
DIM = 128
EPS = 1e-6


def _inputs(groups):
    rng = torch.Generator().manual_seed(1024)
    raw = torch.randn(groups, RATIO, DIM, generator=rng).bfloat16()
    wk = torch.randn(DIM, DIM, generator=rng) * 0.02
    gate = torch.randn(DIM, DIM, generator=rng) * 0.02
    ape = torch.randn(RATIO, DIM, generator=rng) * 0.1
    gamma = torch.rand(DIM, generator=rng)
    phase = torch.randn(groups, 32, generator=rng)
    return raw, wk, gate, ape, gamma, phase.cos(), phase.sin()


def _reference_pool(raw, wk, gate, ape):
    values = F.linear(raw.double(), wk.double())
    gates = F.linear(raw.double(), gate.double()) + ape.double()
    return (values * gates.softmax(dim=1)).sum(dim=1)


def _reference_norm(pooled, gamma):
    return pooled * (pooled.square().mean(dim=-1, keepdim=True) + EPS).rsqrt() * gamma.double()


def _rope(keys, cos, sin):
    # HY4 IndexPool rotary_mode=1 outputs [NoPE, rotated-even, rotated-odd].
    nope, rotary = keys.split((64, 64), dim=-1)
    even, odd = rotary[..., ::2], rotary[..., 1::2]
    return torch.cat((nope, even * cos - odd * sin, odd * cos + even * sin), dim=-1)


def _report(name, actual, expected):
    error = (actual.float() - expected.float()).abs()
    print(f"{name}: max_abs={error.max().item():.8g}, mean_abs={error.mean().item():.8g}, "
          f"exact={torch.equal(actual.float(), expected.float())}")


@pytest.fixture(scope="module")
def hy_v4():
    return pytest.importorskip("flashinfer.hy_v4", reason="Requires FlashInfer-Ascend HY4 operators")


@pytest.mark.parametrize("groups", [128, 512, 1024])
@torch.inference_mode()
def test_prefill_keypool_matches_original_pooling(hy_v4, groups):
    raw, wk, gate, ape, _, _, _ = _inputs(groups)
    raw_npu, wk_npu, gate_npu, ape_npu = (x.npu() for x in (raw, wk, gate, ape))

    # Original Prefill NPU path: two projections, softmax, Triton weighted pool.
    values = F.linear(raw_npu.float(), wk_npu)
    probabilities = (F.linear(raw_npu.float(), gate_npu) + ape_npu).softmax(dim=1)
    original, _ = pool_with_inverse_norm(values.contiguous(), probabilities.contiguous(), EPS)

    actual = hy_v4.key_pool_norm(
        raw_npu.reshape(1, groups * RATIO, DIM).float().contiguous(),
        wk_npu, gate_npu, ape_npu, cmp_ratio=RATIO, norm_eps=EPS, backend="ascendc",
    ).reshape(groups, DIM).cpu()
    expected = _reference_pool(raw, wk, gate, ape).float()
    assert actual.dtype == torch.float32
    _report("FlashInfer vs original Prefill", actual, original.cpu())
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-3)
    torch.testing.assert_close(actual, original.cpu(), atol=2e-5, rtol=2e-3)


@pytest.mark.parametrize("groups", [1, 8, 16, 32, 64, 128])
@torch.inference_mode()
def test_decode_keypool_norm_matches_original_triton(hy_v4, groups):
    raw, wk, gate, ape, gamma, _, _ = _inputs(groups)
    raw_npu, wk_npu, gate_npu, ape_npu, gamma_npu = (x.npu() for x in (raw, wk, gate, ape, gamma))

    # Invoke the legacy kernel explicitly so dispatch flags cannot select FlashInfer.
    projected = F.linear(raw_npu.flatten(0, 1).float(), torch.cat((wk_npu, gate_npu)))
    original = torch.empty((groups, DIM), device=raw_npu.device, dtype=raw_npu.dtype)
    _pool_norm_kernel[(groups,)](
        projected, ape_npu, gamma_npu, original, RATIO, DIM, EPS,
        num_warps=4, enable_fp_fusion=False,
    )
    actual = hy_v4.key_pool_norm(
        raw_npu.reshape(1, groups * RATIO, DIM).float().contiguous(),
        wk_npu, gate_npu, ape_npu, rms_norm_weight=gamma_npu,
        cmp_ratio=RATIO, norm_eps=EPS, backend="ascendc",
    ).reshape(groups, DIM).cpu()
    expected = _reference_norm(_reference_pool(raw, wk, gate, ape), gamma).bfloat16()
    assert actual.dtype == torch.bfloat16
    _report("FlashInfer vs legacy Triton RMSNorm", actual, original.cpu())
    torch.testing.assert_close(actual.float(), expected.float(), atol=2e-4, rtol=1e-2)
    torch.testing.assert_close(actual.float(), original.cpu().float(), atol=2e-4, rtol=1.6e-2)


@pytest.mark.parametrize("groups", [16, 32, 64])
@torch.inference_mode()
def test_decode_fused_rope_matches_late_cast_reference(hy_v4, groups):
    raw, wk, gate, ape, gamma, cos, sin = _inputs(groups)
    raw_npu, wk_npu, gate_npu, ape_npu, gamma_npu = (x.npu() for x in (raw, wk, gate, ape, gamma))
    actual = hy_v4.key_pool_norm(
        raw_npu.reshape(1, groups * RATIO, DIM).float().contiguous(),
        wk_npu, gate_npu, ape_npu, rms_norm_weight=gamma_npu,
        cos=cos.unsqueeze(0).npu(), sin=sin.unsqueeze(0).npu(),
        cmp_ratio=RATIO, norm_eps=EPS, rotary_mode=1, backend="ascendc",
    ).reshape(groups, DIM).cpu()

    normalized = _reference_norm(_reference_pool(raw, wk, gate, ape), gamma)
    expected = _rope(normalized, cos.double(), sin.double()).bfloat16()
    early_cast = _rope(normalized.bfloat16().double(), cos.double(), sin.double()).bfloat16()
    assert actual.dtype == torch.bfloat16
    _report("Fused RoPE vs late BF16 cast", actual, expected)
    _report("Fused RoPE vs early BF16 cast", actual, early_cast)
    torch.testing.assert_close(actual.float(), expected.float(), atol=2e-4, rtol=1e-2)
