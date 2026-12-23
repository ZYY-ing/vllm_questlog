# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Single-NPU PoolKeyIndexer comparisons with synthetic tensors only."""

import math

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import is_950

pytestmark = pytest.mark.skipif(not is_950(), reason="Requires Ascend A5")
RATIO = 4
BUDGET = 511
TOPK = 2048
HEADS = 16
DIM = 128
PAGE_GROUPS = 128


@pytest.fixture(scope="module")
def operators():
    hy_v4 = pytest.importorskip("flashinfer.hy_v4")
    from cann_ops_transformer import ops
    return hy_v4, ops


def _inputs(batch, queries, history, paged):
    generator = torch.Generator().manual_seed(1024)
    lengths = (history - torch.arange(batch)).int()
    pages = math.ceil(history / (RATIO * PAGE_GROUPS))
    capacity = pages * PAGE_GROUPS if paged else history // RATIO
    table = None
    if paged:
        table = ((torch.arange(pages)[None, :] + torch.arange(batch)[:, None]) % pages).int()
        key_shape = (pages, PAGE_GROUPS, 1, DIM)
    else:
        key_shape = (batch, capacity, 1, DIM)

    # The two FP8 operators receive exactly the same payload and scales.
    def fp8(shape):
        return (torch.randn(shape, generator=generator) * 32).to(torch.float8_e4m3fn)

    q = fp8((batch, queries, HEADS, DIM))
    k = fp8(key_shape)
    w = torch.randn(batch, queries, HEADS, generator=generator)
    qs = torch.full(q.shape[:-1], 0.03125, dtype=torch.float32)
    ks = torch.full(k.shape[:-1], 0.03125, dtype=torch.float32)
    return q, k, w, qs, ks, lengths, capacity, table


def _pki(hy_v4, q, k, w, qs, ks, lengths, capacity, table, active_queries=None):
    batch, queries = q.shape[:2]
    metadata = hy_v4.pool_key_indexer_metadata(
        HEADS, TOPK, RATIO, (lengths % RATIO).npu(),
        seqused_k=(lengths // RATIO).npu(),
        max_seqlen_q=queries, max_seqlen_k=capacity,
        layout_k="PA_BBND" if table is not None else "BSND",
        seqused_q=active_queries.npu() if active_queries is not None else None,
        backend="ascendc",
    )
    assert metadata[1].item() == 0
    snapshot = torch.full((batch, queries, TOPK), -2, dtype=torch.int32).npu()
    page_args = {"block_table": table.npu()} if table is not None else {}
    indices, values = hy_v4.pool_key_indexer(
        q, k, w, qs, ks, TOPK, RATIO, metadata,
        out=(snapshot, torch.empty(0, dtype=torch.float32).npu()),
        backend="ascendc", **page_args,
    )
    assert indices.data_ptr() == snapshot.data_ptr()
    assert values.numel() == 0
    return indices.cpu().long()


def _expand_groups(groups, positions):
    # Independent CPU expansion of CANN group IDs to original token IDs.
    cutoff = positions // RATIO
    sentinel = 262144
    groups = groups.long().masked_fill(
        (groups < 0) | (groups >= cutoff[..., None]), sentinel,
    ).sort(dim=-1).values
    lanes = torch.arange(RATIO)
    history = (groups[..., None] * RATIO + lanes).masked_fill(groups[..., None] == sentinel, -1)
    tail = cutoff[..., None] * RATIO + lanes
    tail = tail.masked_fill(tail > positions[..., None], -1)
    sparse = torch.cat((history.flatten(-2), tail), dim=-1)
    dense = torch.arange(TOPK).expand_as(sparse).masked_fill(
        torch.arange(TOPK) > positions[..., None], -1,
    )
    return torch.where((cutoff > BUDGET)[..., None], sparse, dense)


def _cann_indexer(ops, q, k, w, qs, ks, lengths, capacity, table, quantized):
    batch, queries = q.shape[:2]
    last = lengths - 1
    used = (last // RATIO).clamp_min(BUDGET + 1).npu()
    residual = (last % RATIO).npu()
    layout = "PA_BBND" if table is not None else "BSND"
    if table is None:
        assert batch == 1
        capacity = int(used.item())
        k = k[:, :capacity].contiguous()
        if quantized:
            ks = ks[:, :capacity].contiguous()
    metadata_op = ops.quant_lightning_indexer_metadata if quantized else ops.lightning_indexer_metadata
    metadata = metadata_op(
        HEADS, 1, DIM, BUDGET, *((1,) if quantized else ()),
        seqused_k=used, cmp_residual_k=residual, batch_size=batch,
        max_seqlen_q=queries, max_seqlen_k=capacity,
        layout_q="BSND", layout_k=layout, mask_mode=3, cmp_ratio=RATIO,
    )
    kwargs = dict(
        seqused_k=used, cmp_residual_k=residual, metadata=metadata,
        max_seqlen_q=queries, layout_q="BSND", layout_k=layout,
        mask_mode=3, cmp_ratio=RATIO, return_value=0,
    )
    if table is not None:
        kwargs["block_table"] = table.npu()
    if quantized:
        groups, _ = ops.quant_lightning_indexer(q, k, w, qs, ks, BUDGET, 1, **kwargs)
    else:
        groups, _ = ops.lightning_indexer(q, k, w, BUDGET, **kwargs)
    positions = lengths[:, None] - queries + torch.arange(queries)
    return _expand_groups(groups.reshape(batch, queries, BUDGET).cpu(), positions)


def _report(actual, reference, name):
    recalls = []
    mismatches = 0
    for a, b in zip(actual.flatten(0, 1).tolist(), reference.flatten(0, 1).tolist()):
        selected = {x for x in a if x >= 0}
        expected = {x for x in b if x >= 0}
        recalls.append(len(selected & expected) / max(len(expected), 1))
        mismatches += selected != expected
    recall = sum(recalls) / len(recalls)
    print(f"{name}: mean candidate recall={recall:.8%}, "
          f"set mismatch rows={mismatches}/{len(recalls)}, "
          f"ordered equality={torch.equal(actual, reference)}")
    return mismatches


def _assert_contract(indices, positions):
    for row, position in zip(indices.flatten(0, 1).tolist(), positions.flatten().tolist()):
        assert all(-1 <= token <= position for token in row)
        selected = [token for token in row if token >= 0]
        assert len(selected) == len(set(selected))
        assert len(selected) == min(position // RATIO, BUDGET) * RATIO + position % RATIO + 1
        assert set(range(position // RATIO * RATIO, position + 1)).issubset(selected)


@pytest.mark.parametrize("batch,queries,history,paged", [
    (1, 1, 8192, True),
    (8, 6, 8192, True),
    (16, 1, 131072, True),
    (32, 6, 131072, True),
    (1, 16, 131072, False),
    (1, 512, 8192, False),
])
@torch.inference_mode()
def test_pki_matches_c8_qli(operators, batch, queries, history, paged):
    hy_v4, ops = operators
    q, k, w, qs, ks, lengths, capacity, table = _inputs(batch, queries, history, paged)
    q_npu, k_npu, w_npu, qs_npu, ks_npu = (x.npu() for x in (q, k, w, qs, ks))
    actual = _pki(hy_v4, q_npu, k_npu, w_npu, qs_npu, ks_npu, lengths, capacity, table)
    expected = _cann_indexer(
        ops, q_npu, k_npu, w_npu, qs_npu, ks_npu, lengths, capacity, table, quantized=True,
    )
    positions = lengths[:, None] - queries + torch.arange(queries)
    _assert_contract(actual, positions)
    assert _report(actual, expected, "PKI vs C8 QLI") == 0

    if paged and batch > 8:
        chunked = torch.cat([
            _pki(hy_v4, q_npu[i:i+8], k_npu, w_npu[i:i+8], qs_npu[i:i+8],
                 ks_npu, lengths[i:i+8], capacity, table[i:i+8])
            for i in range(0, batch, 8)
        ])
        assert torch.equal(actual, chunked), "Full-batch and B8 PKI differ"

    # BF16 LI is the older fallback. Feed the exact dequantized FP8 payload.
    # It can rank cutoff ties differently, so report recall without enforcing
    # exact candidate-set equality across distinct numerical representations.
    if paged:
        q_bf16 = (q.float() * qs[..., None]).bfloat16().npu()
        k_bf16 = (k.float() * ks[..., None]).bfloat16()
        legacy = []
        for b in range(batch):
            dense_k = k_bf16[table[b].long()].reshape(1, capacity, 1, DIM).npu()
            legacy.append(_cann_indexer(
                ops, q_bf16[b:b+1], dense_k, w_npu[b:b+1],
                None, None, lengths[b:b+1], capacity, None, quantized=False,
            ))
        legacy = torch.cat(legacy)
        _assert_contract(legacy, positions)
        _report(actual, legacy, "PKI vs BF16 LI")


@torch.inference_mode()
def test_pki_padding_with_explicit_query_lengths(operators):
    hy_v4, _ = operators
    q, k, w, qs, ks, lengths, capacity, table = _inputs(2, 6, 8192, True)
    q, k, w, qs, ks = (x.npu() for x in (q, k, w, qs, ks))
    active = torch.tensor([4, 6], dtype=torch.int32)
    actual = _pki(hy_v4, q, k, w, qs, ks, lengths, capacity, table, active)
    assert torch.all(actual[0, 4:] == -1)
    for b, count in enumerate(active.tolist()):
        positions = lengths[b] - count + torch.arange(count)
        _assert_contract(actual[b:b+1, :count], positions[None, :])
        expected = _pki(hy_v4, q[b:b+1, :count].contiguous(), k,
                        w[b:b+1, :count].contiguous(), qs[b:b+1, :count].contiguous(),
                        ks, lengths[b:b+1], capacity, table[b:b+1])
        assert torch.equal(actual[b:b+1, :count], expected)


@pytest.mark.parametrize("history", [1024, 2047, 2048, 2049])
@torch.inference_mode()
def test_pki_short_context_full_recall(operators, history):
    hy_v4, _ = operators
    q, k, w, qs, ks, lengths, capacity, table = _inputs(1, 6, history, True)
    q, k, w, qs, ks = (x.npu() for x in (q, k, w, qs, ks))
    actual = _pki(hy_v4, q, k, w, qs, ks, lengths, capacity, table)
    positions = lengths[:, None] - 6 + torch.arange(6)
    _assert_contract(actual, positions)
    # Up to 2048 visible tokens all tokens must be recalled.
    for row, position in zip(actual[0], positions[0]):
        if position < TOPK:
            expected = torch.arange(TOPK).masked_fill(torch.arange(TOPK) > position, -1)
            torch.testing.assert_close(row, expected, rtol=0, atol=0)
