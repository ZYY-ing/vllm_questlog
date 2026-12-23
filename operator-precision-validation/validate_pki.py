"""Compare native HY4 PKI with the replaced CANN IndexPool paths.

Run inside an independently selected Ascend950 environment containing vLLM,
vLLM-Ascend, FlashInfer-Ascend AOT and cann_ops_transformer. All inputs are shared
between the compared operators. No model service is used.
"""

import argparse
import json
import math
import os
from pathlib import Path

import torch
import torch_npu  # noqa: F401 - register NPU backend before importing vLLM

from vllm_ascend.models.hy_v4_flash.attention import (
    C8_BATCH_ROWS,
    _encode_prefill_indexpool_fp8,
    pack_c8_li_rows,
    prepare_tail,
    select_many_c8,
)
from vllm_ascend.ops.hy4_keypool import (
    pool_key_indices,
    supports_decode_pki,
    supports_prefill_pki,
)
from vllm_ascend.ops.triton.hy_v4_flash.attention_ops import native_indexpool_select
from vllm_ascend.ops.triton.hy_v4_flash.encode_indexpool_fp8 import (
    encode_indexpool_fp8_fused,
    indexpool_fp8,
    pack_c8_queries,
)
from vllm_ascend.ops.triton.hy_v4_flash.select_indexpool import select_pages
from vllm_ascend.utils import enable_custom_op

RATIO = 4
BUDGET = 511
TOPK = 2048
HEADS = 16
DIM = 128
MAX_GROUPS = 262144


def candidate_metrics(actual, reference, visible):
    """Set equality and row-contract errors are separate from output order."""
    actual = actual.reshape(-1, TOPK).cpu().tolist()
    reference = reference.reshape(-1, TOPK).cpu().tolist()
    positions = visible.reshape(-1).cpu().tolist()
    result = dict(
        rows=len(positions), valid_rows=0, padded_rows=0, ordered_mismatch_rows=0,
        set_mismatch_rows=0, missing_tokens=0, extra_tokens=0,
        max_missing_tokens_per_row=0, reference_tokens=0, matched_tokens=0,
        padded_rows_with_indices=0, invalid_live_rows=0, duplicate_live_rows=0,
        wrong_count_rows=0, missing_current_pool_rows=0,
    )
    for a, b, pos in zip(actual, reference, positions):
        selected = [x for x in a if x >= 0]
        aset = set(selected)
        bset = {x for x in b if x >= 0}
        if pos < 0:
            result["padded_rows"] += 1
            result["padded_rows_with_indices"] += bool(selected)
            continue
        result["valid_rows"] += 1
        result["ordered_mismatch_rows"] += a != b
        result["set_mismatch_rows"] += aset != bset
        missing = len(bset - aset)
        result["missing_tokens"] += missing
        result["extra_tokens"] += len(aset - bset)
        result["max_missing_tokens_per_row"] = max(result["max_missing_tokens_per_row"], missing)
        result["reference_tokens"] += len(bset)
        result["matched_tokens"] += len(aset & bset)
        result["invalid_live_rows"] += any(x > pos or x < -1 for x in a)
        result["duplicate_live_rows"] += len(selected) != len(aset)
        current_pool_start = (pos // RATIO) * RATIO
        expected_count = min(pos // RATIO, BUDGET) * RATIO + pos % RATIO + 1
        result["wrong_count_rows"] += len(selected) != expected_count
        result["missing_current_pool_rows"] += not set(range(current_pool_start, pos + 1)).issubset(aset)
    total = result["reference_tokens"]
    result["candidate_recall_pct"] = 100 * result["matched_tokens"] / total if total else None
    return result


def bf16_round_away_from_zero(scores):
    """Emulate the PKI documented BF16 CAST_ROUND policy for finite FP32 scores."""
    bits = scores.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    return ((bits + 0x8000) & 0xFFFF0000).to(torch.int32).view(torch.float32)


def reference_row(q, w, key, q_scale, k_scale, pos):
    """CPU score reference; q and key contain the actual FP8 payloads.

    The FP32-ranked and BF16-ranked references share scores and differ only
    in the final BF16 rounding. CPU FP32 reductions need not reproduce AIC FMA
    bitwise, so compare candidate sets and near-cutoff ties.
    """
    if pos < 0:
        empty = torch.full((TOPK,), -1, dtype=torch.int32)
        return empty, empty
    history = pos // RATIO
    if history <= BUDGET:
        dense = torch.full((TOPK,), -1, dtype=torch.int32)
        dense[:pos + 1] = torch.arange(pos + 1, dtype=torch.int32)
        return dense, dense.clone()
    # FP8 payload dot products, positive-part per head, weighted FP32 sum.
    dots = torch.mm(q.float(), key[:history].float().T).clamp_min_(0)
    scores = torch.zeros(history, dtype=torch.float32)
    for head in range(HEADS):
        scores = torch.addcmul(scores, dots[head], w[head] * q_scale[head])
    scores *= k_scale[:history]

    def expand(rank_scores):
        # Stable rank gives the lower logical group ID precedence at a tie.
        groups = torch.argsort(rank_scores, descending=True, stable=True)[:BUDGET].sort().values
        ids = (groups[:, None] * RATIO + torch.arange(RATIO)).flatten()
        tail = torch.arange(history * RATIO, pos + 1)
        result = torch.full((TOPK,), -1, dtype=torch.int32)
        candidates = torch.cat((ids, tail))
        result[:candidates.numel()] = candidates.int()
        return result

    return expand(scores), expand(bf16_round_away_from_zero(scores))


def sample_reference(outputs, q8, qs, weights, visible, key_for_request, samples):
    """Evaluate the same sampled valid rows against independent CPU ranking."""
    positions = visible.cpu()
    valid = [(b, j) for b, row in enumerate(positions.tolist()) for j, v in enumerate(row) if v >= 0]
    if not valid or samples <= 0:
        return {}
    selected = [valid[int(i)] for i in torch.linspace(0, len(valid) - 1, min(samples, len(valid))).tolist()]
    actual_rows = {name: [] for name in outputs}
    fp32, bf16, pos = [], [], []
    cached_request, cached_keys = None, None
    for b, j in selected:
        if b != cached_request:
            cached_keys = key_for_request(b)
            cached_request = b
        key, scale = cached_keys
        p = int(positions[b, j])
        ref_fp32, ref_bf16 = reference_row(q8[b, j].float().cpu(), weights[b, j].float().cpu(),
                                          key, qs[b, j].float().cpu(), scale, p)
        fp32.append(ref_fp32)
        bf16.append(ref_bf16)
        pos.append(p)
        for name, data in outputs.items():
            actual_rows[name].append(data[b, j].cpu())
    p = torch.tensor(pos)
    references = {"fp32_score": torch.stack(fp32), "bf16_score": torch.stack(bf16)}
    result = {"sampled_positions": pos, "fp32_vs_bf16_reference": candidate_metrics(references["fp32_score"], references["bf16_score"], p)}
    for name, rows in actual_rows.items():
        result[name] = {ref: candidate_metrics(torch.stack(rows), data, p) for ref, data in references.items()}
    return result


def decode_case(device, batch, queries, history, page_groups, padding, samples):
    # One unique physical page per active logical page, shared with independent
    # shifts by requests. The remaining table capacity maps to legal pages.
    cols = math.ceil(MAX_GROUPS / page_groups)
    physical = max(math.ceil(history / (RATIO * page_groups)), math.ceil(512 / page_groups))
    table = (torch.arange(cols, dtype=torch.int32, device=device)[None, :] +
             torch.arange(batch, dtype=torch.int32, device=device)[:, None]).remainder(physical).contiguous()
    raw = torch.randn(physical, page_groups, 1, DIM, dtype=torch.bfloat16, device=device)
    keys, scales = pack_c8_li_rows(raw)
    # Old BF16 reads the authoritative E4M3-rounded, power-of-two-scaled key.
    authoritative = (keys.float() * scales.unsqueeze(-1)).bfloat16()
    query = encode_indexpool_fp8_fused(torch.randn(batch, queries, HEADS, DIM, dtype=torch.bfloat16, device=device))
    weights = torch.randn(batch, queries, HEADS, dtype=torch.float32, device=device)
    lengths = (history - torch.arange(batch, device=device)).clamp_min(queries)
    visible = (lengths[:, None] - queries + torch.arange(queries, device=device)).contiguous()
    if padding:
        visible[0].fill_(-1)
        if batch > 1 and queries > 1:
            visible[1, -2:] = -1
    assert supports_decode_pki(query.flatten(0, 1), keys, table, MAX_GROUPS, RATIO)

    def paged(use_pki, first=0, last=batch, out=None):
        return select_pages(query[first:last].flatten(0, 1), weights[first:last].flatten(0, 1),
                            keys, table[first:last], visible[first:last], MAX_GROUPS,
                            scales=scales, use_pki=use_pki, pki_out=out)

    snapshot = torch.full((batch, queries, TOPK), -2, device=device, dtype=torch.int32)
    pki = paged(True, out=snapshot)
    assert pki.data_ptr() == snapshot.data_ptr(), "PKI did not use the requested DFly snapshot buffer"
    assert torch.equal(pki, snapshot), "PKI output does not agree with its direct snapshot"
    old_c8 = paged(False)
    pki_b8 = torch.cat([paged(True, i, min(i + 8, batch)) for i in range(0, batch, 8)])
    # Reproduce the legacy non-B2/B4/B8 per-request BF16 selection, including
    # the production full-recall override. Avoid invoking LI for all-padding rows.
    old_bf16 = []
    for b, pos in enumerate(visible):
        last = int(pos.max().item())
        dense = torch.arange(TOPK, device=device).expand(queries, -1).masked_fill(torch.arange(TOPK, device=device) > pos[:, None], -1)
        if last // RATIO <= BUDGET:
            old_bf16.append(dense)
            continue
        groups = max(512, math.ceil((last + 1) / RATIO))
        k = authoritative[table[b, :math.ceil(groups / page_groups)].long()].reshape(-1, DIM).contiguous()
        selected = native_indexpool_select(query[b], weights[b], k, pos, fuse_postprocess=True)
        old_bf16.append(torch.where((pos // RATIO > BUDGET)[:, None], selected, dense))
    old_bf16 = torch.stack(old_bf16)
    q8, qs = pack_c8_queries(query)

    def logical_keys(b):
        n = max(1, math.ceil((int(visible[b].max().item()) + 1) / (RATIO * page_groups)))
        index = table[b, :n].long()
        # Index BF16 dequantized storage, then recover the matching FP8 values
        # on CPU. Avoid an unsupported advanced-index operation on NPU FP8.
        scale = scales[index].reshape(-1).float().cpu()
        value = authoritative[index].reshape(-1, DIM).float().cpu()
        return value / scale[:, None], scale

    # Comparing native PKI to B8 isolates batching, not legacy score precision.
    result = dict(role="decode", batch=batch, queries=queries, history=history, page_groups=page_groups,
                  table_width=cols, max_groups=MAX_GROUPS, padding=padding,
                  pki_vs_c8_qli=candidate_metrics(pki, old_c8, visible),
                  pki_vs_bf16_li=candidate_metrics(pki, old_bf16, visible),
                  c8_qli_vs_bf16_li=candidate_metrics(old_c8, old_bf16, visible),
                  pki_full_vs_b8=candidate_metrics(pki, pki_b8, visible))
    result["cpu_score_audit"] = sample_reference(dict(pki=pki, c8_qli=old_c8, bf16_li=old_bf16), q8, qs,
                                                  weights, visible, logical_keys, samples)
    return result


def prefill_case(device, rows, history, samples):
    assert 0 < rows <= history and history >= RATIO
    visible = torch.arange(history - rows, history, device=device, dtype=torch.int64)
    raw = torch.randn(history // RATIO, DIM, dtype=torch.bfloat16, device=device)
    keys, scales = pack_c8_li_rows(raw)
    raw_query = torch.randn(rows, HEADS, DIM, device=device, dtype=torch.bfloat16)
    query = (_encode_prefill_indexpool_fp8(raw_query) if 512 <= rows * HEADS <= 65536
             else indexpool_fp8(raw_query))
    weights = torch.randn(rows, HEADS, device=device, dtype=torch.float32)
    q8, qs = pack_c8_li_rows(query.bfloat16())
    assert supports_prefill_pki(query, rows, history, keys.shape[0], tp_shard=False, ratio=RATIO, budget=BUDGET)
    pki = pool_key_indices((q8, qs), weights, (keys, scales), history, RATIO, TOPK)
    # The old Prefill QLI call expects the right edge of its first 16-row tile.
    old_tiles = []
    for first in range(0, rows, C8_BATCH_ROWS):
        last = min(first + C8_BATCH_ROWS, rows)
        old_tiles.append(select_many_c8(query[first:last], weights[first:last], (keys, scales),
                                        history - rows + first + 16, tail=prepare_tail(visible[first:last]),
                                        tp_shard=False, ratio=RATIO, budget=BUDGET))
    c8 = torch.cat(old_tiles)
    result = dict(role="prefill", queries=rows, history=history, pools=keys.shape[0],
                  pki_vs_c8_qli=candidate_metrics(pki, c8, visible))
    result["cpu_score_audit"] = sample_reference(dict(pki=pki[None], c8_qli=c8[None]), q8[None], qs[None], weights[None],
                                                  visible[None], lambda _: (keys.float().cpu(), scales.float().cpu()), samples)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0, help="NPU index in the process's visible-device list")
    parser.add_argument("--mode", choices=("decode", "prefill", "all"), default="all")
    parser.add_argument("--seed", type=int, default=1223)
    parser.add_argument("--cpu-reference-rows", type=int, default=3)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--long", action="store_true", help="also exercise 1M history and 32768-row Prefill")
    parser.add_argument("--output", type=Path, default=Path("pki_precision.json"))
    args = parser.parse_args()
    torch.set_num_threads(args.cpu_threads)
    torch.npu.set_device(args.device)
    torch.manual_seed(args.seed)
    assert enable_custom_op()
    os.environ["VLLM_ASCEND_HY4_PKI"] = "1"
    device = torch.device(f"npu:{args.device}")
    results = []
    decode_cases = [(1, 1, 1024, 16, False), (3, 6, 2049, 16, False),
                    (5, 6, 8192, 16, True), (8, 6, 8192, 16, False),
                    (16, 1, 131072, 128, False), (32, 6, 131072, 128, False)]
    prefill_cases = [(1, 2048), (17, 133121), (603, 133140), (512, 8192), (1024, 131072)]
    if args.long:
        decode_cases.extend([(16, 6, 1048576, 16, True), (32, 6, 1048576, 16, False)])
        prefill_cases.extend([(4096, 1048576), (32768, 36864)])
    with torch.inference_mode():
        if args.mode in ("decode", "all"):
            for case in decode_cases:
                row = decode_case(device, *case, args.cpu_reference_rows)
                row.update(seed=args.seed, device=str(device))
                results.append(row)
                print(json.dumps(row), flush=True)
                args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
        if args.mode in ("prefill", "all"):
            for case in prefill_cases:
                row = prefill_case(device, *case, args.cpu_reference_rows)
                row.update(seed=args.seed, device=str(device))
                results.append(row)
                print(json.dumps(row), flush=True)
                args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
