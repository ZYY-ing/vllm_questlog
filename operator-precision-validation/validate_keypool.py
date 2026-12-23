"""Compare HY4 KeyPoolNorm with the replaced PoolNorm and RoPE paths.

All paths consume identical complete groups, projections, APE, gamma and
RoPE factors. Optional real model weights are read from SafeTensors without
loading the model. Run on an independently selected idle Ascend950 card.
"""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401 - register NPU backend before importing vLLM

from vllm_ascend.models.hy_v4_flash.attention import _encode_prefill_indexpool_fp8, pack_c8_li_rows
from vllm_ascend.ops.hy4_keypool import pool_complete_groups
from vllm_ascend.ops.triton.hy_v4_flash.attention_ops import native_indexpool_rope
from vllm_ascend.ops.triton.hy_v4_flash.encode_indexpool_fp8 import (
    encode_indexpool_fp8_fused,
    indexpool_fp8,
)
from vllm_ascend.ops.triton.hy_v4_flash.indexpool_rope import apply_indexpool_rope_factors
from vllm_ascend.ops.triton.hy_v4_flash.pool_norm import (
    pool_norm,
    pool_with_inverse_norm,
    token_key_norm_inverse,
)
from vllm_ascend.utils import enable_custom_op

DIM = 128
RATIO = 4
ROPE_DIM = 64
DEFAULT_EPS = 1e-5
DEFAULT_THETA = 10000000.0


def numeric_metrics(actual, expected):
    """Compare actual tensor values on CPU; cosine is over individual rows."""
    a = actual.detach().float().cpu()
    b = expected.detach().float().cpu()
    difference = a - b
    absolute = difference.abs()
    denom = max(float(b.square().sum().sqrt()), 1e-12)
    cos = F.cosine_similarity(a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1]), dim=-1)
    return dict(elements=a.numel(), mismatch=int((a != b).sum()),
                mismatch_pct=100 * float((a != b).float().mean()),
                max_abs=float(absolute.max()), mean_abs=float(absolute.mean()),
                rmse=float(difference.square().mean().sqrt()),
                relative_l2=float(difference.square().sum().sqrt()) / denom,
                min_cosine=float(cos.min()), mean_cosine=float(cos.mean()),
                nonfinite_actual=int((~torch.isfinite(a)).sum()), nonfinite_expected=int((~torch.isfinite(b)).sum()))


def fp8_metrics(actual, expected):
    """Compare physical FP8 payload bytes, row scales, and decoded values."""
    a, sa = pack_c8_li_rows(actual)
    b, sb = pack_c8_li_rows(expected)
    # View as bytes before transferring to CPU: FP8 comparison support varies.
    ac = a.view(torch.uint8).cpu()
    bc = b.view(torch.uint8).cpu()
    scales_a, scales_b = sa.cpu(), sb.cpu()
    decoded_a = (a.float() * sa.unsqueeze(-1)).cpu()
    decoded_b = (b.float() * sb.unsqueeze(-1)).cpu()
    return dict(payload_elements=ac.numel(), payload_mismatch=int((ac != bc).sum()),
                payload_mismatch_pct=100 * float((ac != bc).float().mean()),
                scale_elements=scales_a.numel(), scale_mismatch=int((scales_a != scales_b).sum()),
                rows_with_payload_or_scale_mismatch=int(((ac != bc).any(-1) | (scales_a != scales_b)).sum()),
                dequantized=numeric_metrics(decoded_a, decoded_b))


def load_parameters(device, model_root, layer):
    if model_root is None:
        wk = torch.randn(DIM, DIM, device=device, dtype=torch.float32) / DIM ** 0.5
        gate = torch.randn_like(wk) / DIM ** 0.5
        ape = torch.randn(RATIO, DIM, device=device, dtype=torch.float32) * 0.1
        gamma = 1 + torch.randn(DIM, device=device, dtype=torch.float32) * 0.1
        return wk.contiguous(), gate.contiguous(), ape.contiguous(), gamma.contiguous()

    from safetensors import safe_open

    indexes = (model_root / "quant_model_weights.safetensors.index.json", model_root / "model.safetensors.index.json")
    index = next((p for p in indexes if p.is_file()), None)
    if index is None:
        raise FileNotFoundError(f"No SafeTensors index under {model_root}")
    mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]

    def read(suffix):
        name = f"model.layers.{layer}.self_attn.compressed_indexer.{suffix}"
        if name not in mapping:
            raise KeyError(f"Weight {name} not present in {index}")
        with safe_open(model_root / mapping[name], framework="pt", device="cpu") as handle:
            return handle.get_tensor(name).float().to(device).contiguous()

    return (read("key_value_projection.weight"), read("key_gate_projection.weight"),
            read("intra_group_ape"), read("key_norm.weight"))


def rope_factors(device, groups, theta, max_position):
    # Complete groups rotate at their first token position, including cache offsets.
    positions = torch.randint(0, max_position // RATIO, (groups,), device=device).long() * RATIO
    frequency = theta ** (-torch.arange(0, ROPE_DIM, 2, device=device, dtype=torch.float32) / ROPE_DIM)
    phase = positions.float()[:, None] * frequency
    return phase.cos().contiguous(), phase.sin().contiguous()


def legacy_decode_rope(keys, cos, sin):
    nope, rotary = keys.split((DIM - ROPE_DIM, ROPE_DIM), dim=-1)
    rotary = rotary.float()
    return native_indexpool_rope(nope, rotary[..., ::2], rotary[..., 1::2], cos, sin, keys.dtype, fuse_layout=True)


def reference_pool(raw, wk, gate, ape):
    """Independent high-precision CPU reference (same inputs and parameters)."""
    v = F.linear(raw.cpu().double(), wk.cpu().double())
    g = F.linear(raw.cpu().double(), gate.cpu().double()) + ape.cpu().double()
    return (v * g.softmax(dim=1)).sum(dim=1)


def reference_norm_rope(pooled, gamma, cos, sin, early_cast, eps):
    normalized = pooled * (pooled.square().mean(dim=-1, keepdim=True) + eps).rsqrt() * gamma.cpu().double()
    if early_cast:
        normalized = normalized.bfloat16().double()
    nope, rotary = normalized.split((DIM - ROPE_DIM, ROPE_DIM), dim=-1)
    even, odd = rotary[..., ::2], rotary[..., 1::2]
    cos, sin = cos.cpu().double(), sin.cpu().double()
    return torch.cat((nope, even * cos - odd * sin, odd * cos + even * sin), dim=-1).bfloat16()


def decode_case(raw, wk, gate, ape, gamma, factors, eps, use_reference):
    cos, sin = factors
    # Disable only the process-local dispatcher so the original Triton path runs.
    os.environ["VLLM_ASCEND_HY4_KEYPOOL"] = "0"
    old_norm = pool_norm(raw, torch.cat((wk, gate)), ape, gamma, eps)
    old_rotated = legacy_decode_rope(old_norm, cos, sin)
    native_norm = pool_complete_groups(raw, wk, gate, ape, gamma=gamma, eps=eps)
    native_separate = legacy_decode_rope(native_norm, cos, sin)
    native_fused = pool_complete_groups(raw, wk, gate, ape, gamma=gamma, eps=eps, rope=factors)
    old_fp8 = encode_indexpool_fp8_fused(old_rotated)
    separate_fp8 = encode_indexpool_fp8_fused(native_separate)
    fused_fp8 = encode_indexpool_fp8_fused(native_fused)
    result = dict(role="decode", groups=raw.shape[0],
                  native_norm_vs_old=numeric_metrics(native_norm, old_norm),
                  separate_rope_vs_old=numeric_metrics(native_separate, old_rotated),
                  fused_rope_vs_old=numeric_metrics(native_fused, old_rotated),
                  fused_vs_separate_rope=numeric_metrics(native_fused, native_separate),
                  separate_fp8_vs_old=fp8_metrics(separate_fp8, old_fp8),
                  fused_fp8_vs_old=fp8_metrics(fused_fp8, old_fp8),
                  fused_fp8_vs_separate=fp8_metrics(fused_fp8, separate_fp8))
    if use_reference:
        ref = reference_pool(raw, wk, gate, ape)
        late = reference_norm_rope(ref, gamma, cos, sin, early_cast=False, eps=eps)
        early = reference_norm_rope(ref, gamma, cos, sin, early_cast=True, eps=eps)
        result["fp64_reference"] = dict(legacy_vs_early_cast=numeric_metrics(old_rotated, early),
                                        separate_vs_early_cast=numeric_metrics(native_separate, early),
                                        fused_vs_late_cast=numeric_metrics(native_fused, late),
                                        early_vs_late_cast=numeric_metrics(early, late))
    return result


def prefill_encode(vectors):
    # Mirror the model's eager encoding dispatch for target-size group spans.
    if 512 <= vectors.shape[0] <= 65536:
        return _encode_prefill_indexpool_fp8(vectors.contiguous())
    return indexpool_fp8(vectors.contiguous())


def prefill_case(raw, wk, gate, ape, gamma, factors, eps, use_reference):
    # The legacy eager Prefill branch does not cast after pooling. Both branches
    # combine inverse RMS, gamma and RoPE before the final BF16/FP8 encoding.
    values = F.linear(raw.float(), wk)
    probabilities = (F.linear(raw.float(), gate) + ape).softmax(dim=1)
    old_pool, old_inverse = pool_with_inverse_norm(values.contiguous(), probabilities.contiguous(), eps)
    new_pool = pool_complete_groups(raw, wk, gate, ape, eps=eps)
    new_inverse = token_key_norm_inverse(new_pool, eps)
    old_rotated = apply_indexpool_rope_factors(old_pool, factors, normalization=(gamma, old_inverse))
    new_rotated = apply_indexpool_rope_factors(new_pool, factors, normalization=(gamma, new_inverse))
    result = dict(role="prefill", groups=raw.shape[0],
                  fp32_pool_vs_old=numeric_metrics(new_pool, old_pool),
                  inverse_rms_vs_old=numeric_metrics(new_inverse.reshape(-1, 1), old_inverse.reshape(-1, 1)),
                  normalized_rope_vs_old=numeric_metrics(new_rotated, old_rotated),
                  fp8_vs_old=fp8_metrics(prefill_encode(new_rotated), prefill_encode(old_rotated)))
    if use_reference:
        ref = reference_pool(raw, wk, gate, ape)
        result["fp64_reference"] = dict(old_pool=numeric_metrics(old_pool, ref), new_pool=numeric_metrics(new_pool, ref))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0, help="NPU index within visible devices")
    parser.add_argument("--mode", choices=("decode", "prefill", "all"), default="all")
    parser.add_argument("--weights", type=Path, help="optional real HY4 W4A8 or W4A4 weight directory")
    parser.add_argument("--layers", type=int, nargs="+", default=(1, 9, 37))
    parser.add_argument("--seed", type=int, default=1122)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--theta", type=float, help="override sparse-attention RoPE theta from model config")
    parser.add_argument("--eps", type=float, help="override RMSNorm epsilon from model config")
    parser.add_argument("--max-position", type=int, default=131072)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--fp64-reference", action="store_true", help="also evaluate independent CPU FP64 mathematical reference")
    parser.add_argument("--output", type=Path, default=Path("keypool_precision.json"))
    args = parser.parse_args()
    theta, eps = DEFAULT_THETA, DEFAULT_EPS
    if args.weights is not None:
        config = json.loads((args.weights / "config.json").read_text(encoding="utf-8"))
        config = config.get("text_config", config)
        theta = config.get("rope_parameters", {}).get("deepseek_sparse_attention", {}).get("rope_theta", theta)
        eps = config.get("rms_norm_eps", eps)
    theta = args.theta if args.theta is not None else theta
    eps = args.eps if args.eps is not None else eps
    if args.trials <= 0 or args.max_position < RATIO or theta <= 0 or eps <= 0:
        parser.error("trials, maximum position, theta and eps must be positive")
    torch.set_num_threads(args.cpu_threads)
    torch.npu.set_device(args.device)
    torch.manual_seed(args.seed)
    assert enable_custom_op()
    device = torch.device(f"npu:{args.device}")
    results = []
    layers = args.layers if args.weights is not None else [None]
    decode_groups = (1, 2, 3, 4, 6, 8, 12, 16, 32, 64, 128)
    prefill_groups = (128, 256, 512, 1024)
    with torch.inference_mode():
        for layer in layers:
            wk, gate, ape, gamma = load_parameters(device, args.weights, layer)
            assert wk.shape == gate.shape == (DIM, DIM)
            assert ape.shape == (RATIO, DIM) and gamma.shape == (DIM,)
            roles = (["decode", "prefill"] if args.mode == "all" else [args.mode])
            for role in roles:
                groups = decode_groups if role == "decode" else prefill_groups
                compare = decode_case if role == "decode" else prefill_case
                for count in groups:
                    for trial in range(args.trials):
                        raw = torch.randn(count, RATIO, DIM, device=device, dtype=torch.bfloat16)
                        factors = rope_factors(device, count, theta, args.max_position)
                        row = compare(raw, wk, gate, ape, gamma, factors, eps, args.fp64_reference)
                        row.update(layer=layer, trial=trial, seed=args.seed, theta=theta, eps=eps)
                        results.append(row)
                        print(json.dumps(row), flush=True)
                        args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
