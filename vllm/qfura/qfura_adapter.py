# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QFuRA adapter serving for vLLM.

Supports two serving modes for Automodel-trained QFuRA adapters
(``adapter_model.safetensors``) loaded alongside a base NVFP4/BF16 checkpoint:

- **Mode 1 (``merge``)**: Load-time in-memory merge. Intercepts base weights as
  they stream from disk, runs deterministic ``fast_block_svd`` to recover
  frozen orthonormal ``L_q``, folds ``W' = L_q · diag(S) · R``, and re-quantizes
  MoE experts back to ModelOpt NVFP4 on-the-fly in memory. Zero inference
  overhead; keeps all stock Blackwell FP4 / CUTLASS kernels and CUDA graphs.
- **Mode 2 (``runtime``)**: Live runtime adapter execution. Loads frozen
  ``L_q`` into model weights and applies pre-fused ``R_eff = R · diag(S)`` live
  before dense linears and MoE GEMMs (CUTLASS NVFP4 with dynamic activation
  scales, or Marlin W4A16). Enables sub-second in-place adapter hot-swapping
  via :func:`swap_qfura_adapter` over one shared frozen base without
  re-quantizing weights.
"""

from __future__ import annotations

import os
import re
import time
from collections import defaultdict
from collections.abc import Iterable, Iterator
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors import safe_open

from vllm.logger import init_logger

logger = init_logger(__name__)

# ---------------------------------------------------------------------------
# Constants matching Automodel's NVFP4 / QFuRA parameterization
# ---------------------------------------------------------------------------

NVFP4_GROUP_SIZE = 16
FP4_MAX = 6.0
FP8_MAX = 448.0
_DEFAULT_SVD_N_BLOCKS = 32

_EXPERT_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.mlp\.experts)\.(?P<eid>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)\.(?P<suffix>weight|weight_scale|weight_scale_2|input_scale)$"
)

# Fused linear projections in Qwen4Exp / Qwen3.5 / Qwen3-Next models.
_FUSED_CHILD_SPECS: dict[str, tuple[str, ...]] = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
    "in_proj_qkvz": ("in_proj_qkv", "in_proj_z"),
}

# ---------------------------------------------------------------------------
# Exact Automodel-parity NVFP4 & fast_block_svd math
# ---------------------------------------------------------------------------

_FP4_MAGNITUDES: list[float] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
_FP4_MIDPOINTS: list[float] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
_FP4_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_fp4_lut(device: torch.device) -> torch.Tensor:
    lut = _FP4_LUT_CACHE.get(device)
    if lut is None:
        lut = torch.tensor(
            [
                0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
            ],
            dtype=torch.float32,
            device=device,
        )
        _FP4_LUT_CACHE[device] = lut
    return lut


def _canonicalize_svd_signs(
    u: torch.Tensor, vh: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic sign canonicalization matching Automodel ``_canonicalize_svd_signs``."""
    abs_u = u.abs()
    max_idx = abs_u.argmax(dim=-2, keepdim=True)
    max_vals = torch.gather(u, dim=-2, index=max_idx)
    signs = torch.where(max_vals >= 0, torch.ones_like(max_vals), -torch.ones_like(max_vals))
    u = u * signs
    vh = vh * signs.transpose(-2, -1)
    return u, vh


def fast_block_svd(
    weight: torch.Tensor,
    n_blocks: int = _DEFAULT_SVD_N_BLOCKS,
    rank: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Block-wise SVD matching Automodel ``fast_block_svd`` (via Gram eigendecomposition).

    Args:
        weight: ``[m, k]`` matrix.
        n_blocks: Number of column blocks ``n`` dividing ``k``.
        rank: Target rank per block (defaults to ``b = k // n_blocks``).

    Returns:
        ``L`` of shape ``[m, n * r]``, ``S`` of shape ``[1, n, r]``,
        ``R`` of shape ``[n, b, r]`` (float32).
    """
    m, k = weight.shape
    if k % n_blocks != 0:
        raise ValueError(f"in_features={k} is not divisible by n_blocks={n_blocks}")
    b = k // n_blocks
    r = b if rank is None else min(rank, b)

    # [m, n, b] -> [n, m, b]
    blocks = weight.float().view(m, n_blocks, b).permute(1, 0, 2).contiguous()

    # Exact fast Gram eigendecomposition when m >= b (matches Automodel fast_block_svd)
    if m >= b:
        gram = torch.bmm(blocks.transpose(1, 2), blocks)  # [n, b, b]
        evals, evecs = torch.linalg.eigh(gram)  # ascending eigenvalues
        evals = evals.flip(-1)[:, :r].clamp_min(0.0)
        v = evecs.flip(-1)[:, :, :r]  # [n, b, r]
        s = torch.sqrt(evals)  # [n, r]
        u_scaled = torch.bmm(blocks, v)  # [n, m, r]
        inv_s = torch.where(s > 1e-12, 1.0 / s.clamp_min(1e-12), torch.zeros_like(s))
        u = u_scaled * inv_s.unsqueeze(1)
        vh = v.transpose(1, 2)
    else:
        u, s, vh = torch.linalg.svd(blocks, full_matrices=False)
        u = u[:, :, :r]
        s = s[:, :r]
        vh = vh[:, :r, :]

    u, vh = _canonicalize_svd_signs(u, vh)
    l_mat = u.permute(1, 0, 2).reshape(m, n_blocks * r).contiguous()
    s_out = s.unsqueeze(0).contiguous()  # [1, n, r]
    r_out = vh.transpose(1, 2).contiguous()  # [n, b, r]
    return l_mat, s_out, r_out


def quantize_nvfp4(
    tensor: torch.Tensor,
    group_size: int = NVFP4_GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a 2D ``[out, in]`` tensor to NVFP4 with per-row global scale (Automodel parity)."""
    orig_shape = tensor.shape
    t = tensor.float()
    if orig_shape[-1] % group_size != 0:
        raise ValueError(f"Last dim {orig_shape[-1]} must be divisible by {group_size}")

    # Per-row global scale (matches Automodel LinearQFuRA / GroupedExpertsQFuRANVFP4)
    row_amax = t.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    global_scale = row_amax / (FP8_MAX * FP4_MAX)  # [..., 1]

    grouped = t.view(*orig_shape[:-1], orig_shape[-1] // group_size, group_size)
    blk_amax = grouped.abs().amax(dim=-1, keepdim=True)  # [..., G, 1]
    blk_scale_fp32 = (blk_amax / (FP4_MAX * global_scale.unsqueeze(-1))).clamp(0.0, FP8_MAX)
    blk_scale_fp8 = blk_scale_fp32.to(torch.float8_e4m3fn)
    eff_scale = (blk_scale_fp8.float() * global_scale.unsqueeze(-1)).clamp_min(1e-30)

    scaled = grouped / eff_scale
    sign_bit = (scaled < 0).to(torch.uint8) << 3
    abs_val = scaled.abs()

    # Nearest FP4 E2M1 magnitude index in [0..7]
    mids = torch.tensor(_FP4_MIDPOINTS, dtype=torch.float32, device=t.device)
    code = torch.bucketize(abs_val, mids).to(torch.uint8)
    nibble = (sign_bit | code).view(*orig_shape)

    # Pack 2 nibbles per byte (low nibble = even col, high nibble = odd col)
    packed = (nibble[..., 0::2] | (nibble[..., 1::2] << 4)).contiguous()
    return packed, blk_scale_fp8.squeeze(-1).contiguous(), global_scale.squeeze(-1).contiguous()


def quantize_nvfp4_modelopt(
    tensor: torch.Tensor,
    group_size: int = NVFP4_GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a 2D ``[out, in]`` tensor to ModelOpt NVFP4 (scalar ``weight_scale_2``)."""
    orig_shape = tensor.shape
    t = tensor.float()
    if orig_shape[-1] % group_size != 0:
        raise ValueError(f"Last dim {orig_shape[-1]} must be divisible by {group_size}")

    tensor_amax = t.abs().amax().clamp_min(1e-12)
    scale_2 = tensor_amax / (FP8_MAX * FP4_MAX)  # scalar float32

    grouped = t.view(*orig_shape[:-1], orig_shape[-1] // group_size, group_size)
    blk_amax = grouped.abs().amax(dim=-1, keepdim=True)
    blk_scale_fp8 = (blk_amax / (FP4_MAX * scale_2)).clamp(0.0, FP8_MAX).to(torch.float8_e4m3fn)
    eff_scale = (blk_scale_fp8.float() * scale_2).clamp_min(1e-30)

    scaled = grouped / eff_scale
    sign_bit = (scaled < 0).to(torch.uint8) << 3
    mids = torch.tensor(_FP4_MIDPOINTS, dtype=torch.float32, device=t.device)
    code = torch.bucketize(scaled.abs(), mids).to(torch.uint8)
    nibble = (sign_bit | code).view(*orig_shape)

    packed = (nibble[..., 0::2] | (nibble[..., 1::2] << 4)).contiguous()
    return packed, blk_scale_fp8.squeeze(-1).contiguous(), scale_2.to(torch.float32)


def dequantize_nvfp4(
    packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    group_size: int = NVFP4_GROUP_SIZE,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize ModelOpt or Automodel NVFP4 tensor back to float."""
    lut = _get_fp4_lut(packed.device)
    low = (packed & 0x0F).to(torch.int64)
    high = ((packed >> 4) & 0x0F).to(torch.int64)
    unpacked = torch.stack((lut[low], lut[high]), dim=-1).reshape(
        *packed.shape[:-1], packed.shape[-1] * 2
    )
    scales = weight_scale.float()
    s2 = weight_scale_2.float()
    if s2.ndim == 0:
        eff = scales * s2
    else:
        while s2.ndim < scales.ndim:
            s2 = s2.unsqueeze(-1)
        eff = scales * s2
    out = unpacked.view(*unpacked.shape[:-1], unpacked.shape[-1] // group_size, group_size)
    out = (out * eff.unsqueeze(-1)).reshape(unpacked.shape)
    return out.to(out_dtype)


def _nvfp4_roundtrip_core(l_mat: torch.Tensor) -> torch.Tensor:
    """Round-trip frozen ``L`` through Automodel's per-row NVFP4 quantization."""
    packed, s_fp8, s_global = quantize_nvfp4(l_mat)
    return dequantize_nvfp4(packed, s_fp8, s_global, out_dtype=torch.float32)


# ---------------------------------------------------------------------------
# Zero-gather CUDA-graph-safe Triton kernels for Mode 2 MoE R_eff transforms
# ---------------------------------------------------------------------------


@triton.jit
def _qfura_moe_block_transform_kernel(
    x_ptr,
    topk_ids_ptr,
    r_ptr,
    out_ptr,
    total_pairs,
    n_blocks,
    stride_xm,
    stride_xk,
    stride_re,
    stride_rn,
    stride_rb,
    stride_rc,
    stride_om,
    stride_ok,
    TOP_K: tl.constexpr,
    BLOCK_B: tl.constexpr,
    IS_FLAT_X: tl.constexpr,
):
    """Compute ``out[pair, blk, :] = x[src_row, blk, :] @ R_eff[eid, blk, :, :]``."""
    pair_idx = tl.program_id(0)
    blk_idx = tl.program_id(1)
    if pair_idx >= total_pairs:
        return

    eid = tl.load(topk_ids_ptr + pair_idx).to(tl.int64)
    src_row = pair_idx if IS_FLAT_X else (pair_idx // TOP_K)

    offs_b = tl.arange(0, BLOCK_B)
    k_base = blk_idx * BLOCK_B
    x_vec = tl.load(x_ptr + src_row * stride_xm + (k_base + offs_b) * stride_xk).to(tl.float32)

    r_base = r_ptr + eid * stride_re + blk_idx * stride_rn
    r_mat = tl.load(
        r_base + offs_b[:, None] * stride_rb + offs_b[None, :] * stride_rc
    ).to(tl.float32)

    y_vec = tl.sum(x_vec[:, None] * r_mat, axis=0)
    tl.store(
        out_ptr + pair_idx * stride_om + (k_base + offs_b) * stride_ok,
        y_vec.to(out_ptr.dtype.element_ty),
    )


@triton.jit
def _qfura_moe_block_transform_by_offsets_kernel(
    x_ptr,
    expert_offsets_ptr,
    r_ptr,
    out_ptr,
    total_rows,
    num_experts,
    stride_xm,
    stride_xk,
    stride_re,
    stride_rn,
    stride_rb,
    stride_rc,
    stride_om,
    stride_ok,
    BLOCK_B: tl.constexpr,
    LOG2_E: tl.constexpr,
):
    """Transform expert-sorted rows ``x[row, :]`` using ``expert_offsets[0..E]``.

    Finds ``eid`` via ``LOG2_E``-step register binary search over L1-resident
    ``expert_offsets`` (zero gather memory, 100% CUDA-graph safe).
    """
    row_idx = tl.program_id(0)
    blk_idx = tl.program_id(1)
    if row_idx >= total_rows:
        return

    # Guard rows past expert_offsets[num_experts] (e.g. non-local EP padding)
    valid_rows = tl.load(expert_offsets_ptr + num_experts)
    offs_b = tl.arange(0, BLOCK_B)
    k_base = blk_idx * BLOCK_B
    x_vec = tl.load(x_ptr + row_idx * stride_xm + (k_base + offs_b) * stride_xk).to(tl.float32)

    if row_idx >= valid_rows:
        tl.store(
            out_ptr + row_idx * stride_om + (k_base + offs_b) * stride_ok,
            x_vec.to(out_ptr.dtype.element_ty),
        )
        return

    lo = tl.zeros((), dtype=tl.int32)
    hi = tl.full((), num_experts, dtype=tl.int32)
    for _ in tl.static_range(LOG2_E):
        mid = (lo + hi) >> 1
        off = tl.load(expert_offsets_ptr + mid)
        cond = off <= row_idx
        lo = tl.where(cond, mid, lo)
        hi = tl.where(cond, hi, mid)
    eid = lo.to(tl.int64)

    r_base = r_ptr + eid * stride_re + blk_idx * stride_rn
    r_mat = tl.load(
        r_base + offs_b[:, None] * stride_rb + offs_b[None, :] * stride_rc
    ).to(tl.float32)

    y_vec = tl.sum(x_vec[:, None] * r_mat, axis=0)
    tl.store(
        out_ptr + row_idx * stride_om + (k_base + offs_b) * stride_ok,
        y_vec.to(out_ptr.dtype.element_ty),
    )


def apply_moe_qfura_r(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    r_eff: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Transform ``[M, K]`` tokens into ``[M * topk, K]`` per-expert QFuRA inputs."""
    m, k = hidden_states.shape
    topk = topk_ids.shape[1]
    total_pairs = m * topk
    _, n_blocks, block_b, rank = r_eff.shape
    assert block_b == rank and n_blocks * block_b == k, (
        f"QFuRA MoE shape mismatch: K={k}, r_eff={tuple(r_eff.shape)}"
    )
    if out is None:
        out = torch.empty((total_pairs, k), dtype=hidden_states.dtype, device=hidden_states.device)
    flat_ids = topk_ids.reshape(-1).contiguous()
    if total_pairs == 0:
        return out
    grid = (total_pairs, n_blocks)
    _qfura_moe_block_transform_kernel[grid](
        hidden_states,
        flat_ids,
        r_eff,
        out,
        total_pairs,
        n_blocks,
        hidden_states.stride(0),
        hidden_states.stride(1),
        r_eff.stride(0),
        r_eff.stride(1),
        r_eff.stride(2),
        r_eff.stride(3),
        out.stride(0),
        out.stride(1),
        TOP_K=topk,
        BLOCK_B=block_b,
        IS_FLAT_X=False,
    )
    return out


def apply_moe_qfura_r_flat(
    x_flat: torch.Tensor,
    topk_ids: torch.Tensor,
    r_eff: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Transform ``[M * topk, K]`` per-pair intermediates into ``[M * topk, K]``."""
    total_pairs, k = x_flat.shape
    _, n_blocks, block_b, rank = r_eff.shape
    assert block_b == rank and n_blocks * block_b == k, (
        f"QFuRA MoE flat shape mismatch: K={k}, r_eff={tuple(r_eff.shape)}"
    )
    if out is None:
        out = torch.empty_like(x_flat)
    flat_ids = topk_ids.reshape(-1).contiguous()
    if total_pairs == 0:
        return out
    grid = (total_pairs, n_blocks)
    _qfura_moe_block_transform_kernel[grid](
        x_flat,
        flat_ids,
        r_eff,
        out,
        total_pairs,
        n_blocks,
        x_flat.stride(0),
        x_flat.stride(1),
        r_eff.stride(0),
        r_eff.stride(1),
        r_eff.stride(2),
        r_eff.stride(3),
        out.stride(0),
        out.stride(1),
        TOP_K=1,
        BLOCK_B=block_b,
        IS_FLAT_X=True,
    )
    return out


def apply_moe_qfura_r_by_offsets(
    x_sorted: torch.Tensor,
    expert_offsets: torch.Tensor,
    r_eff: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Transform expert-sorted ``[N_rows, K]`` tensor using ``expert_offsets[0..E]``."""
    total_rows, k = x_sorted.shape
    num_experts, n_blocks, block_b, rank = r_eff.shape
    assert block_b == rank and n_blocks * block_b == k, (
        f"QFuRA MoE offsets shape mismatch: K={k}, r_eff={tuple(r_eff.shape)}"
    )
    if out is None:
        out = torch.empty_like(x_sorted)
    if total_rows == 0:
        return out
    log2_e = max(1, num_experts.bit_length())
    grid = (total_rows, n_blocks)
    _qfura_moe_block_transform_by_offsets_kernel[grid](
        x_sorted,
        expert_offsets,
        r_eff,
        out,
        total_rows,
        num_experts,
        x_sorted.stride(0),
        x_sorted.stride(1),
        r_eff.stride(0),
        r_eff.stride(1),
        r_eff.stride(2),
        r_eff.stride(3),
        out.stride(0),
        out.stride(1),
        BLOCK_B=block_b,
        LOG2_E=log2_e,
    )
    return out


def _apply_dense_r_eff(x: torch.Tensor, r_eff: torch.Tensor) -> torch.Tensor:
    """Apply block-wise dense QFuRA transform ``x_rot[t, n, b] = x[t, n, :] @ r_eff[n, :, :]``."""
    n, b, _ = r_eff.shape
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1])
    t = x_2d.shape[0]
    # Contiguous [n, T, b] avoids strided-batched cuBLAS OOB reads on SM120 when batch_stride < row_stride.
    x_nb = x_2d.view(t, n, b).transpose(0, 1).contiguous()
    y_nb = torch.bmm(x_nb, r_eff)
    return y_nb.transpose(0, 1).contiguous().reshape(orig_shape)


# ---------------------------------------------------------------------------
# Key normalization & QFuRAAdapterStore
# ---------------------------------------------------------------------------


def _canonical_module_key(key: str) -> str:
    """Normalize HF / Automodel / vLLM module prefixes to ``layers.<idx>...``."""
    for prefix in (
        "base_model.model.model.language_model.",
        "base_model.model.language_model.",
        "base_model.model.model.",
        "base_model.model.",
        "model.language_model.",
        "language_model.model.",
        "language_model.",
        "model.",
    ):
        if key.startswith(prefix):
            key = key[len(prefix) :]
            break
    return key


def _resolve_adapter_file(adapter_path: str) -> str:
    if os.path.isfile(adapter_path):
        return adapter_path
    for candidate in (
        "adapter_model.safetensors",
        "model/adapter_model.safetensors",
        "qfura_adapter.safetensors",
    ):
        full = os.path.join(adapter_path, candidate)
        if os.path.isfile(full):
            return full
    raise FileNotFoundError(
        f"No QFuRA adapter safetensors file found at {adapter_path!r} "
        "(expected adapter_model.safetensors)."
    )


class QFuRAAdapterStore:
    """Loads an Automodel QFuRA adapter and transforms base weights for Mode 1 or Mode 2."""

    def __init__(self, adapter_path: str) -> None:
        self.adapter_path = adapter_path
        self.adapter_file = _resolve_adapter_file(adapter_path)
        self.dense: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
        self.experts: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
        self.recorded_out_features: dict[str, int] = {}

        t0 = time.perf_counter()
        with safe_open(self.adapter_file, framework="pt", device="cpu") as f:
            for raw_key in f.keys():
                if "." not in raw_key:
                    continue
                mod_raw, param_name = raw_key.rsplit(".", 1)
                canon = _canonical_module_key(mod_raw)
                if param_name in ("fura_r", "fura_s"):
                    self.dense[canon][param_name] = f.get_tensor(raw_key)
                elif param_name in (
                    "fura_gate_and_up_r",
                    "fura_gate_and_up_s",
                    "fura_down_r",
                    "fura_down_s",
                ):
                    self.experts[canon][param_name] = f.get_tensor(raw_key)

        logger.info(
            "[QFuRA] Loaded adapter %s in %.2fs: %d dense modules, %d MoE layers",
            self.adapter_file,
            time.perf_counter() - t0,
            len(self.dense),
            len(self.experts),
        )

    @torch.no_grad()
    def _compute_dense_weight(
        self,
        canon_mod: str,
        base_weight: torch.Tensor,
        mode: str,
        dev: torch.device,
    ) -> torch.Tensor:
        orig_dev = base_weight.device
        orig_dtype = base_weight.dtype
        self.recorded_out_features[canon_mod] = int(base_weight.shape[0])

        adp = self.dense[canon_mod]
        r_mat = adp["fura_r"].to(device=dev, dtype=torch.float32)  # [n, b, rank]
        n_blocks, b, rank = r_mat.shape

        w_f32 = base_weight.to(device=dev, dtype=torch.float32)
        l_mat, _, _ = fast_block_svd(w_f32, n_blocks=n_blocks, rank=rank)
        l_q = _nvfp4_roundtrip_core(l_mat)  # [out, n * rank]

        if mode == "merge":
            r_eff = r_mat
            if "fura_s" in adp:
                s = adp["fura_s"].to(device=dev, dtype=torch.float32).squeeze(0).unsqueeze(1)
                r_eff = r_eff * s  # [n, b, rank]
            out_dim = w_f32.shape[0]
            # l_q: [out, n, rank] -> [n, out, rank] @ [n, rank, b] -> [n, out, b] -> [out, in]
            l_blocks = l_q.view(out_dim, n_blocks, rank).permute(1, 0, 2).contiguous()
            merged = torch.bmm(l_blocks, r_eff.transpose(1, 2))
            out = merged.permute(1, 0, 2).reshape(out_dim, n_blocks * b).contiguous()
        else:
            # Mode 2 (runtime): store frozen orthonormal L_q
            out = l_q

        return out.to(device=orig_dev, dtype=orig_dtype)

    @torch.no_grad()
    def _process_moe_layer_experts(
        self,
        raw_prefix: str,
        canon_prefix: str,
        buffered: dict[tuple[int, str], dict[str, torch.Tensor]],
        mode: str,
        dev: torch.device,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        adp = self.experts[canon_prefix]
        r_gu_all = adp["fura_gate_and_up_r"]  # [E, n_gu, b_gu, rank_gu]
        s_gu_all = adp.get("fura_gate_and_up_s")  # [E, n_gu, rank_gu]
        r_dn_all = adp["fura_down_r"]  # [E, n_dn, b_dn, rank_dn]
        s_dn_all = adp.get("fura_down_s")  # [E, n_dn, rank_dn]

        num_experts, gu_n, gu_b, gu_rank = r_gu_all.shape
        _, dn_n, dn_b, dn_rank = r_dn_all.shape
        present_eids = sorted({eid for (eid, _) in buffered.keys()})
        chunk_size = 32

        for c0 in range(0, len(present_eids), chunk_size):
            eids = present_eids[c0 : c0 + chunk_size]
            chunk_e = len(eids)

            gu_list: list[torch.Tensor] = []
            dn_list: list[torch.Tensor] = []
            for eid in eids:
                g_rec = buffered[(eid, "gate_proj")]
                u_rec = buffered[(eid, "up_proj")]
                d_rec = buffered[(eid, "down_proj")]
                w_gate = dequantize_nvfp4(
                    g_rec["weight"].to(dev),
                    g_rec["weight_scale"].to(dev),
                    g_rec["weight_scale_2"].to(dev),
                )
                w_up = dequantize_nvfp4(
                    u_rec["weight"].to(dev),
                    u_rec["weight_scale"].to(dev),
                    u_rec["weight_scale_2"].to(dev),
                )
                w_dn = dequantize_nvfp4(
                    d_rec["weight"].to(dev),
                    d_rec["weight_scale"].to(dev),
                    d_rec["weight_scale_2"].to(dev),
                )
                gu_list.append(torch.cat((w_gate, w_up), dim=0))
                dn_list.append(w_dn)

            w_gu = torch.stack(gu_list, dim=0)  # [C, 2I, H]
            w_dn = torch.stack(dn_list, dim=0)  # [C, H, I]
            inter = w_gu.shape[1] // 2
            hidden = w_dn.shape[1]

            # Batched fast_block_svd across chunk experts (exact Automodel parity)
            l_gu_list = []
            l_dn_list = []
            for local_i in range(chunk_e):
                l_gu_i, _, _ = fast_block_svd(w_gu[local_i], n_blocks=gu_n, rank=gu_rank)
                l_dn_i, _, _ = fast_block_svd(w_dn[local_i], n_blocks=dn_n, rank=dn_rank)
                l_gu_list.append(_nvfp4_roundtrip_core(l_gu_i))
                l_dn_list.append(_nvfp4_roundtrip_core(l_dn_i))
            l_gu_q = torch.stack(l_gu_list, dim=0)  # [C, 2I, H]
            l_dn_q = torch.stack(l_dn_list, dim=0)  # [C, H, I]

            if mode == "merge":
                idx_t = torch.tensor(eids, dtype=torch.long)
                r_gu = r_gu_all[idx_t].to(device=dev, dtype=torch.float32)
                if s_gu_all is not None:
                    r_gu = r_gu * s_gu_all[idx_t].to(device=dev, dtype=torch.float32).unsqueeze(2)
                r_gu_t = r_gu.transpose(2, 3).contiguous()
                l_gu_b = (
                    l_gu_q.view(chunk_e, 2 * inter, gu_n, gu_rank)
                    .permute(0, 2, 1, 3)
                    .reshape(chunk_e * gu_n, 2 * inter, gu_rank)
                )
                out_gu = (
                    torch.bmm(l_gu_b, r_gu_t.reshape(chunk_e * gu_n, gu_rank, gu_b))
                    .view(chunk_e, gu_n, 2 * inter, gu_b)
                    .permute(0, 2, 1, 3)
                    .reshape(chunk_e, 2 * inter, hidden)
                    .contiguous()
                )

                r_dn = r_dn_all[idx_t].to(device=dev, dtype=torch.float32)
                if s_dn_all is not None:
                    r_dn = r_dn * s_dn_all[idx_t].to(device=dev, dtype=torch.float32).unsqueeze(2)
                r_dn_t = r_dn.transpose(2, 3).contiguous()
                l_dn_b = (
                    l_dn_q.view(chunk_e, hidden, dn_n, dn_rank)
                    .permute(0, 2, 1, 3)
                    .reshape(chunk_e * dn_n, hidden, dn_rank)
                )
                out_dn = (
                    torch.bmm(l_dn_b, r_dn_t.reshape(chunk_e * dn_n, dn_rank, dn_b))
                    .view(chunk_e, dn_n, hidden, dn_b)
                    .permute(0, 2, 1, 3)
                    .reshape(chunk_e, hidden, inter)
                    .contiguous()
                )
            else:
                # Mode 2 (runtime): store frozen orthonormal L_q in ModelOpt NVFP4 weights
                out_gu = l_gu_q
                out_dn = l_dn_q

            # Quantize [gate; up] jointly so gate_proj and up_proj share an identical
            # weight_scale_2 (required by ModelOpt CUTLASS/FlashInfer/Marlin MoE kernels).
            for local_i, eid in enumerate(eids):
                p_gu, s_gu, s2_gu = quantize_nvfp4_modelopt(out_gu[local_i])
                p_dn, s_dn, s2_dn = quantize_nvfp4_modelopt(out_dn[local_i])
                for proj_name, p_u8, s_fp8, s2_f32 in (
                    ("gate_proj", p_gu[:inter].contiguous(), s_gu[:inter].contiguous(), s2_gu),
                    ("up_proj", p_gu[inter:].contiguous(), s_gu[inter:].contiguous(), s2_gu.clone()),
                    ("down_proj", p_dn, s_dn, s2_dn),
                ):
                    orig_dev = buffered[(eid, proj_name)]["weight"].device
                    base_key = f"{raw_prefix}.{eid}.{proj_name}"
                    yield f"{base_key}.weight", p_u8.to(orig_dev)
                    yield f"{base_key}.weight_scale", s_fp8.to(orig_dev)
                    yield f"{base_key}.weight_scale_2", s2_f32.to(orig_dev)
                    buffered.pop((eid, proj_name), None)

    def wrap_weights_iterator(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
        *,
        mode: str = "merge",
        compute_device: torch.device | None = None,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """Intercept checkpoint weights to apply QFuRA Mode 1 (merge) or Mode 2 (frozen L)."""
        dev = compute_device or (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
        t0 = time.perf_counter()
        n_dense_done = 0
        n_moe_layers_done = 0

        moe_buffers: dict[str, dict[tuple[int, str], dict[str, torch.Tensor]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        moe_raw_prefixes: dict[str, str] = {}
        moe_expected_projs: dict[str, int] = {
            k: int(v["fura_gate_and_up_r"].shape[0]) * 3 for k, v in self.experts.items()
        }
        moe_ready_projs: dict[str, int] = defaultdict(int)

        for name, tensor in weights:
            # 1. Dense QFuRA target
            if name.endswith(".weight"):
                canon_mod = _canonical_module_key(name[: -len(".weight")])
                if canon_mod in self.dense:
                    new_w = self._compute_dense_weight(canon_mod, tensor, mode, dev)
                    n_dense_done += 1
                    yield name, new_w
                    continue

            # 2. Routed MoE NVFP4 expert target
            m = _EXPERT_KEY_RE.match(name)
            if m is not None:
                raw_prefix = m.group("prefix")
                canon_prefix = _canonical_module_key(raw_prefix)
                if canon_prefix in self.experts:
                    suffix = m.group("suffix")
                    if suffix == "input_scale":
                        yield name, tensor
                        continue
                    eid = int(m.group("eid"))
                    proj = m.group("proj")
                    moe_raw_prefixes[canon_prefix] = raw_prefix
                    rec = moe_buffers[canon_prefix][(eid, proj)]
                    rec[suffix] = tensor
                    if len(rec) == 3:
                        moe_ready_projs[canon_prefix] += 1
                        if moe_ready_projs[canon_prefix] == moe_expected_projs[canon_prefix]:
                            yield from self._process_moe_layer_experts(
                                raw_prefix,
                                canon_prefix,
                                moe_buffers.pop(canon_prefix),
                                mode,
                                dev,
                            )
                            n_moe_layers_done += 1
                    continue

            yield name, tensor

        # Flush any partially-buffered MoE layers (e.g. EP or partial test checkpoints)
        for canon_prefix, buf in list(moe_buffers.items()):
            if buf:
                yield from self._process_moe_layer_experts(
                    moe_raw_prefixes[canon_prefix], canon_prefix, buf, mode, dev
                )
                n_moe_layers_done += 1

        logger.info(
            "[QFuRA] Weight transform (mode=%s) finished in %.2fs: %d dense projections, %d MoE layers",
            mode,
            time.perf_counter() - t0,
            n_dense_done,
            n_moe_layers_done,
        )

    def build_dense_r_eff(
        self, mod_key: str, device: torch.device, dtype: torch.dtype = torch.bfloat16
    ) -> torch.Tensor:
        """Compute fused ``R_eff = R * S`` of shape ``[n, b, rank]`` for Mode 2."""
        adp = self.dense[mod_key]
        r = adp["fura_r"].to(device=device, dtype=torch.float32)
        if "fura_s" in adp:
            s = adp["fura_s"].to(device=device, dtype=torch.float32).squeeze(0).unsqueeze(1)
            r = r * s
        return r.to(dtype=dtype).contiguous()

    def build_moe_r_eff(
        self, canon_prefix: str, device: torch.device, dtype: torch.dtype = torch.bfloat16
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute fused ``(R1_eff, R2_eff)`` of shapes ``[E, n, b, rank]`` for Mode 2."""
        adp = self.experts[canon_prefix]
        r1 = adp["fura_gate_and_up_r"].to(device=device, dtype=torch.float32)
        if "fura_gate_and_up_s" in adp:
            r1 = r1 * adp["fura_gate_and_up_s"].to(device=device, dtype=torch.float32).unsqueeze(2)
        r2 = adp["fura_down_r"].to(device=device, dtype=torch.float32)
        if "fura_down_s" in adp:
            r2 = r2 * adp["fura_down_s"].to(device=device, dtype=torch.float32).unsqueeze(2)
        return r1.to(dtype=dtype).contiguous(), r2.to(dtype=dtype).contiguous()


# ---------------------------------------------------------------------------
# Mode 2 runtime wrappers & live hot-swap
# ---------------------------------------------------------------------------


class _QFuRADenseRuntimeWrapper(nn.Module):
    """Wraps an unfused vLLM linear layer holding frozen ``L_q`` with live ``R_eff``."""

    def __init__(self, inner: nn.Module, r_eff: torch.Tensor, canon_key: str) -> None:
        super().__init__()
        self.inner = inner
        self.canon_key = canon_key
        self.register_buffer("r_eff", r_eff, persistent=False)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.inner, name)

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        z = _apply_dense_r_eff(x, self.r_eff)
        return self.inner(z, *args, **kwargs)


class _QFuRAFusedDenseRuntimeWrapper(nn.Module):
    """Wraps a fused vLLM linear (``qkv_proj``, ``gate_up_proj``, ``in_proj_qkvz``).

    Supports an optional unadapted trailing slice (``tail_out_size``), e.g.
    ``Qwen4ExpQSAQKVIndexerLinear`` which packs ``[q, k, v, indexer_qk]``.
    """

    def __init__(
        self,
        inner: nn.Module,
        sub_keys: tuple[str, ...],
        sub_out_sizes: tuple[int, ...],
        r_effs: list[torch.Tensor],
        tail_out_size: int = 0,
    ) -> None:
        super().__init__()
        self.inner = inner
        self.sub_keys = sub_keys
        self.sub_out_sizes = sub_out_sizes
        self.tail_out_size = int(tail_out_size)
        self._split_sizes = (
            sub_out_sizes + (self.tail_out_size,) if self.tail_out_size > 0 else sub_out_sizes
        )
        self.same_block_shape = len({tuple(r.shape) for r in r_effs}) == 1
        if self.same_block_shape:
            self.register_buffer(
                "r_eff_stack", torch.stack(r_effs, dim=0).contiguous(), persistent=False
            )
            self._r_n = r_effs[0].shape[0]
            self._r_b = r_effs[0].shape[1]
        else:
            self.r_eff_stack = None
            for i, r in enumerate(r_effs):
                self.register_buffer(f"r_eff_{i}", r.contiguous(), persistent=False)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.inner, name)

    def update_r_effs_inplace(self, new_r_effs: list[torch.Tensor]) -> None:
        if self.same_block_shape:
            for i, r in enumerate(new_r_effs):
                self.r_eff_stack[i].copy_(r)
        else:
            for i, r in enumerate(new_r_effs):
                getattr(self, f"r_eff_{i}").copy_(r)

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        weight = self.inner.weight
        bias = getattr(self.inner, "bias", None)
        orig_prefix = x.shape[:-1]
        x_2d = x.reshape(-1, x.shape[-1])
        t = x_2d.shape[0]
        p = len(self.sub_out_sizes)

        w_splits = weight.split(self._split_sizes, dim=0)
        b_splits = (
            bias.split(self._split_sizes, dim=0)
            if bias is not None
            else (None,) * len(self._split_sizes)
        )

        if self.same_block_shape:
            n, b = self._r_n, self._r_b
            x_nb = x_2d.view(t, n, b).transpose(0, 1).contiguous()  # [n, T, b]
            x_rep = x_nb.unsqueeze(0).expand(p, n, t, b).reshape(p * n, t, b).contiguous()
            r_flat = self.r_eff_stack.reshape(p * n, b, b)
            z_all = (
                torch.bmm(x_rep, r_flat)
                .view(p, n, t, b)
                .permute(0, 2, 1, 3)
                .contiguous()
                .reshape(p, t, n * b)
            )
            outs = [F.linear(z_all[i], w_splits[i], b_splits[i]) for i in range(p)]
        else:
            outs = [
                F.linear(
                    _apply_dense_r_eff(x_2d, getattr(self, f"r_eff_{i}")),
                    w_splits[i],
                    b_splits[i],
                )
                for i in range(p)
            ]

        if self.tail_out_size > 0:
            outs.append(F.linear(x_2d, w_splits[p], b_splits[p]))

        out = torch.cat(outs, dim=-1).reshape(*orig_prefix, -1)
        return_bias = getattr(self.inner, "return_bias", True)
        if return_bias:
            skip_bias_add = getattr(self.inner, "skip_bias_add", False)
            return out, (bias if skip_bias_add else None)
        return out


def _infer_fused_sub_out_sizes(
    module: nn.Module,
    sub_keys: tuple[str, ...],
    store: QFuRAAdapterStore,
) -> tuple[tuple[int, ...], int]:
    """Return ``(sub_out_sizes, tail_out_size)`` matching ``module.weight.shape[0]``."""
    total = int(module.weight.shape[0])
    tp_size = int(getattr(module, "tp_size", 1) or 1)

    sizes = [store.recorded_out_features.get(k) for k in sub_keys]
    if all(s is not None for s in sizes):
        sharded = tuple(int(s) // tp_size for s in sizes)  # type: ignore[arg-type]
        if sum(sharded) <= total:
            return sharded, total - sum(sharded)

    if hasattr(module, "output_sizes"):
        raw = [int(x) // tp_size for x in module.output_sizes]
        if len(raw) == len(sub_keys) and sum(raw) <= total:
            return tuple(raw), total - sum(raw)
        # Qwen4ExpQSAQKVIndexerLinear packs [q, k, v, indexer_qk]
        if len(raw) == len(sub_keys) + 1 and sum(raw[: len(sub_keys)]) <= total:
            adapted = tuple(raw[: len(sub_keys)])
            return adapted, total - sum(adapted)
        # Qwen3.5 / Qwen4 in_proj_qkvz has [key_dim, key_dim, value_dim, value_dim]
        if len(raw) == 4 and len(sub_keys) == 2:
            adapted = (raw[0] + raw[1] + raw[2], raw[3])
            if sum(adapted) <= total:
                return adapted, total - sum(adapted)

    even = total // len(sub_keys)
    adapted = tuple(even for _ in sub_keys)
    return adapted, total - sum(adapted)


def _attach_moe_r_eff_to_experts(
    module: nn.Module, r1_eff: torch.Tensor, r2_eff: torch.Tensor
) -> None:
    """Attach live ``R_eff`` tensor references to ``RoutedExperts`` and its fused kernel."""
    module.register_buffer("qfura_r1_eff", r1_eff, persistent=False)
    module.register_buffer("qfura_r2_eff", r2_eff, persistent=False)
    quant_method = getattr(module, "quant_method", None)
    moe_kernel = getattr(quant_method, "moe_kernel", None)
    fused_experts = getattr(moe_kernel, "fused_experts", None)
    if fused_experts is not None:
        fused_experts._qfura_r1_eff = module.qfura_r1_eff
        fused_experts._qfura_r2_eff = module.qfura_r2_eff


@torch.no_grad()
def install_qfura_runtime_adapters(
    model: nn.Module,
    store: QFuRAAdapterStore,
    device: torch.device,
) -> int:
    """Attach Mode 2 runtime QFuRA wrappers and MoE ``R_eff`` buffers to ``model``."""
    t0 = time.perf_counter()
    n_dense = 0
    n_fused = 0
    n_moe = 0

    for full_name, module in list(model.named_modules()):
        if not full_name:
            continue
        canon = _canonical_module_key(full_name)
        parent_name, _, child_name = full_name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model

        # 1. MoE RoutedExperts layer (e.g. `layers.0.mlp.experts` or `...experts.routed_experts`)
        moe_canon = (
            canon[: -len(".routed_experts")]
            if canon.endswith(".routed_experts")
            else canon
        )
        if moe_canon in store.experts and hasattr(module, "w13_weight"):
            r1_eff, r2_eff = store.build_moe_r_eff(moe_canon, device=device, dtype=torch.bfloat16)
            module._qfura_canon_key = moe_canon
            _attach_moe_r_eff_to_experts(module, r1_eff, r2_eff)
            n_moe += 1
            continue

        # 2. Unfused dense linear layer
        if canon in store.dense and hasattr(module, "weight"):
            r_eff = store.build_dense_r_eff(canon, device=device, dtype=module.weight.dtype)
            setattr(parent, child_name, _QFuRADenseRuntimeWrapper(module, r_eff, canon))
            n_dense += 1
            continue

        # 3. Fused dense linear layer (qkv_proj, gate_up_proj, in_proj_qkvz)
        if child_name in _FUSED_CHILD_SPECS and hasattr(module, "weight"):
            canon_parent = _canonical_module_key(parent_name)
            sub_children = _FUSED_CHILD_SPECS[child_name]
            sub_keys = tuple(
                f"{canon_parent}.{sub}" if canon_parent else sub for sub in sub_children
            )
            if all(k in store.dense for k in sub_keys):
                sub_out_sizes, tail_out_size = _infer_fused_sub_out_sizes(
                    module, sub_keys, store
                )
                r_effs = [
                    store.build_dense_r_eff(k, device=device, dtype=module.weight.dtype)
                    for k in sub_keys
                ]
                setattr(
                    parent,
                    child_name,
                    _QFuRAFusedDenseRuntimeWrapper(
                        module, sub_keys, sub_out_sizes, r_effs, tail_out_size=tail_out_size
                    ),
                )
                n_fused += 1

    total = n_dense + n_fused + n_moe
    logger.info(
        "[QFuRA] Installed Mode 2 runtime adapters in %.2fs: "
        "%d unfused dense, %d fused dense, %d MoE layers (total=%d)",
        time.perf_counter() - t0,
        n_dense,
        n_fused,
        n_moe,
        total,
    )
    return total


@torch.no_grad()
def swap_qfura_adapter(
    model: nn.Module,
    new_adapter_path: str,
    device: torch.device | None = None,
) -> float:
    """Hot-swap Mode 2 QFuRA ``R_eff`` buffers in-place without reloading base weights.

    Because every ``R_eff`` tensor is updated via ``.copy_()`` in-place, this is
    immediately visible to captured CUDA graphs and ``torch.compile`` graphs.
    Returns elapsed wall-clock seconds.
    """
    t0 = time.perf_counter()
    store = QFuRAAdapterStore(new_adapter_path)
    n_updated = 0

    for module in model.modules():
        if isinstance(module, _QFuRADenseRuntimeWrapper):
            dev = device or module.r_eff.device
            new_r = store.build_dense_r_eff(module.canon_key, device=dev, dtype=module.r_eff.dtype)
            module.r_eff.copy_(new_r)
            n_updated += 1
        elif isinstance(module, _QFuRAFusedDenseRuntimeWrapper):
            ref = module.r_eff_stack if module.same_block_shape else module.r_eff_0
            dev = device or ref.device
            new_rs = [
                store.build_dense_r_eff(k, device=dev, dtype=ref.dtype) for k in module.sub_keys
            ]
            module.update_r_effs_inplace(new_rs)
            n_updated += 1
        elif hasattr(module, "qfura_r1_eff") and hasattr(module, "_qfura_canon_key"):
            dev = device or module.qfura_r1_eff.device
            new_r1, new_r2 = store.build_moe_r_eff(
                module._qfura_canon_key, device=dev, dtype=module.qfura_r1_eff.dtype
            )
            module.qfura_r1_eff.copy_(new_r1)
            module.qfura_r2_eff.copy_(new_r2)
            n_updated += 1

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    logger.info(
        "[QFuRA] Hot-swapped adapter %s in %.3fs (%d modules updated in-place)",
        new_adapter_path,
        elapsed,
        n_updated,
    )
    return elapsed
