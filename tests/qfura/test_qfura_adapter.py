# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for QFuRA adapter serving (Mode 1 merge & Mode 2 runtime + hot-swap)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from vllm.config.load import LoadConfig
from vllm.qfura import (
    QFuRAAdapterStore,
    dequantize_nvfp4,
    fast_block_svd,
    install_qfura_runtime_adapters,
    quantize_nvfp4,
    quantize_nvfp4_modelopt,
    swap_qfura_adapter,
)
from vllm.qfura.qfura_adapter import (
    _QFuRADenseRuntimeWrapper,
    _QFuRAFusedDenseRuntimeWrapper,
    _nvfp4_roundtrip_core,
)


def _make_synthetic_adapter(
    path: Path,
    base_weights: dict[str, torch.Tensor],
    *,
    scale_mult: float = 1.15,
    n_blocks_dense: int = 4,
    n_blocks_gu: int = 4,
    n_blocks_dn: int = 2,
) -> Path:
    """Build an Automodel-format adapter_model.safetensors from synthetic base weights."""
    tensors: dict[str, torch.Tensor] = {}

    for key, w in base_weights.items():
        if ".experts." in key:
            continue
        l_mat, s_mat, r_mat = fast_block_svd(w, n_blocks=n_blocks_dense)
        mod = key[: -len(".weight")]
        tensors[f"base_model.model.{mod}.fura_r"] = r_mat.to(torch.bfloat16)
        tensors[f"base_model.model.{mod}.fura_s"] = (s_mat * scale_mult).to(torch.bfloat16)

    # Experts: layers.0.mlp.experts.{eid}.{gate_proj,up_proj,down_proj}.weight
    eids = sorted(
        {
            int(k.split(".experts.")[1].split(".")[0])
            for k in base_weights
            if ".experts." in k and k.endswith(".weight")
        }
    )
    if eids:
        r_gu_list, s_gu_list, r_dn_list, s_dn_list = [], [], [], []
        for eid in eids:
            w_g = base_weights[f"model.language_model.layers.0.mlp.experts.{eid}.gate_proj.weight"]
            w_u = base_weights[f"model.language_model.layers.0.mlp.experts.{eid}.up_proj.weight"]
            w_d = base_weights[f"model.language_model.layers.0.mlp.experts.{eid}.down_proj.weight"]
            _, s_gu, r_gu = fast_block_svd(torch.cat([w_g, w_u], dim=0), n_blocks=n_blocks_gu)
            _, s_dn, r_dn = fast_block_svd(w_d, n_blocks=n_blocks_dn)
            r_gu_list.append(r_gu)
            s_gu_list.append(s_gu.squeeze(0) * scale_mult)
            r_dn_list.append(r_dn)
            s_dn_list.append(s_dn.squeeze(0) * (2.0 - scale_mult))
        prefix = "base_model.model.model.language_model.layers.0.mlp.experts"
        tensors[f"{prefix}.fura_gate_and_up_r"] = torch.stack(r_gu_list, 0).to(torch.bfloat16)
        tensors[f"{prefix}.fura_gate_and_up_s"] = torch.stack(s_gu_list, 0).to(torch.bfloat16)
        tensors[f"{prefix}.fura_down_r"] = torch.stack(r_dn_list, 0).to(torch.bfloat16)
        tensors[f"{prefix}.fura_down_s"] = torch.stack(s_dn_list, 0).to(torch.bfloat16)

    path.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path / "adapter_model.safetensors"))
    return path


class _MockReturnBiasLinear(nn.Module):
    """Minimal mock of vLLM LinearBase returning ``(output, None)``."""

    def __init__(
        self,
        out_features: int,
        in_features: int,
        *,
        output_sizes: list[int] | None = None,
        return_bias: bool = True,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=torch.bfloat16))
        self.bias = None
        self.return_bias = return_bias
        self.skip_bias_add = False
        self.tp_size = 1
        if output_sizes is not None:
            self.output_sizes = output_sizes

    def forward(self, x: torch.Tensor):
        out = F.linear(x, self.weight, self.bias)
        return (out, None) if self.return_bias else out


class _MockFusedExperts:
    def __init__(self) -> None:
        self._qfura_r1_eff = None
        self._qfura_r2_eff = None


class _MockMoEQuantMethod:
    def __init__(self) -> None:
        self.moe_kernel = type("K", (), {"fused_experts": _MockFusedExperts()})()


class _MockRoutedExperts(nn.Module):
    def __init__(self, num_experts: int, inter: int, hidden: int) -> None:
        super().__init__()
        self.w13_weight = nn.Parameter(
            torch.zeros(num_experts, 2 * inter, hidden // 2, dtype=torch.uint8),
            requires_grad=False,
        )
        self.w2_weight = nn.Parameter(
            torch.zeros(num_experts, hidden, inter // 2, dtype=torch.uint8),
            requires_grad=False,
        )
        self.quant_method = _MockMoEQuantMethod()


class _MockQwen4Model(nn.Module):
    """Mini Qwen4-like hierarchy with unfused, fused (+indexer tail), and routed_experts."""

    def __init__(self, hidden: int = 64, inter: int = 32, num_experts: int = 4) -> None:
        super().__init__()
        self.language_model = nn.Module()
        self.language_model.model = nn.Module()
        layer0 = nn.Module()
        # Self-attn with 4-shard Qwen4ExpQSAQKVIndexerLinear (q, k, v + unadapted indexer tail)
        layer0.self_attn = nn.Module()
        layer0.self_attn.qkv_proj = _MockReturnBiasLinear(
            64 + 32 + 32 + 16, hidden, output_sizes=[64, 32, 32, 16]
        )
        layer0.self_attn.o_proj = _MockReturnBiasLinear(hidden, hidden)
        # Shared expert + routed experts (nested under .routed_experts as in vLLM Qwen4Exp)
        layer0.mlp = nn.Module()
        layer0.mlp.shared_expert = nn.Module()
        layer0.mlp.shared_expert.gate_up_proj = _MockReturnBiasLinear(
            2 * inter, hidden, output_sizes=[inter, inter]
        )
        layer0.mlp.shared_expert.down_proj = _MockReturnBiasLinear(hidden, inter)
        layer0.mlp.experts = nn.Module()
        layer0.mlp.experts.routed_experts = _MockRoutedExperts(num_experts, inter, hidden)
        self.language_model.model.layers = nn.ModuleList([layer0])


def test_fast_block_svd_and_nvfp4_roundtrip():
    torch.manual_seed(0)
    w = torch.randn(64, 128, dtype=torch.float32) * 0.1
    l1, s1, r1 = fast_block_svd(w, n_blocks=4)
    l2, s2, r2 = fast_block_svd(w, n_blocks=4)
    # Deterministic sign canonicalization
    assert torch.allclose(l1, l2)
    assert torch.allclose(s1, s2)
    assert torch.allclose(r1, r2)

    # Exact reconstruction: L * diag(S) * R^T == W
    r_eff = r1 * s1.squeeze(0).unsqueeze(1)
    recon = (
        torch.bmm(l1.view(64, 4, 32).permute(1, 0, 2), r_eff.transpose(1, 2))
        .permute(1, 0, 2)
        .reshape(64, 128)
    )
    assert (recon - w).abs().max().item() < 1e-4

    # NVFP4 per-row & ModelOpt quantization roundtrip
    p, s_fp8, s_g = quantize_nvfp4(w)
    w_hat = dequantize_nvfp4(p, s_fp8, s_g)
    cos = F.cosine_similarity(w.flatten(), w_hat.flatten(), dim=0).item()
    assert cos > 0.99

    pm, sm, s2m = quantize_nvfp4_modelopt(w)
    w_hat_m = dequantize_nvfp4(pm, sm, s2m)
    assert s2m.ndim == 0
    assert F.cosine_similarity(w.flatten(), w_hat_m.flatten(), dim=0).item() > 0.99


def test_load_config_qfura_fields():
    cfg_default = LoadConfig()
    assert cfg_default.qfura_adapter is None
    assert cfg_default.qfura_mode == "merge"

    cfg_rt = LoadConfig(qfura_adapter="/tmp/fake", qfura_mode="runtime")
    assert cfg_rt.qfura_adapter == "/tmp/fake"
    assert cfg_rt.qfura_mode == "runtime"


def test_mode1_merge_vs_mode2_runtime_and_hotswap(tmp_path: Path):
    torch.manual_seed(7)
    hidden, inter, num_experts = 64, 32, 4
    base_dense = {
        "model.language_model.layers.0.self_attn.q_proj.weight": torch.randn(64, hidden) * 0.05,
        "model.language_model.layers.0.self_attn.k_proj.weight": torch.randn(32, hidden) * 0.05,
        "model.language_model.layers.0.self_attn.v_proj.weight": torch.randn(32, hidden) * 0.05,
        "model.language_model.layers.0.self_attn.o_proj.weight": torch.randn(hidden, hidden) * 0.05,
        "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight": torch.randn(inter, hidden) * 0.05,
        "model.language_model.layers.0.mlp.shared_expert.up_proj.weight": torch.randn(inter, hidden) * 0.05,
        "model.language_model.layers.0.mlp.shared_expert.down_proj.weight": torch.randn(hidden, inter) * 0.05,
    }
    w_indexer_tail = (torch.randn(16, hidden) * 0.05).to(torch.bfloat16)

    base_all = dict(base_dense)
    checkpoint_stream: list[tuple[str, torch.Tensor]] = [
        (k, v.to(torch.bfloat16)) for k, v in base_dense.items()
    ]
    for eid in range(num_experts):
        for proj, shape in (
            ("gate_proj", (inter, hidden)),
            ("up_proj", (inter, hidden)),
            ("down_proj", (hidden, inter)),
        ):
            w = torch.randn(*shape, dtype=torch.float32) * 0.05
            base_key = f"model.language_model.layers.0.mlp.experts.{eid}.{proj}"
            base_all[f"{base_key}.weight"] = w
            p, s_fp8, s2 = quantize_nvfp4_modelopt(w)
            checkpoint_stream.extend(
                [
                    (f"{base_key}.weight", p),
                    (f"{base_key}.weight_scale", s_fp8),
                    (f"{base_key}.weight_scale_2", s2),
                    (f"{base_key}.input_scale", torch.tensor(0.25, dtype=torch.float32)),
                ]
            )

    adp_a = _make_synthetic_adapter(tmp_path / "adapter_a", base_all, scale_mult=1.25)
    adp_b = _make_synthetic_adapter(tmp_path / "adapter_b", base_all, scale_mult=0.70)

    store_a = QFuRAAdapterStore(str(adp_a))
    merged = dict(
        store_a.wrap_weights_iterator(checkpoint_stream, mode="merge", compute_device=torch.device("cpu"))
    )
    runtime_w = dict(
        store_a.wrap_weights_iterator(checkpoint_stream, mode="runtime", compute_device=torch.device("cpu"))
    )

    # input_scale must pass through untouched
    for eid in range(num_experts):
        k_is = f"model.language_model.layers.0.mlp.experts.{eid}.gate_proj.input_scale"
        assert torch.equal(merged[k_is], torch.tensor(0.25))
        assert torch.equal(runtime_w[k_is], torch.tensor(0.25))

    # Build Mode 1 (merged) and Mode 2 (runtime) mock Qwen4 models
    m_merge = _MockQwen4Model(hidden=hidden, inter=inter, num_experts=num_experts)
    m_runtime = _MockQwen4Model(hidden=hidden, inter=inter, num_experts=num_experts)

    def _load_dense(model: _MockQwen4Model, weights: dict[str, torch.Tensor]) -> None:
        l0 = model.language_model.model.layers[0]
        l0.self_attn.qkv_proj.weight.data.copy_(
            torch.cat(
                [
                    weights["model.language_model.layers.0.self_attn.q_proj.weight"],
                    weights["model.language_model.layers.0.self_attn.k_proj.weight"],
                    weights["model.language_model.layers.0.self_attn.v_proj.weight"],
                    w_indexer_tail,
                ],
                dim=0,
            )
        )
        l0.self_attn.o_proj.weight.data.copy_(
            weights["model.language_model.layers.0.self_attn.o_proj.weight"]
        )
        l0.mlp.shared_expert.gate_up_proj.weight.data.copy_(
            torch.cat(
                [
                    weights["model.language_model.layers.0.mlp.shared_expert.gate_proj.weight"],
                    weights["model.language_model.layers.0.mlp.shared_expert.up_proj.weight"],
                ],
                dim=0,
            )
        )
        l0.mlp.shared_expert.down_proj.weight.data.copy_(
            weights["model.language_model.layers.0.mlp.shared_expert.down_proj.weight"]
        )

    _load_dense(m_merge, merged)
    _load_dense(m_runtime, runtime_w)

    installed = install_qfura_runtime_adapters(m_runtime, store_a, torch.device("cpu"))
    # 2 unfused (o_proj, down_proj) + 2 fused (qkv_proj, gate_up_proj) + 1 MoE (routed_experts)
    assert installed == 5

    l0_rt = m_runtime.language_model.model.layers[0]
    assert isinstance(l0_rt.self_attn.qkv_proj, _QFuRAFusedDenseRuntimeWrapper)
    assert l0_rt.self_attn.qkv_proj.tail_out_size == 16
    assert isinstance(l0_rt.self_attn.o_proj, _QFuRADenseRuntimeWrapper)
    assert isinstance(l0_rt.mlp.shared_expert.gate_up_proj, _QFuRAFusedDenseRuntimeWrapper)
    assert isinstance(l0_rt.mlp.shared_expert.down_proj, _QFuRADenseRuntimeWrapper)

    # RoutedExperts buffer is aliased onto fused_experts._qfura_r1_eff / _qfura_r2_eff
    re_mod = l0_rt.mlp.experts.routed_experts
    fe = re_mod.quant_method.moe_kernel.fused_experts
    assert fe._qfura_r1_eff is re_mod.qfura_r1_eff
    assert fe._qfura_r2_eff is re_mod.qfura_r2_eff

    # Forward parity between Mode 1 (merged) and Mode 2 (runtime) on fused QKV (+indexer tail) & unfused O
    x = torch.randn(3, hidden, dtype=torch.bfloat16)
    qkv_m1, _ = m_merge.language_model.model.layers[0].self_attn.qkv_proj(x)
    qkv_m2, _ = l0_rt.self_attn.qkv_proj(x)
    assert F.cosine_similarity(qkv_m1.float().flatten(), qkv_m2.float().flatten(), dim=0).item() > 0.9999
    # Trailing unadapted indexer slice must match bit-for-bit!
    assert torch.equal(qkv_m1[:, -16:], qkv_m2[:, -16:])

    o_m1, _ = m_merge.language_model.model.layers[0].self_attn.o_proj(x)
    o_m2, _ = l0_rt.self_attn.o_proj(x)
    assert F.cosine_similarity(o_m1.float().flatten(), o_m2.float().flatten(), dim=0).item() > 0.9999

    # MoE expert weights parity (Mode 1 merged NVFP4 vs Mode 2 L_q * R_eff)
    eid = 0
    w_m1_g = dequantize_nvfp4(
        merged[f"model.language_model.layers.0.mlp.experts.{eid}.gate_proj.weight"],
        merged[f"model.language_model.layers.0.mlp.experts.{eid}.gate_proj.weight_scale"],
        merged[f"model.language_model.layers.0.mlp.experts.{eid}.gate_proj.weight_scale_2"],
    )
    w_m2_g = dequantize_nvfp4(
        runtime_w[f"model.language_model.layers.0.mlp.experts.{eid}.gate_proj.weight"],
        runtime_w[f"model.language_model.layers.0.mlp.experts.{eid}.gate_proj.weight_scale"],
        runtime_w[f"model.language_model.layers.0.mlp.experts.{eid}.gate_proj.weight_scale_2"],
    )
    r1_e = re_mod.qfura_r1_eff[eid].float()  # [n, b, b]
    y_m1 = x.float() @ w_m1_g.T
    x_rot = torch.einsum("tnb,nbc->tnc", x.float().view(3, 4, 16), r1_e).reshape(3, hidden)
    y_m2 = x_rot @ w_m2_g.T
    assert F.cosine_similarity(y_m1.flatten(), y_m2.flatten(), dim=0).item() > 0.99

    # Hot-swap Adapter A -> Adapter B in-place: tensor pointers MUST NOT change (CUDA graph safety!)
    o_ptr = l0_rt.self_attn.o_proj.r_eff.data_ptr()
    qkv_ptr = l0_rt.self_attn.qkv_proj.r_eff_stack.data_ptr()
    moe_ptr = re_mod.qfura_r1_eff.data_ptr()

    elapsed = swap_qfura_adapter(m_runtime, str(adp_b))
    assert elapsed >= 0.0
    assert l0_rt.self_attn.o_proj.r_eff.data_ptr() == o_ptr
    assert l0_rt.self_attn.qkv_proj.r_eff_stack.data_ptr() == qkv_ptr
    assert re_mod.qfura_r1_eff.data_ptr() == moe_ptr
    assert fe._qfura_r1_eff.data_ptr() == moe_ptr

    # Output after swap must match Adapter B (not Adapter A!)
    o_after_b, _ = l0_rt.self_attn.o_proj(x)
    assert not torch.allclose(o_after_b, o_m2, atol=1e-2)
    store_b = QFuRAAdapterStore(str(adp_b))
    merged_b = dict(
        store_b.wrap_weights_iterator(checkpoint_stream, mode="merge", compute_device=torch.device("cpu"))
    )
    o_ref_b = F.linear(x, merged_b["model.language_model.layers.0.self_attn.o_proj.weight"])
    assert F.cosine_similarity(o_after_b.float().flatten(), o_ref_b.float().flatten(), dim=0).item() > 0.9999


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel test")
def test_triton_moe_offsets_kernel_gpu():
    from vllm.qfura import apply_moe_qfura_r_by_offsets

    device = torch.device("cuda")
    torch.manual_seed(123)
    e_cnt, k_dim, n_blk, blk_b = 32, 256, 4, 64
    rows = 24
    r_eff = torch.randn(e_cnt, n_blk, blk_b, blk_b, device=device, dtype=torch.bfloat16) * 0.1
    eids = torch.randint(0, e_cnt, (rows,), device=device).sort().values
    counts = torch.bincount(eids, minlength=e_cnt).to(torch.int32)
    offsets = torch.zeros(e_cnt + 1, dtype=torch.int32, device=device)
    offsets[1:] = counts.cumsum(0)
    x = torch.randn(rows, k_dim, device=device, dtype=torch.bfloat16)

    out = apply_moe_qfura_r_by_offsets(x, offsets, r_eff)
    ref = torch.stack(
        [
            torch.einsum("nb,nbc->nc", x[i].float().view(n_blk, blk_b), r_eff[eids[i]].float()).reshape(k_dim)
            for i in range(rows)
        ],
        dim=0,
    )
    assert (out.float() - ref).abs().max().item() < 0.02
