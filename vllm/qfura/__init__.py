# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QFuRA adapter serving support for vLLM (Mode 1 load-time merge & Mode 2 runtime)."""

from vllm.qfura.qfura_adapter import (
    QFuRAAdapterStore,
    apply_moe_qfura_r,
    apply_moe_qfura_r_by_offsets,
    apply_moe_qfura_r_flat,
    dequantize_nvfp4,
    fast_block_svd,
    install_qfura_runtime_adapters,
    quantize_nvfp4,
    quantize_nvfp4_modelopt,
    swap_qfura_adapter,
)

__all__ = [
    "QFuRAAdapterStore",
    "apply_moe_qfura_r",
    "apply_moe_qfura_r_by_offsets",
    "apply_moe_qfura_r_flat",
    "dequantize_nvfp4",
    "fast_block_svd",
    "install_qfura_runtime_adapters",
    "quantize_nvfp4",
    "quantize_nvfp4_modelopt",
    "swap_qfura_adapter",
]
