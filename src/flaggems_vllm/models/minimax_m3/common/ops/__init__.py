# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3 operators shared across backends."""

from .gather_nvfp4_index_k import gather_nvfp4_index_k_fp8
from .minimax_m3_sparse_attn import (
    minimax_m3_sparse_attn,
    minimax_m3_sparse_attn_decode,
)

__all__ = [
    "gather_nvfp4_index_k_fp8",
    "minimax_m3_sparse_attn",
    "minimax_m3_sparse_attn_decode",
]
