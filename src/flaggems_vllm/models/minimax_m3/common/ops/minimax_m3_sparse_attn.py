# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reuse the existing packed-KV API on backends without a model override."""

from flaggems_vllm.ops.minimax_m3_sparse_attn import (
    minimax_m3_sparse_attn,
    minimax_m3_sparse_attn_decode,
)

__all__ = ["minimax_m3_sparse_attn", "minimax_m3_sparse_attn_decode"]
