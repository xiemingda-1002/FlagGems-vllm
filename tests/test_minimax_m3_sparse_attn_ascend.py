# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check separate paged K/V views through the public MiniMax M3 APIs."""

import pytest
import torch

import flaggems_vllm
from tests.accuracy_utils import gems_assert_equal


@pytest.mark.parametrize(
    "decode",
    [
        pytest.param(False, marks=pytest.mark.minimax_m3_sparse_attn),
        pytest.param(True, marks=pytest.mark.minimax_m3_sparse_attn_decode),
    ],
)
def test_separate_kv_forwarding(decode):
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Requires an Ascend NPU")
    q = torch.zeros(2, 4, 128, device="npu", dtype=torch.bfloat16)
    cache = torch.zeros(2, 2, 128, 1, 128, device=q.device, dtype=q.dtype)
    cache[1, 1, 0].fill_(2)
    cache[1, 1, 1].fill_(6)
    ids = torch.zeros(1, 2, 1, device=q.device, dtype=torch.int32)
    table = torch.ones(1, 1, device=q.device, dtype=torch.int32)
    seq = torch.full((1,), 2, device=q.device, dtype=torch.int32)
    out = torch.full_like(q, float("nan"))
    args = (q, cache.unbind(1), ids, table)
    if decode:
        result = flaggems_vllm.minimax_m3_sparse_attn_decode(*args, seq, 1, 1.0, out, 2)
    else:
        cu = torch.tensor([0, 2], device=q.device, dtype=torch.int32)
        result = flaggems_vllm.minimax_m3_sparse_attn(
            *args, cu, seq, torch.zeros_like(seq), 2, 1, 1.0, out
        )
    assert result is None
    # Uniform attention over one then two visible tokens on physical page 1.
    expected = torch.tensor([2, 4], dtype=q.dtype)[:, None, None].expand(q.shape)
    gems_assert_equal(out.cpu(), expected)


@pytest.mark.parametrize(
    "decode",
    [
        pytest.param(False, marks=pytest.mark.minimax_m3_sparse_attn),
        pytest.param(True, marks=pytest.mark.minimax_m3_sparse_attn_decode),
    ],
)
def test_replay_reads_live_metadata(decode):
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Requires an Ascend NPU")
    q = torch.ones(1, 2, 128, device="npu", dtype=torch.bfloat16)
    cache = torch.zeros(2, 2, 128, 1, 128, device="npu", dtype=q.dtype)
    k, v = cache.unbind(1)
    idx = torch.zeros(1, 1, 1, device="npu", dtype=torch.int32)
    table = idx.view(1, 1).clone()
    seq = torch.ones(1, device="npu", dtype=torch.int32)
    prefix = torch.zeros_like(seq)
    cu = torch.arange(2, device="npu", dtype=torch.int32)
    out = torch.empty_like(q)

    def run():
        if decode:
            return flaggems_vllm.minimax_m3_sparse_attn_decode(
                q, (k, v), idx, table, seq, 1, 1.0, out, 1
            )
        return flaggems_vllm.minimax_m3_sparse_attn(
            q, (k, v), idx, table, cu, seq, prefix, 1, 1, 1.0, out
        )

    run()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run()
    q.fill_(2)
    table.fill_(1)
    seq.fill_(2)
    prefix.fill_(1)
    v[1, 0].fill_(2)
    v[1, 1].fill_(4)
    out.fill_(float("nan"))
    graph.replay()
    gems_assert_equal(out.cpu(), torch.full(q.shape, 3, dtype=q.dtype))
    idx.fill_(-1)
    out.fill_(float("nan"))
    graph.replay()
    gems_assert_equal(out.cpu(), torch.zeros(q.shape, dtype=q.dtype))
    idx.zero_()
    seq.zero_()
    out.fill_(float("nan"))
    graph.replay()
    gems_assert_equal(out.cpu(), torch.zeros(q.shape, dtype=q.dtype))


@pytest.mark.minimax_m3_sparse_attn
def test_empty_batch_clears_padded_rows():
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Requires an Ascend NPU")
    q = torch.ones(2, 1, 128, device="npu", dtype=torch.bfloat16)
    kv = torch.empty(0, 128, 1, 128, device=q.device, dtype=q.dtype)
    ids = torch.empty(1, 2, 0, device=q.device, dtype=torch.int32)
    lens = torch.empty(0, device=q.device, dtype=torch.int32)
    offsets = torch.zeros(1, device=q.device, dtype=torch.int32)
    out = torch.full_like(q, float("nan"))
    flaggems_vllm.minimax_m3_sparse_attn(
        q, (kv, kv), ids, lens.view(0, 1), offsets, lens, lens, 0, 1, 1.0, out
    )
    gems_assert_equal(out.cpu(), torch.zeros(q.shape, dtype=q.dtype))


@pytest.mark.parametrize(
    "decode",
    [
        pytest.param(False, marks=pytest.mark.minimax_m3_sparse_attn),
        pytest.param(True, marks=pytest.mark.minimax_m3_sparse_attn_decode),
    ],
)
def test_reject_alias_and_scales_before_write(decode):
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Requires an Ascend NPU")
    q = torch.ones(1, 1, 128, device="npu", dtype=torch.bfloat16)
    cache = torch.zeros(1, 2, 128, 1, 128, device=q.device, dtype=q.dtype)
    ids = torch.zeros(1, 1, 1, device=q.device, dtype=torch.int32)
    seq = torch.ones(1, device=q.device, dtype=torch.int32)
    args = (q, cache.unbind(1), ids, ids[0])

    def run(out, **kwargs):
        if decode:
            return flaggems_vllm.minimax_m3_sparse_attn_decode(
                *args, seq, 1, 1.0, out, 1, **kwargs
            )
        cu = torch.arange(2, device=q.device, dtype=torch.int32)
        return flaggems_vllm.minimax_m3_sparse_attn(
            *args, cu, seq, torch.zeros_like(seq), 1, 1, 1.0, out, **kwargs
        )

    with pytest.raises(ValueError, match="share storage"):
        run(q.view_as(q))
    with pytest.raises(ValueError, match="share storage"):
        run(cache[0, 1, :1])
    out = torch.full_like(q, 7)
    with pytest.raises(NotImplementedError, match="BF16 KV"):
        run(out, k_scale=seq.float())
    gems_assert_equal(out.cpu(), torch.full(q.shape, 7, dtype=q.dtype))
    gems_assert_equal(q.cpu(), torch.ones(q.shape, dtype=q.dtype))
    gems_assert_equal(cache.cpu(), torch.zeros(cache.shape, dtype=q.dtype))
