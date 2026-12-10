from __future__ import annotations

from typing import NamedTuple

import pytest
import torch

from sglang.kernels.ops.kvcache.hisparse import (
    HiSparseSpecState,
    copy_cache_planned_mla,
    load_cache_to_device_buffer_spec_mla,
)
from sglang.srt.utils import is_npu, is_xpu
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=200, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or is_npu() or is_xpu(),
    reason="HiSparse speculative swap tests require a CUDA GPU.",
)

DEVICE = "cuda"
TOKEN_SCALE = 1_000_003


class _SwapState(NamedTuple):
    device_buffer_tokens: torch.Tensor
    device_buffer_locs: torch.Tensor
    host_cache_locs: torch.Tensor
    host_cache: torch.Tensor
    device_buffer: torch.Tensor
    swap_state: HiSparseSpecState


def _make_cache_index(num_reqs: int, hot_buffer_size: int) -> torch.Tensor:
    hash_size = 1 << (2 * hot_buffer_size - 1).bit_length()
    cache_index = torch.full(
        (num_reqs, 2, hash_size), -1, dtype=torch.int64, device=DEVICE
    )
    tokens = torch.arange(hot_buffer_size, dtype=torch.int64, device=DEVICE)
    hash_slots = ((tokens * 2654435761) & (hash_size - 1)).to(torch.long)
    packed_entries = (tokens << 32) | tokens
    cache_index[:, 0, hash_slots] = packed_entries
    return cache_index


def _make_state(
    *,
    num_reqs: int,
    hot_buffer_size: int,
    page_size: int,
    scratch_size: int,
    seq_len: int,
    item_words: int,
    metadata_occurrences: int,
) -> _SwapState:
    buffer_size = hot_buffer_size + page_size
    device_buffer_tokens = torch.full(
        (num_reqs, buffer_size), -1, dtype=torch.int32, device=DEVICE
    )
    device_buffer_tokens[:, :hot_buffer_size] = torch.arange(
        hot_buffer_size, dtype=torch.int32, device=DEVICE
    )

    physical_tokens_per_req = buffer_size + scratch_size
    request_bases = (
        torch.arange(num_reqs, dtype=torch.int32, device=DEVICE).view(-1, 1)
        * physical_tokens_per_req
    )
    device_buffer_locs = (
        request_bases
        + torch.arange(buffer_size, dtype=torch.int32, device=DEVICE).view(1, -1)
    ).contiguous()
    scratch_locs = (
        request_bases
        + buffer_size
        + torch.arange(scratch_size, dtype=torch.int32, device=DEVICE).view(1, -1)
    ).contiguous()

    host_cache_locs = torch.arange(seq_len, dtype=torch.int64, device=DEVICE)
    host_cache_locs = host_cache_locs.view(1, -1).repeat(num_reqs, 1).contiguous()
    host_cache = torch.empty((seq_len, item_words), dtype=torch.int64, pin_memory=True)
    host_cache.copy_(
        torch.arange(seq_len, dtype=torch.int64).view(-1, 1) * TOKEN_SCALE
        + torch.arange(item_words, dtype=torch.int64).view(1, -1)
    )

    device_buffer = torch.full(
        (num_reqs * physical_tokens_per_req, item_words),
        -1,
        dtype=torch.int64,
        device=DEVICE,
    )
    hot_locs = device_buffer_locs[:, :hot_buffer_size].to(torch.long)
    device_buffer[hot_locs] = host_cache[:hot_buffer_size].to(DEVICE)

    scratch_state = torch.full(
        (num_reqs + 1, max(4 * num_reqs, 5 * metadata_occurrences)),
        -1,
        dtype=torch.int32,
        device=DEVICE,
    )
    scratch_state[0].zero_()
    swap_state = HiSparseSpecState(
        cache_index=_make_cache_index(num_reqs, hot_buffer_size),
        cache_policy=torch.zeros(
            (num_reqs + 1, hot_buffer_size),
            dtype=torch.int32,
            device=DEVICE,
        ),
        scratch_locs=scratch_locs,
        scratch_state=scratch_state,
    )
    return _SwapState(
        device_buffer_tokens=device_buffer_tokens,
        device_buffer_locs=device_buffer_locs,
        host_cache_locs=host_cache_locs,
        host_cache=host_cache,
        device_buffer=device_buffer,
        swap_state=swap_state,
    )


def _run_swap(
    *,
    top_k_tokens: torch.Tensor,
    seq_lens: torch.Tensor,
    state: _SwapState,
    out: torch.Tensor | None = None,
    req_pool_indices: torch.Tensor | None = None,
    num_real_reqs: torch.Tensor | None = None,
    miss_src: torch.Tensor | None = None,
    miss_dst: torch.Tensor | None = None,
    miss_count: torch.Tensor | None = None,
) -> torch.Tensor:
    if out is None:
        out = torch.full_like(top_k_tokens, -1)
    else:
        out.fill_(-1)
    num_reqs = top_k_tokens.size(0)
    if req_pool_indices is None:
        req_pool_indices = torch.arange(num_reqs, dtype=torch.int64, device=DEVICE)
    if num_real_reqs is None:
        num_real_reqs = torch.tensor([num_reqs], dtype=torch.int32, device=DEVICE)
    load_cache_to_device_buffer_spec_mla(
        top_k_tokens=top_k_tokens,
        device_buffer_tokens=state.device_buffer_tokens,
        host_cache_locs=state.host_cache_locs,
        device_buffer_locs=state.device_buffer_locs,
        host_cache=state.host_cache,
        device_buffer=state.device_buffer,
        top_k_device_locs=out,
        req_pool_indices=req_pool_indices,
        seq_lens=seq_lens,
        state=state.swap_state,
        num_real_reqs=num_real_reqs,
        miss_src=miss_src,
        miss_dst=miss_dst,
        miss_count=miss_count,
    )
    return out


def _assert_output_matches_tokens(
    state: _SwapState, out: torch.Tensor, tokens: torch.Tensor
) -> None:
    actual = state.device_buffer[out.to(torch.long)]
    expected = tokens.to(torch.int64).unsqueeze(-1) * TOKEN_SCALE + torch.arange(
        state.device_buffer.size(-1), dtype=torch.int64, device=DEVICE
    )
    torch.testing.assert_close(actual, expected)


class TestHiSparseSpec(CustomTestCase):
    def test_fixed_width_device_commit_copy_supports_cuda_graph(self) -> None:
        from sglang.srt.mem_cache.hisparse_memory_pool import HiSparseDSATokenToKVPool

        pool = object.__new__(HiSparseDSATokenToKVPool)
        pool.bytes_per_token = 576
        pool.kv_buffer = [
            torch.arange(32 * 144, dtype=torch.int32, device=DEVICE).reshape(32, 144)
            + layer * 10000
            for layer in range(2)
        ]
        originals = [buf.clone() for buf in pool.kv_buffer]
        pool.data_ptrs = torch.tensor(
            [buf.data_ptr() for buf in pool.kv_buffer],
            dtype=torch.uint64,
            device=DEVICE,
        )
        pool.data_strides = torch.full_like(pool.data_ptrs, pool.bytes_per_token)
        # Verify slots and persistent destinations are disjoint; padding stays put.
        src = torch.tensor([26, 27, 28, 29], device=DEVICE)
        dst = torch.tensor([24, 27, 25, 29], device=DEVICE)

        pool.transfer_values_on_device(dst, src)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            pool.transfer_values_on_device(dst, src)
        for buf, original in zip(pool.kv_buffer, originals):
            buf.copy_(original)
        graph.replay()

        for buf, original in zip(pool.kv_buffer, originals):
            original[[24, 25]] = original[[26, 28]]
            torch.testing.assert_close(buf, original)

    def test_deduplicates_repeated_misses_and_copies_full_items(self) -> None:
        hot_size, page_size = 4096, 64
        num_steps, top_k, item_words = 4, 2048, 72
        total_occurrences = num_steps * top_k
        state = _make_state(
            num_reqs=1,
            hot_buffer_size=hot_size,
            page_size=page_size,
            scratch_size=hot_size,
            seq_len=16384,
            item_words=item_words,
            metadata_occurrences=total_occurrences,
        )

        miss_count = 196
        hits = torch.arange(top_k - miss_count, dtype=torch.int32, device=DEVICE)
        shared_misses = hot_size + torch.arange(
            miss_count, dtype=torch.int32, device=DEVICE
        )
        step = torch.cat((hits, shared_misses))
        top_k_tokens = step.view(1, 1, -1).repeat(1, num_steps, 1)
        seq_lens = torch.full((num_steps,), 16384, dtype=torch.int32, device=DEVICE)

        out = _run_swap(top_k_tokens=top_k_tokens, seq_lens=seq_lens, state=state)
        torch.cuda.synchronize()

        _assert_output_matches_tokens(state, out, top_k_tokens)
        self.assertEqual(int(state.swap_state.scratch_state[0, 0].item()), miss_count)
        repeated_miss_locs = out[0, :, -miss_count:]
        self.assertTrue(torch.all(repeated_miss_locs == repeated_miss_locs[0]).item())

    def test_copies_782_cross_step_unique_misses(self) -> None:
        hot_size, page_size = 4096, 64
        num_steps, top_k, item_words = 4, 2048, 72
        total_occurrences = num_steps * top_k
        state = _make_state(
            num_reqs=1,
            hot_buffer_size=hot_size,
            page_size=page_size,
            scratch_size=hot_size,
            seq_len=16384,
            item_words=item_words,
            metadata_occurrences=total_occurrences,
        )

        steps = []
        next_miss = hot_size
        for step_idx, miss_count in enumerate((196, 196, 195, 195)):
            hits = torch.roll(
                torch.arange(hot_size, dtype=torch.int32, device=DEVICE),
                step_idx * 137,
            )[: top_k - miss_count]
            misses = torch.arange(
                next_miss,
                next_miss + miss_count,
                dtype=torch.int32,
                device=DEVICE,
            )
            next_miss += miss_count
            steps.append(torch.cat((hits, misses)))
        top_k_tokens = torch.stack(steps).unsqueeze(0).contiguous()
        seq_lens = torch.full((num_steps,), 16384, dtype=torch.int32, device=DEVICE)
        out = _run_swap(
            top_k_tokens=top_k_tokens,
            seq_lens=seq_lens,
            state=state,
        )
        torch.cuda.synchronize()

        _assert_output_matches_tokens(state, out, top_k_tokens)
        self.assertEqual(int(state.swap_state.scratch_state[0, 0].item()), 782)

    def test_copies_cross_step_unique_misses_over_8192_occurrences(self) -> None:
        # Eight steps of top-2048 span a 16384-slot scratch-union table, so
        # hash positions need more than 13 bits.
        hot_size, page_size = 4096, 64
        num_steps, top_k, item_words = 8, 2048, 72
        total_occurrences = num_steps * top_k
        state = _make_state(
            num_reqs=1,
            hot_buffer_size=hot_size,
            page_size=page_size,
            scratch_size=hot_size,
            seq_len=32768,
            item_words=item_words,
            metadata_occurrences=total_occurrences,
        )

        steps = []
        next_miss = hot_size
        step_miss_count = 196
        for step_idx in range(num_steps):
            hits = torch.roll(
                torch.arange(hot_size, dtype=torch.int32, device=DEVICE),
                step_idx * 137,
            )[: top_k - step_miss_count]
            misses = torch.arange(
                next_miss,
                next_miss + step_miss_count,
                dtype=torch.int32,
                device=DEVICE,
            )
            next_miss += step_miss_count
            steps.append(torch.cat((hits, misses)))
        top_k_tokens = torch.stack(steps).unsqueeze(0).contiguous()
        seq_lens = torch.full((num_steps,), 32768, dtype=torch.int32, device=DEVICE)
        out = _run_swap(
            top_k_tokens=top_k_tokens,
            seq_lens=seq_lens,
            state=state,
        )
        torch.cuda.synchronize()

        _assert_output_matches_tokens(state, out, top_k_tokens)
        self.assertEqual(
            int(state.swap_state.scratch_state[0, 0].item()),
            num_steps * step_miss_count,
        )

    def test_records_union_plan_for_shared_layer_io(self) -> None:
        hot_size, page_size = 4096, 64
        num_steps, top_k, item_words = 4, 2048, 72
        total_occurrences = num_steps * top_k
        state = _make_state(
            num_reqs=1,
            hot_buffer_size=hot_size,
            page_size=page_size,
            scratch_size=hot_size,
            seq_len=16384,
            item_words=item_words,
            metadata_occurrences=total_occurrences,
        )

        steps = []
        next_miss = hot_size
        for step_idx, step_miss_count in enumerate((196, 196, 195, 195)):
            hits = torch.roll(
                torch.arange(hot_size, dtype=torch.int32, device=DEVICE),
                step_idx * 137,
            )[: top_k - step_miss_count]
            misses = torch.arange(
                next_miss,
                next_miss + step_miss_count,
                dtype=torch.int32,
                device=DEVICE,
            )
            next_miss += step_miss_count
            steps.append(torch.cat((hits, misses)))
        top_k_tokens = torch.stack(steps).unsqueeze(0).contiguous()
        seq_lens = torch.full((num_steps,), 16384, dtype=torch.int32, device=DEVICE)
        miss_src = torch.full(
            (1, total_occurrences), -1, dtype=torch.int64, device=DEVICE
        )
        miss_dst = torch.full(
            (1, total_occurrences), -1, dtype=torch.int32, device=DEVICE
        )
        miss_count = torch.full((1,), -1, dtype=torch.int32, device=DEVICE)

        _run_swap(
            top_k_tokens=top_k_tokens,
            seq_lens=seq_lens,
            state=state,
            miss_src=miss_src,
            miss_dst=miss_dst,
            miss_count=miss_count,
        )
        shared_layer_buffer = torch.full_like(state.device_buffer, -1)
        copy_cache_planned_mla(
            miss_src=miss_src,
            miss_dst=miss_dst,
            miss_count=miss_count,
            num_real_reqs=torch.ones(1, dtype=torch.int32, device=DEVICE),
            host_cache=state.host_cache,
            device_buffer=shared_layer_buffer,
            item_size_bytes=state.host_cache.stride(0)
            * state.host_cache.element_size(),
        )
        torch.cuda.synchronize()

        self.assertEqual(int(miss_count.item()), 782)
        count = int(miss_count.item())
        src = miss_src[0, :count].to(torch.long)
        dst = miss_dst[0, :count].to(torch.long)
        torch.testing.assert_close(
            shared_layer_buffer[dst], state.host_cache[src.cpu()].to(DEVICE)
        )
        torch.testing.assert_close(shared_layer_buffer[dst], state.device_buffer[dst])

    def test_padded_request_clears_stale_plan_count(self) -> None:
        hot_size, page_size = 4096, 64
        num_steps, top_k = 4, 2048
        total_occurrences = num_steps * top_k
        state = _make_state(
            num_reqs=2,
            hot_buffer_size=hot_size,
            page_size=page_size,
            scratch_size=hot_size,
            seq_len=8192,
            item_words=1,
            metadata_occurrences=total_occurrences,
        )
        top_k_tokens = torch.arange(top_k, dtype=torch.int32, device=DEVICE).view(
            1, 1, -1
        )
        top_k_tokens = top_k_tokens.repeat(2, num_steps, 1).contiguous()
        seq_lens = torch.full((2 * num_steps,), 8192, dtype=torch.int32, device=DEVICE)
        miss_src = torch.full(
            (2, total_occurrences), -1, dtype=torch.int64, device=DEVICE
        )
        miss_dst = torch.full(
            (2, total_occurrences), -1, dtype=torch.int32, device=DEVICE
        )
        miss_count = torch.full((2,), 123, dtype=torch.int32, device=DEVICE)

        _run_swap(
            top_k_tokens=top_k_tokens,
            seq_lens=seq_lens,
            state=state,
            num_real_reqs=torch.ones(1, dtype=torch.int32, device=DEVICE),
            miss_src=miss_src,
            miss_dst=miss_dst,
            miss_count=miss_count,
        )
        torch.cuda.synchronize()

        self.assertEqual(int(miss_count[1].item()), 0)

    def test_zero_length_request_keeps_its_cache_and_scratch(self) -> None:
        """A request whose KV is read where it is reaches the kernels with length zero
        in every step: nothing may be selected, copied or rotated for it, while the
        request next to it still resolves its misses."""
        hot_size, page_size = 4096, 64
        num_steps, top_k = 4, 2048
        state = _make_state(
            num_reqs=2,
            hot_buffer_size=hot_size,
            page_size=page_size,
            scratch_size=hot_size,
            seq_len=8192,
            item_words=1,
            metadata_occurrences=num_steps * top_k,
        )
        # Every step misses 196 tokens past the hot buffer.
        step = torch.arange(top_k, dtype=torch.int32, device=DEVICE) + hot_size - 1852
        top_k_tokens = step.view(1, 1, -1).repeat(2, num_steps, 1).contiguous()
        seq_lens = torch.full((2 * num_steps,), 8192, dtype=torch.int32, device=DEVICE)
        seq_lens[:num_steps] = 0
        tokens_before = state.device_buffer_tokens.clone()
        locs_before = state.device_buffer_locs.clone()
        scratch_before = state.swap_state.scratch_locs.clone()
        index_before = state.swap_state.cache_index.clone()
        physical_tokens_per_req = state.device_buffer.shape[0] // 2
        rows_before = state.device_buffer[:physical_tokens_per_req].clone()

        out = _run_swap(top_k_tokens=top_k_tokens, seq_lens=seq_lens, state=state)
        torch.cuda.synchronize()

        self.assertTrue(torch.all(out[0] == -1).item())
        torch.testing.assert_close(state.device_buffer_tokens[0], tokens_before[0])
        torch.testing.assert_close(state.device_buffer_locs[0], locs_before[0])
        torch.testing.assert_close(state.swap_state.scratch_locs[0], scratch_before[0])
        torch.testing.assert_close(state.swap_state.cache_index[0], index_before[0])
        torch.testing.assert_close(
            state.device_buffer[:physical_tokens_per_req], rows_before
        )
        _assert_output_matches_tokens(state, out[1], top_k_tokens[1])

    def test_resolves_all_speculative_extra_page_slots_without_host_io(self) -> None:
        hot_size, page_size = 4096, 64
        num_steps, top_k = 4, 2048
        total_occurrences = num_steps * top_k
        seq_len = 8192
        state = _make_state(
            num_reqs=1,
            hot_buffer_size=hot_size,
            page_size=page_size,
            scratch_size=hot_size,
            seq_len=seq_len,
            item_words=72,
            metadata_occurrences=total_occurrences,
        )

        draft_tokens = torch.arange(
            seq_len - num_steps, seq_len, dtype=torch.int32, device=DEVICE
        )
        extra_offsets = torch.tensor([0, 7, 31, 63], device=DEVICE)
        extra_locs = state.device_buffer_locs[0, hot_size + extra_offsets].to(
            torch.long
        )
        state.device_buffer_tokens[0, hot_size + extra_offsets] = draft_tokens
        state.device_buffer[extra_locs] = state.host_cache[
            draft_tokens.to(device="cpu", dtype=torch.long)
        ].to(DEVICE)
        state.host_cache_locs[0, draft_tokens.to(torch.long)] = -1

        hits = torch.arange(top_k - 1, dtype=torch.int32, device=DEVICE)
        top_k_tokens = torch.stack(
            [torch.cat((hits, draft_tokens[step : step + 1])) for step in range(4)]
        ).unsqueeze(0)
        seq_lens = draft_tokens + 1

        out = _run_swap(top_k_tokens=top_k_tokens, seq_lens=seq_lens, state=state)
        torch.cuda.synchronize()

        _assert_output_matches_tokens(state, out, top_k_tokens)
        torch.testing.assert_close(out[0, :, -1].to(torch.long), extra_locs)
        self.assertEqual(int(state.swap_state.scratch_state[0, 0].item()), 0)

    def test_full_union_overflow_preserves_all_8192_outputs(self) -> None:
        hot_size, page_size = 4096, 64
        num_steps, top_k = 4, 2048
        total_occurrences = num_steps * top_k
        state = _make_state(
            num_reqs=1,
            hot_buffer_size=hot_size,
            page_size=page_size,
            scratch_size=total_occurrences - hot_size,
            seq_len=16384,
            item_words=72,
            metadata_occurrences=total_occurrences,
        )
        top_k_tokens = (
            hot_size + torch.arange(total_occurrences, dtype=torch.int32, device=DEVICE)
        ).view(1, num_steps, top_k)
        seq_lens = torch.full((num_steps,), 16384, dtype=torch.int32, device=DEVICE)

        miss_src = torch.full(
            (1, total_occurrences), -1, dtype=torch.int64, device=DEVICE
        )
        miss_dst = torch.full(
            (1, total_occurrences), -1, dtype=torch.int32, device=DEVICE
        )
        miss_count = torch.full((1,), -1, dtype=torch.int32, device=DEVICE)
        out = _run_swap(
            top_k_tokens=top_k_tokens,
            seq_lens=seq_lens,
            state=state,
            miss_src=miss_src,
            miss_dst=miss_dst,
            miss_count=miss_count,
        )
        torch.cuda.synchronize()

        _assert_output_matches_tokens(state, out, top_k_tokens)
        self.assertEqual(torch.unique(out).numel(), total_occurrences)
        self.assertEqual(
            int(state.swap_state.scratch_state[0, 0].item()), total_occurrences
        )
        self.assertEqual(int(miss_count.item()), total_occurrences)
        self.assertTrue(miss_src.ge(0).all().item())
        self.assertTrue(miss_dst.ge(0).all().item())

    def test_packed_ring_supports_glm52_native_context_length(self) -> None:
        hot_size, page_size = 4096, 64
        num_steps, top_k = 4, 2048
        total_occurrences = num_steps * top_k
        seq_len = 1_048_648
        state = _make_state(
            num_reqs=1,
            hot_buffer_size=hot_size,
            page_size=page_size,
            scratch_size=hot_size,
            seq_len=seq_len,
            item_words=1,
            metadata_occurrences=total_occurrences,
        )
        top_k_tokens = torch.arange(top_k, dtype=torch.int32, device=DEVICE).view(
            1, 1, -1
        )
        top_k_tokens = top_k_tokens.repeat(1, num_steps, 1)
        high_token = seq_len - 1
        top_k_tokens[:, :, -1] = high_token
        seq_lens = torch.full((num_steps,), seq_len, dtype=torch.int32, device=DEVICE)

        out = _run_swap(top_k_tokens=top_k_tokens, seq_lens=seq_lens, state=state)
        torch.cuda.synchronize()

        _assert_output_matches_tokens(state, out, top_k_tokens)
        self.assertTrue(out.ge(0).all().item())

        # The first call admits the high token into the packed hash. The
        # second call must resolve it as a hot hit rather than truncating the
        # packed int64 entry and repeating Host-to-GPU IO.
        out = _run_swap(top_k_tokens=top_k_tokens, seq_lens=seq_lens, state=state)
        torch.cuda.synchronize()
        _assert_output_matches_tokens(state, out, top_k_tokens)
        self.assertEqual(int(state.swap_state.scratch_state[0, 0].item()), 0)

    def test_cuda_graph_replay_preserves_valid_locations(self) -> None:
        hot_size, page_size = 4096, 64
        num_steps, top_k = 4, 2048
        total_occurrences = num_steps * top_k
        state = _make_state(
            num_reqs=1,
            hot_buffer_size=hot_size,
            page_size=page_size,
            scratch_size=hot_size,
            seq_len=65536,
            item_words=72,
            metadata_occurrences=total_occurrences,
        )
        top_k_tokens = torch.arange(top_k, dtype=torch.int32, device=DEVICE).repeat(
            num_steps, 1
        )
        for step, miss_count in enumerate((164, 102, 61, 20)):
            top_k_tokens[step, -miss_count:] = torch.arange(
                8192 + step * top_k,
                8192 + step * top_k + miss_count,
                dtype=torch.int32,
                device=DEVICE,
            )
        top_k_tokens = top_k_tokens.unsqueeze(0).contiguous()
        seq_lens = torch.tensor(
            [65533, 65534, 65535, 65536], dtype=torch.int32, device=DEVICE
        )

        _run_swap(top_k_tokens=top_k_tokens, seq_lens=seq_lens, state=state)
        torch.cuda.synchronize()
        graph_out = torch.full_like(top_k_tokens, -1)
        req_pool_indices = torch.arange(1, dtype=torch.int64, device=DEVICE)
        num_real_reqs = torch.tensor([1], dtype=torch.int32, device=DEVICE)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _run_swap(
                top_k_tokens=top_k_tokens,
                seq_lens=seq_lens,
                state=state,
                out=graph_out,
                req_pool_indices=req_pool_indices,
                num_real_reqs=num_real_reqs,
            )

        for _ in range(4):
            graph.replay()
        torch.cuda.synchronize()

        _assert_output_matches_tokens(state, graph_out, top_k_tokens)
        self.assertTrue(graph_out.ge(0).all().item())


@pytest.mark.parametrize("item_bytes", [656, 1152])
@pytest.mark.parametrize("use_graph", [False, True])
def test_shared_hicache_union_deduplicates_and_preserves_resident_kv(
    item_bytes, use_graph
):
    state = _make_state(
        num_reqs=3,
        hot_buffer_size=4096,
        page_size=1,
        scratch_size=4096,
        seq_len=20000,
        item_words=item_bytes // 8,
        metadata_occurrences=8192,
    )
    storage = torch.empty(
        (20000, 3, item_bytes // 8), dtype=state.host_cache.dtype, pin_memory=True
    )
    host = storage[:, 1]
    host.copy_(state.host_cache)
    device = torch.cat(
        (
            state.device_buffer,
            torch.zeros(
                (12, item_bytes // 8), dtype=state.device_buffer.dtype, device=DEVICE
            ),
        )
    )
    device_locs = torch.full((3, 20000), -1, dtype=torch.int32, device=DEVICE)
    for rid in range(3):
        loc = state.device_buffer.shape[0] + rid
        device_locs[rid, 7] = loc
        device[loc] = host[7].to(DEVICE)
    reqs = torch.tensor([2, 0, 1], dtype=torch.int64, device=DEVICE)
    real = torch.zeros(1, dtype=torch.int32, device=DEVICE)
    binding = torch.zeros(2, dtype=torch.int64, device=DEVICE)
    picks = torch.arange(8192, 10240, dtype=torch.int32, device=DEVICE).repeat(3, 4, 1)
    lengths = torch.tensor(
        [12000, 20000, 20000, 20000] * 3, dtype=torch.int32, device=DEVICE
    )
    output = torch.full_like(picks, -1)
    miss_src = torch.empty((3, 8192), dtype=torch.int64, device=DEVICE)
    miss_dst = torch.empty((3, 8192), dtype=torch.int32, device=DEVICE)
    miss_count = torch.zeros(3, dtype=torch.int32, device=DEVICE)

    def run(topk=picks, seq_lens=lengths, out=output):
        load_cache_to_device_buffer_spec_mla(
            top_k_tokens=topk,
            device_buffer_tokens=state.device_buffer_tokens,
            host_cache_locs=state.host_cache_locs,
            device_buffer_locs=state.device_buffer_locs,
            host_cache=None,
            device_buffer=device,
            top_k_device_locs=out,
            req_pool_indices=reqs,
            seq_lens=seq_lens,
            state=state.swap_state,
            num_real_reqs=real,
            device_locs=device_locs,
            host_binding=binding,
            miss_src=miss_src,
            miss_dst=miss_dst,
            miss_count=miss_count,
        )

    run()
    graph = None
    if use_graph:
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            run()
    binding.copy_(
        torch.tensor(
            [host.data_ptr(), host.stride(0) * host.element_size()],
            dtype=torch.int64,
            device=DEVICE,
        )
    )
    real.fill_(2)
    padded_before = state.device_buffer_tokens[1].clone()
    for overflow in (False, True):
        if overflow:
            picks.copy_(
                torch.arange(8192, 16384, dtype=torch.int32, device=DEVICE)
                .view(1, 4, 2048)
                .expand(3, -1, -1)
            )
            reqs[:2] = reqs[:2].flip(0)
        picks[:, :, 0] = 7
        picks[:, 0, -1] = 15000
        picks[:, 1, -1] = 15000
        hot_before = state.device_buffer_tokens[:, :4096].cpu().tolist()
        expected_misses = []
        for batch, rid in enumerate(reqs[:2].tolist()):
            selected = {
                token
                for step, row in enumerate(picks[batch].cpu().tolist())
                for token in row
                if 0 <= token < int(lengths[batch * 4 + step]) and token != 7
            }
            expected_misses.append(len(selected - set(hot_before[rid])))
        graph.replay() if graph is not None else run()
        torch.cuda.synchronize()
        assert miss_count[:2].tolist() == expected_misses
        assert output[0, 0, -1].item() == -1
        assert torch.all(output[2] == -1)
        torch.testing.assert_close(state.device_buffer_tokens[1], padded_before)
        for batch in range(2):
            seen = {}
            for step in range(4):
                tokens = picks[batch, step].long()
                valid = tokens < lengths[batch * 4 + step]
                locs = output[batch, step][valid].long()
                torch.testing.assert_close(
                    device[locs].cpu(), host[tokens[valid].cpu()]
                )
                for token, loc in zip(tokens[valid].tolist(), locs.tolist()):
                    assert seen.setdefault(token, loc) == loc
    for iteration, steps in enumerate((1, 4, 1, 2, 3, 4)):
        selected = (
            (
                (
                    torch.arange(steps * 2048, dtype=torch.int32, device=DEVICE)
                    + iteration * 3072
                )
                % 20000
            )
            .view(1, steps, 2048)
            .repeat(3, 1, 1)
        )
        selected_lens = lengths.view(3, 4)[:, :steps].flatten().contiguous()
        selected_output = torch.full_like(selected, -1)
        run(selected, selected_lens, selected_output)
        torch.cuda.synchronize()
        for batch in range(2):
            valid = selected[batch] < selected_lens.view(3, steps)[batch, :, None]
            torch.testing.assert_close(
                device[selected_output[batch][valid].long()].cpu(),
                host[selected[batch][valid].long().cpu()],
            )


# DeepSeek-V4 ratio-4 rows (is_dsv4_layout): host and device buffers are pages of 64
# rows, 37440 bytes each: the 64 rows' 576 value bytes, then their 8 scale bytes,
# then 64 padding bytes. A row is addressed by its slot; only its 584 bytes move.
DSV4_PAGE_ROWS = 64
DSV4_PAGE_BYTES = 37440
DSV4_VALUE_BYTES = 576
DSV4_SCALE_BYTES = 8
DSV4_ROW_BYTES = DSV4_VALUE_BYTES + DSV4_SCALE_BYTES
DSV4_PAD = 0xEE


def _dsv4_row_offsets(rows: torch.Tensor) -> torch.Tensor:
    """Byte offsets [len(rows), 584] of rows in a flat page-padded buffer."""
    rows = rows.to(torch.int64).view(-1, 1)
    base = (rows // DSV4_PAGE_ROWS) * DSV4_PAGE_BYTES
    slot = rows % DSV4_PAGE_ROWS
    arange = torch.arange(DSV4_ROW_BYTES, dtype=torch.int64, device=rows.device)
    value = base + slot * DSV4_VALUE_BYTES + arange[:DSV4_VALUE_BYTES]
    scale = (
        base
        + DSV4_PAGE_ROWS * DSV4_VALUE_BYTES
        + slot * DSV4_SCALE_BYTES
        + arange[:DSV4_SCALE_BYTES]
    )
    return torch.cat((value, scale), dim=1)


def _dsv4_pattern(rows: torch.Tensor, salt: int = 0) -> torch.Tensor:
    """The bytes of host row r: distinct per row and byte position."""
    rows = rows.to(torch.int64).view(-1, 1)
    arange = torch.arange(DSV4_ROW_BYTES, dtype=torch.int64, device=rows.device)
    return ((rows * 131 + arange * 7 + 3 + salt) % 251).to(torch.uint8)


def _dsv4_read(buffer: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    offsets = _dsv4_row_offsets(rows.to(buffer.device))
    return buffer.view(-1)[offsets.flatten()].view(-1, DSV4_ROW_BYTES)


def _dsv4_write(buffer: torch.Tensor, rows: torch.Tensor, data: torch.Tensor) -> None:
    offsets = _dsv4_row_offsets(rows.to(buffer.device))
    buffer.view(-1)[offsets.flatten()] = data.to(buffer.device).flatten()


def _make_dsv4_state(
    *,
    num_reqs: int,
    hot_buffer_size: int,
    scratch_size: int,
    seq_len: int,
    metadata_occurrences: int,
) -> _SwapState:
    """The swap's state over page-padded V4 buffers. Request r's buffer (hot rows,
    then the 64-slot extra page) and scratch are one run of device slots after the
    sink page; host row t holds row position t."""
    buffer_size = hot_buffer_size + DSV4_PAGE_ROWS
    per_req = buffer_size + scratch_size
    request_bases = (
        DSV4_PAGE_ROWS
        + torch.arange(num_reqs, dtype=torch.int32, device=DEVICE).view(-1, 1) * per_req
    )
    device_buffer_tokens = torch.full(
        (num_reqs, buffer_size), -1, dtype=torch.int32, device=DEVICE
    )
    device_buffer_tokens[:, :hot_buffer_size] = torch.arange(
        hot_buffer_size, dtype=torch.int32, device=DEVICE
    )
    device_buffer_locs = (
        request_bases
        + torch.arange(buffer_size, dtype=torch.int32, device=DEVICE).view(1, -1)
    ).contiguous()
    scratch_locs = (
        request_bases
        + buffer_size
        + torch.arange(scratch_size, dtype=torch.int32, device=DEVICE).view(1, -1)
    ).contiguous()
    device_pages = -(-(DSV4_PAGE_ROWS + num_reqs * per_req) // DSV4_PAGE_ROWS)
    device_buffer = torch.full(
        (device_pages, DSV4_PAGE_BYTES), DSV4_PAD, dtype=torch.uint8, device=DEVICE
    )
    host_pages = -(-seq_len // DSV4_PAGE_ROWS)
    host_rows = torch.arange(seq_len, dtype=torch.int64)
    host_cache = torch.full(
        (host_pages, DSV4_PAGE_BYTES), 0x55, dtype=torch.uint8
    ).pin_memory()
    _dsv4_write(host_cache, host_rows, _dsv4_pattern(host_rows))
    host_cache_locs = (
        torch.arange(seq_len, dtype=torch.int64, device=DEVICE)
        .view(1, -1)
        .repeat(num_reqs, 1)
        .contiguous()
    )
    hot_rows = torch.arange(hot_buffer_size, dtype=torch.int64)
    for req in range(num_reqs):
        _dsv4_write(
            device_buffer,
            device_buffer_locs[req, :hot_buffer_size],
            _dsv4_pattern(hot_rows),
        )
    scratch_state = torch.full(
        (num_reqs + 1, max(4 * num_reqs, 5 * metadata_occurrences)),
        -1,
        dtype=torch.int32,
        device=DEVICE,
    )
    scratch_state[0].zero_()
    swap_state = HiSparseSpecState(
        cache_index=_make_cache_index(num_reqs, hot_buffer_size),
        cache_policy=torch.zeros(
            (num_reqs + 1, hot_buffer_size), dtype=torch.int32, device=DEVICE
        ),
        scratch_locs=scratch_locs,
        scratch_state=scratch_state,
    )
    return _SwapState(
        device_buffer_tokens=device_buffer_tokens,
        device_buffer_locs=device_buffer_locs,
        host_cache_locs=host_cache_locs,
        host_cache=host_cache,
        device_buffer=device_buffer,
        swap_state=swap_state,
    )


def _run_dsv4_swap(
    *,
    top_k_tokens,
    seq_lens,
    state,
    out=None,
    req_pool_indices=None,
    num_real_reqs=None,
    **plan,
):
    if out is None:
        out = torch.full_like(top_k_tokens, -1)
    num_reqs = top_k_tokens.size(0)
    if req_pool_indices is None:
        req_pool_indices = torch.arange(num_reqs, dtype=torch.int64, device=DEVICE)
    if num_real_reqs is None:
        num_real_reqs = torch.tensor([num_reqs], dtype=torch.int32, device=DEVICE)
    load_cache_to_device_buffer_spec_mla(
        top_k_tokens=top_k_tokens,
        device_buffer_tokens=state.device_buffer_tokens,
        host_cache_locs=state.host_cache_locs,
        device_buffer_locs=state.device_buffer_locs,
        host_cache=state.host_cache,
        device_buffer=state.device_buffer,
        top_k_device_locs=out,
        req_pool_indices=req_pool_indices,
        seq_lens=seq_lens,
        state=state.swap_state,
        num_real_reqs=num_real_reqs,
        is_dsv4_layout=True,
        **plan,
    )
    return out


def _assert_dsv4_rows(
    state: _SwapState, out: torch.Tensor, tokens: torch.Tensor, seq_lens: torch.Tensor
) -> None:
    """Every selected position reads the bytes of its host row; the padding of
    every device page is untouched."""
    num_reqs, num_steps, _ = tokens.shape
    lengths = seq_lens.view(num_reqs, num_steps, 1)
    valid = (tokens >= 0) & (tokens < lengths)
    assert torch.all(out[valid] >= 0).item()
    assert torch.all(out[~valid] == -1).item()
    torch.testing.assert_close(
        _dsv4_read(state.device_buffer, out[valid]),
        _dsv4_pattern(tokens[valid]),
    )
    assert torch.all(
        state.device_buffer[:, DSV4_PAGE_ROWS * DSV4_ROW_BYTES :] == DSV4_PAD
    ).item()


def _dsv4_round(num_steps, top_k, hot, round_idx, seq_len, generator):
    """One verify round: a hit core from the hot buffer, misses shared by every
    step, and misses of each step's own."""
    shared_misses = top_k // 8
    own_misses = top_k // 16
    core = top_k - shared_misses - own_misses
    hits = torch.randperm(hot, generator=generator)[:core]
    shared = (
        hot + torch.randperm(seq_len - hot - 4096, generator=generator)[:shared_misses]
    )
    steps = []
    for step in range(num_steps):
        own = (
            seq_len
            - 4096
            + (round_idx * num_steps + step) * own_misses
            + torch.arange(own_misses)
        ) % (seq_len - hot) + hot
        steps.append(torch.cat((hits, shared, own)))
    return torch.stack(steps).to(torch.int32).unsqueeze(0).to(DEVICE).contiguous()


@pytest.mark.parametrize("num_steps", [2, 3, 4, 8])
@pytest.mark.parametrize("hot", [1024, 4096])
def test_dsv4_rows_swap_byte_exact_at_top_k_512(num_steps, hot):
    """DeepSeek-V4-Flash selects 512 rows. Several rounds on one request (the commit
    kernel rotates rows between the hot buffer and the scratch): every selected
    position reads its host row's 576 value and 8 scale bytes, a position selected
    by several steps is copied once, and no page padding is written."""
    top_k, seq_len = 512, 4 * hot + 8192
    scratch = min(num_steps * top_k, max(1024, num_steps * top_k - hot))
    state = _make_dsv4_state(
        num_reqs=1,
        hot_buffer_size=hot,
        scratch_size=scratch,
        seq_len=seq_len,
        metadata_occurrences=num_steps * top_k,
    )
    generator = torch.Generator().manual_seed(num_steps * 100 + hot)
    seq_lens = torch.full((num_steps,), seq_len, dtype=torch.int32, device=DEVICE)
    for round_idx in range(4):
        tokens = _dsv4_round(num_steps, top_k, hot, round_idx, seq_len, generator)
        out = _run_dsv4_swap(top_k_tokens=tokens, seq_lens=seq_lens, state=state)
        torch.cuda.synchronize()
        _assert_dsv4_rows(state, out, tokens, seq_lens)
        assert int(out[0].unique().numel()) == int(tokens[0].unique().numel())


def test_dsv4_every_occurrence_a_distinct_miss_at_eight_steps():
    """Eight steps of 512 distinct rows, none hot: hot buffer plus scratch (1024 +
    3072, the manager's sizing) hold exactly the round."""
    num_steps, top_k, hot = 8, 512, 1024
    state = _make_dsv4_state(
        num_reqs=1,
        hot_buffer_size=hot,
        scratch_size=num_steps * top_k - hot,
        seq_len=8192,
        metadata_occurrences=num_steps * top_k,
    )
    tokens = (
        hot
        + torch.arange(num_steps * top_k, dtype=torch.int32, device=DEVICE).view(
            1, num_steps, top_k
        )
    ).contiguous()
    seq_lens = torch.full((num_steps,), 8192, dtype=torch.int32, device=DEVICE)
    out = _run_dsv4_swap(top_k_tokens=tokens, seq_lens=seq_lens, state=state)
    torch.cuda.synchronize()
    _assert_dsv4_rows(state, out, tokens, seq_lens)
    assert int(state.swap_state.scratch_state[0, 0].item()) == num_steps * top_k
    assert int(out.unique().numel()) == num_steps * top_k


def test_dsv4_extra_page_rows_are_read_in_place():
    """A verify round of a request longer than its hot buffer: the newest committed
    row sits in extra column dbs and each step's closed row in column dbs + 1 + j,
    on device only (no host row). They are read where they are, not from host,
    and an extra column marked empty (-1) is never matched."""
    num_steps, top_k, hot = 4, 512, 1024
    seq_len = 6000  # rows committed before the round
    state = _make_dsv4_state(
        num_reqs=1,
        hot_buffer_size=hot,
        scratch_size=1024,
        seq_len=seq_len + num_steps,
        metadata_occurrences=num_steps * top_k,
    )
    # Rows at or past the round's start are not on host.
    state.host_cache_locs[0, seq_len:] = -1
    newest = seq_len - 1
    state.device_buffer_tokens[0, hot] = newest
    # Steps 1 and 3 close rows seq_len and seq_len + 1; steps 0 and 2 close none.
    closed = {1: seq_len, 3: seq_len + 1}
    for j in range(num_steps):
        state.device_buffer_tokens[0, hot + 1 + j] = closed.get(j, -1)
    extra = torch.tensor([hot] + [hot + 1 + j for j in closed], device=DEVICE)
    extra_rows = torch.tensor([newest] + list(closed.values()), dtype=torch.int64)
    _dsv4_write(
        state.device_buffer,
        state.device_buffer_locs[0, extra],
        _dsv4_pattern(extra_rows, salt=17),  # device-only bytes
    )
    # Step j sees rows below seq_len (+1 after step 1, +2 after step 3).
    lengths = [seq_len, seq_len + 1, seq_len + 1, seq_len + 2]
    seq_lens = torch.tensor(lengths, dtype=torch.int32, device=DEVICE)
    base = torch.arange(top_k - 3, dtype=torch.int32) * 7 % seq_len
    tokens = torch.stack(
        [
            torch.cat(
                (
                    base,
                    torch.tensor([newest, seq_len, seq_len + 1], dtype=torch.int32),
                )
            )
            for _ in range(num_steps)
        ]
    )
    tokens = tokens.unsqueeze(0).to(DEVICE).contiguous()
    out = _run_dsv4_swap(top_k_tokens=tokens, seq_lens=seq_lens, state=state)
    torch.cuda.synchronize()
    for j in range(num_steps):
        assert int(out[0, j, -3]) == int(state.device_buffer_locs[0, hot])
        if lengths[j] > seq_len:
            assert int(out[0, j, -2]) == int(state.device_buffer_locs[0, hot + 2])
        else:
            assert int(out[0, j, -2]) == -1
        if lengths[j] > seq_len + 1:
            assert int(out[0, j, -1]) == int(state.device_buffer_locs[0, hot + 4])
        else:
            assert int(out[0, j, -1]) == -1
    in_place = out[0, :, -3:]
    in_place_rows = tokens[0, :, -3:]
    keep = in_place >= 0
    torch.testing.assert_close(
        _dsv4_read(state.device_buffer, in_place[keep]),
        _dsv4_pattern(in_place_rows[keep], salt=17),
    )
    torch.testing.assert_close(
        _dsv4_read(state.device_buffer, out[0, :, :-3]),
        _dsv4_pattern(tokens[0, :, :-3]),
    )


def test_dsv4_zero_length_request_keeps_its_rows_and_scratch():
    """A request with length zero in every step (resident under paging) selects,
    copies and rotates nothing, next to one that swaps."""
    num_steps, top_k, hot = 4, 512, 1024
    state = _make_dsv4_state(
        num_reqs=2,
        hot_buffer_size=hot,
        scratch_size=1024,
        seq_len=8192,
        metadata_occurrences=num_steps * top_k,
    )
    tokens = (
        ((torch.arange(top_k, dtype=torch.int32, device=DEVICE) * 13 + 600) % 8192)
        .view(1, 1, -1)
        .repeat(2, num_steps, 1)
        .contiguous()
    )
    seq_lens = torch.full((2 * num_steps,), 8192, dtype=torch.int32, device=DEVICE)
    seq_lens[:num_steps] = 0
    buffer_before = state.device_buffer.clone()
    tokens_before = state.device_buffer_tokens[0].clone()
    scratch_before = state.swap_state.scratch_locs[0].clone()
    out = _run_dsv4_swap(top_k_tokens=tokens, seq_lens=seq_lens, state=state)
    torch.cuda.synchronize()
    assert torch.all(out[0] == -1).item()
    torch.testing.assert_close(state.device_buffer_tokens[0], tokens_before)
    torch.testing.assert_close(state.swap_state.scratch_locs[0], scratch_before)
    rows0 = torch.cat((state.device_buffer_locs[0], state.swap_state.scratch_locs[0]))
    torch.testing.assert_close(
        _dsv4_read(state.device_buffer, rows0), _dsv4_read(buffer_before, rows0)
    )
    _assert_dsv4_rows(state, out[1:], tokens[1:], seq_lens[num_steps:])


def test_dsv4_cuda_graph_replay_and_recorded_plan():
    """Captured in a CUDA graph, replays resolve the same rows; the recorded miss
    plan replays into a shared-index layer's page-padded buffer."""
    num_steps, top_k, hot = 4, 512, 1024
    state = _make_dsv4_state(
        num_reqs=1,
        hot_buffer_size=hot,
        scratch_size=1024,
        seq_len=16384,
        metadata_occurrences=num_steps * top_k,
    )
    generator = torch.Generator().manual_seed(5)
    tokens = _dsv4_round(num_steps, top_k, hot, 0, 16384, generator)
    seq_lens = torch.full((num_steps,), 16384, dtype=torch.int32, device=DEVICE)
    plan = dict(
        miss_src=torch.full(
            (1, num_steps * top_k), -1, dtype=torch.int64, device=DEVICE
        ),
        miss_dst=torch.full(
            (1, num_steps * top_k), -1, dtype=torch.int32, device=DEVICE
        ),
        miss_count=torch.full((1,), -1, dtype=torch.int32, device=DEVICE),
    )
    out = _run_dsv4_swap(top_k_tokens=tokens, seq_lens=seq_lens, state=state, **plan)
    torch.cuda.synchronize()
    _assert_dsv4_rows(state, out, tokens, seq_lens)
    count = int(plan["miss_count"].item())
    assert count == int(tokens[0][tokens[0] >= hot].unique().numel())
    shared = torch.full_like(state.device_buffer, DSV4_PAD)
    copy_cache_planned_mla(
        **plan,
        num_real_reqs=torch.ones(1, dtype=torch.int32, device=DEVICE),
        host_cache=state.host_cache,
        device_buffer=shared,
        item_size_bytes=DSV4_PAGE_BYTES,
        is_dsv4_layout=True,
    )
    torch.cuda.synchronize()
    dst = plan["miss_dst"][0, :count]
    torch.testing.assert_close(
        _dsv4_read(shared, dst), _dsv4_pattern(plan["miss_src"][0, :count])
    )

    graph_out = torch.full_like(tokens, -1)
    req_pool_indices = torch.zeros(1, dtype=torch.int64, device=DEVICE)
    num_real_reqs = torch.ones(1, dtype=torch.int32, device=DEVICE)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run_dsv4_swap(
            top_k_tokens=tokens,
            seq_lens=seq_lens,
            state=state,
            out=graph_out,
            req_pool_indices=req_pool_indices,
            num_real_reqs=num_real_reqs,
        )
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    _assert_dsv4_rows(state, graph_out, tokens, seq_lens)


def test_dsv4_row_copies_skip_masked_entries():
    """transfer_cache_dsv4_mla, and the ratio-4 pool's device copy (the speculative
    commit) on it, move a row's 584 bytes in every layer and skip an entry whose
    source or destination is negative."""
    from sglang.kernels.ops.kvcache.hisparse import transfer_cache_dsv4_mla
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import HiSparseC4DevicePool

    pool = object.__new__(HiSparseC4DevicePool)
    pool.kv_buffer = [
        torch.full((4, DSV4_PAGE_BYTES), DSV4_PAD, dtype=torch.uint8, device=DEVICE)
        for _ in range(3)
    ]
    for layer, buf in enumerate(pool.kv_buffer):
        rows = torch.arange(4 * DSV4_PAGE_ROWS)
        _dsv4_write(buf, rows, _dsv4_pattern(rows, salt=layer))
    pool.data_ptrs = torch.tensor(
        [b.data_ptr() for b in pool.kv_buffer], dtype=torch.uint64, device=DEVICE
    )
    before = [b.clone() for b in pool.kv_buffer]
    src = torch.tensor([70, 71, 72, 130], device=DEVICE)
    dst = torch.tensor([5, -1, 200, -1], device=DEVICE)
    pool.transfer_values_on_device(dst_indices=dst, src_indices=src)
    transfer_cache_dsv4_mla(
        src_ptrs=pool.data_ptrs,
        dst_ptrs=pool.data_ptrs,
        src_indices=torch.tensor([-1, 140], dtype=torch.int64, device=DEVICE),
        dst_indices=torch.tensor([9, 141], dtype=torch.int64, device=DEVICE),
    )
    torch.cuda.synchronize()
    for layer, (buf, old) in enumerate(zip(pool.kv_buffer, before)):
        expected = old.clone()
        for s, d in ((70, 5), (72, 200), (140, 141)):
            _dsv4_write(
                expected,
                torch.tensor([d]),
                _dsv4_pattern(torch.tensor([s]), salt=layer),
            )
        torch.testing.assert_close(buf, expected)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
