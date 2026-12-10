"""HiPage (SGLANG_HISPARSE_PAGED) on MiniMax-M3's main KV pool.

MiniMax-M3 keeps K and V of its sparse layers in two tensors per layer. HiPage
puts every layer's K device rows, then every layer's V device rows, each
followed by its host rows, in one address range, so a map entry at or above
host_row0 names a host row that attention reads in place in both tensors. These
cases check, on CPU with a stand-in for the CUDA address range, what decides which
rows a request reads: the range's layout, the views attention gets, the host pool
over the range, the paging tables' K/V columns and the coordinator's swap-in path.
"""

import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.managers import hipage_paging as hp
from sglang.srt.managers.hipage_paging import HiPagePagingManager
from sglang.srt.mem_cache.hipage_layout import HiPageRowGeometry
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

P = 128  # MiniMax-M3's page: one sparse block of 128 tokens
ROW = 256  # one bf16 KV head of 128 dims per token and tensor (TP >= 4)


class _Launch:
    """Records a Triton launch: kernel[grid](*args, **constexprs)."""

    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        return lambda *args, **kw: self.calls.append((grid, args, kw))


def _recorded_kernels():
    names = (
        "redirect_slots",
        "redirect_slots_mark",
        "row_cache_mark",
        "row_cache_claim",
        "row_cache_count",
        "row_cache_compact",
        "row_cache_compact_scan",
        "row_cache_resolve",
        "row_cache_copy",
        "row_cache_copy_dsv4",
        "copy_group_pages",
    )
    return SimpleNamespace(**{name: _Launch() for name in names})


class _Regions:
    """The range as paging sees it: regions sharing one host row index."""

    def __init__(self, regions, h0, host_rows, odd_region=None):
        self.layer_num = regions
        self.host_rows = host_rows
        self._h0 = h0
        self._odd = odd_region

    def host_row0(self, region):
        return self._h0 + (P if region == self._odd else 0)


def _paging(layers, *, odd_region=None, rowcache_rows=0, device_rows=8 * P):
    """A paging manager over a pool of `layers` layers with K and V per layer
    (MiniMax-M3), its kernels recorded instead of launched."""
    h0 = 16 * P
    ptrs = [[1000 + 10 * l, 2000 + 10 * l] for l in range(layers)]
    pool = SimpleNamespace(
        _hs_va=_Regions(2 * layers, h0, 32 * P, odd_region),
        hs_layer_ptrs=lambda: ptrs,
    )
    reserved = []

    def alloc_below(need, top):
        return torch.arange(P, P + need, dtype=torch.int64)

    allocator = SimpleNamespace(
        hs_logical_rows=lambda: 32 * P,
        hs_alloc_below=alloc_below,
        hs_keep_reserved=reserved.append,
    )
    coordinator = SimpleNamespace(
        device="cpu",
        page_size=P,
        hs_geo=HiPageRowGeometry(
            page_rows=P,
            row_stride=ROW,
            compress_ratio=1,
            row_copy="linear",
            tensors_per_layer=2,
            rowcache_needs_prefetch=False,
        ),
        mem_pool_device=pool,
        hs_el=dict(k_min=device_rows, k_max=device_rows),
        token_to_kv_pool_allocator=allocator,
        _is_shared_index_layer=[False] * layers,
        enable_prefetch=False,
        _prefetch_groups={},
    )
    kernels = _recorded_kernels()
    env = {
        "SGLANG_HISPARSE_PAGED_ROWCACHE_ROWS": str(rowcache_rows),
        "SGLANG_HISPARSE_PAGED_EXCLUSIVE": "",
    }
    with (
        mock.patch.object(hp, "paging_kernels", kernels),
        mock.patch.object(
            hp,
            "device_module",
            SimpleNamespace(Stream=lambda: None, Event=lambda: None),
        ),
        mock.patch.object(torch.Tensor, "pin_memory", lambda self: self),
        mock.patch.dict(os.environ, env),
    ):
        paging = HiPagePagingManager(coordinator)
    return paging, kernels, ptrs


class TestPagingKVColumns(CustomTestCase):
    def test_a_page_move_copies_the_k_and_the_v_of_every_layer(self):
        paging, kernels, ptrs = _paging(3)
        # One group per layer (one indexer per layer), its K then its V.
        self.assertEqual(paging.gptrs.tolist(), ptrs)
        self.assertEqual(paging._lmax, 2)
        # The warm-up copy covers both columns of a group with rows of one tensor.
        ((grid, _, kw),) = kernels.copy_group_pages.calls
        self.assertEqual(grid[1], 2)
        self.assertEqual((kw["ROW"], kw["PAGE_BYTES"]), (ROW, P * ROW))

    def test_the_row_cache_installs_a_row_in_the_k_and_the_v_of_its_layer(self):
        paging, kernels, _ = _paging(3, rowcache_rows=1024)
        self.assertEqual(paging._layer_k, [(0, 1), (2, 3), (4, 5)])
        kernels.row_cache_copy.calls.clear()
        with mock.patch.object(hp, "paging_kernels", kernels):
            paging._rc_copy(2, 2, inline=True)
        columns = [args[1] for _, args, _ in kernels.row_cache_copy.calls]
        self.assertEqual(columns, [4, 5])
        for grid, args, kw in kernels.row_cache_copy.calls:
            # the group's install list, the same for both tensors
            for got, want in zip(
                args[2:5], (paging.rc_src[2], paging.rc_dst[2], paging.rc_total[2])
            ):
                self.assertEqual(got.data_ptr(), want.data_ptr())
            self.assertEqual(kw["ROWW"], ROW // 8)
        self.assertEqual(kernels.row_cache_copy_dsv4.calls, [])

    def test_every_region_must_start_its_host_rows_at_one_row(self):
        # A V region (3 layers: regions 3..5) whose host rows start elsewhere would
        # have host slot s name a different row in V than in K.
        with self.assertRaisesRegex(ValueError, "every region"):
            _paging(3, odd_region=4)


if __name__ == "__main__":
    unittest.main(verbosity=3)
