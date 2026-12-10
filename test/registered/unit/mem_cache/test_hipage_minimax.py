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
from sglang.srt.mem_cache.memory_pool import MiniMaxSparseKVPool
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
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


SIZE = 8 * P  # device tokens of the main pool
RATIO = 2  # host_to_device_ratio: the logical pool is twice the device pool
DENSE, SPARSE = [0], [1, 2, 3, 4, 5]  # model layers: one dense, then the sparse ones


class _FakeFamily:
    """CPU stand-in for ElasticFamily: the same row arithmetic over a host tensor."""

    G = 4096  # allocation granularity

    def __init__(
        self,
        device,
        layers,
        max_bytes,
        perm_bytes,
        name,
        host_rows=0,
        item=0,
        page=0,
        peer_writable=False,
    ):
        up = lambda x, a: -(-x // a) * a
        self.layers, self.item, self.page = layers, item, page
        self.cap = up(max_bytes, self.G)
        self.perm = self.mapped = up(perm_bytes, self.G)
        self.h0 = up(-(-self.cap // item), page)
        self.host_off = self.h0 * item
        self.host_rows = host_rows
        self.stride = self.host_off + host_rows * item
        self.mem = torch.zeros(max(1, layers), self.stride, dtype=torch.uint8)

    @property
    def layer_num(self):
        return self.layers

    def view(self, layer, nbytes):
        return self.mem[layer, :nbytes]

    def host_row0(self, layer):
        return self.h0

    def unified_view(self, layer):
        return self.mem[layer, : (self.h0 + self.host_rows) * self.item]

    def host_region(self):
        return self.mem[:, self.host_off : self.host_off + self.host_rows * self.item]


def _fake_elastic_module():
    module = types.ModuleType("sglang.srt.mem_cache.hipage_elastic")
    module.ElasticFamily = _FakeFamily
    return module


def _minimax_pool(paged=True, dtype=torch.bfloat16, sparse=SPARSE):
    with mock.patch.dict(os.environ, {"SGLANG_HISPARSE_PAGED": "1" if paged else ""}):
        return MiniMaxSparseKVPool(
            size=SIZE,
            page_size=P,
            dtype=dtype,
            head_num=1,
            head_dim=128,
            idx_head_dim=128,
            dense_layer_ids=DENSE,
            sparse_layer_ids=sparse,
            device="cpu",
            disable_value_sparse_layer_ids=sparse,
            enable_memory_saver=False,
            start_layer=0,
            end_layer=6,
            enable_hisparse=True,
            host_to_device_ratio=RATIO,
        )


class _PoolCase(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        patcher = mock.patch.dict(
            sys.modules,
            {"sglang.srt.mem_cache.hipage_elastic": _fake_elastic_module()},
        )
        patcher.start()
        self.addCleanup(patcher.stop)


class TestPagedMiniMaxPool(_PoolCase):
    def test_k_and_v_regions_share_one_host_row_index(self):
        main = _minimax_pool().main_pool
        fam = main._hs_va
        L = len(SPARSE)
        # All K regions, then all V regions, one host row index for all of them.
        self.assertEqual(fam.layer_num, 2 * L)
        self.assertEqual(fam.item, ROW)
        self.assertEqual(fam.h0 % P, 0)
        self.assertGreaterEqual(fam.h0, SIZE + P)
        # Host rows for the host pool: the logical pool and its padding page.
        self.assertEqual(fam.host_rows, (SIZE * RATIO // P + 1) * P)
        for l, lid in enumerate(SPARSE):
            k, v = main.get_kv_buffer(lid)
            self.assertEqual(k.dtype, torch.bfloat16)
            self.assertEqual(tuple(k.shape), (fam.h0 + fam.host_rows, 1, 128))
            self.assertEqual(tuple(v.shape), (fam.h0 + fam.host_rows, 1, 128))
            # Device rows first: the writers' and the swap-in's buffers are prefixes.
            self.assertEqual(k.data_ptr(), main.k_buffer[l].data_ptr())
            self.assertEqual(v.data_ptr(), main.v_buffer[l].data_ptr())
            self.assertEqual(main.k_buffer[l].shape[0], SIZE + P)
            self.assertEqual(main.hs_layer_ptrs()[l], [k.data_ptr(), v.data_ptr()])
        geo = main.hs_paged_geometry()
        self.assertEqual(
            (geo.page_rows, geo.row_stride, geo.compress_ratio, geo.row_copy),
            (P, ROW, 1, "linear"),
        )
        self.assertEqual(geo.tensors_per_layer, 2)
        self.assertFalse(geo.rowcache_needs_prefetch)
        el = main._hs_el
        self.assertIsNone(el["ik"])
        self.assertTrue(el["pinned"])
        self.assertEqual((el["k_min"], el["k_max"], el["band_max"]), (SIZE, SIZE, 0))

    def test_attention_reads_a_host_slot_as_its_host_row(self):
        """The sparse decode kernel reads slot s of a buffer of n rows at
        (s + n) % n: over the device rows alone a host slot would read a device row."""
        pool = _minimax_pool()
        main = pool.main_pool
        fam = main._hs_va
        k_host, v_host = main.hs_host_region(fam.host_rows)
        layer = 2
        lid = SPARSE[layer]
        s = 5
        k_host[layer][s].fill_(3.0)
        v_host[layer][s].fill_(-4.0)
        k_cache, v_cache = pool.get_kv_buffer(lid)  # the wrapper, as the backend
        slot = torch.tensor([fam.h0 + s, -1])
        n = k_cache.shape[0]
        read_k = k_cache[(slot + n) % n]
        read_v = v_cache[(slot + n) % n]
        self.assertTrue(bool((read_k[0] == 3.0).all()))
        self.assertTrue(bool((read_v[0] == -4.0).all()))
        # K and V of other layers are their own rows.
        self.assertFalse(bool((pool.get_key_buffer(SPARSE[1])[fam.h0 + s] == 3).any()))
        # A device-rows-only view (what the pool returned before) aliases the slot.
        device_only = main.k_buffer[layer]
        m = device_only.shape[0]
        self.assertNotEqual(int((slot[0] + m) % m), int(slot[0]))
        self.assertFalse(bool((device_only[(slot[0] + m) % m] == 3.0).all()))
        # The dense layer stays in its own pool.
        self.assertIs(pool._pool_for(DENSE[0]), pool.dense_pool)

    def test_paged_off_builds_the_plain_pool(self):
        from sglang.srt.mem_cache.hipage_memory_pool import HiPageMHAMainPool
        from sglang.srt.mem_cache.hisparse_memory_pool import HiSparseMHAMainPool

        main = _minimax_pool(paged=False).main_pool
        self.assertIs(type(main), HiSparseMHAMainPool)
        self.assertIsInstance(_minimax_pool().main_pool, HiPageMHAMainPool)
        k = main.get_key_buffer(SPARSE[0])
        self.assertEqual(k.data_ptr(), main.k_buffer[0].data_ptr())
        self.assertEqual(k.shape, main.k_buffer[0].shape)

    def test_what_the_range_cannot_serve_is_refused(self):
        with self.assertRaisesRegex(ValueError, "contiguous sparse layers"):
            _minimax_pool(sparse=[1, 3, 4])
        with self.assertRaisesRegex(ValueError, "float32 KV cache"):
            _minimax_pool(dtype=torch.float32)



if __name__ == "__main__":
    unittest.main(verbosity=3)
