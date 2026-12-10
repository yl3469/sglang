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

from sglang.srt.managers import hipage_coordinator as hc
from sglang.srt.managers import hipage_paging as hp
from sglang.srt.managers import hisparse_coordinator as hsc
from sglang.srt.managers.hipage_coordinator import (
    HiPageM3Coordinator,
    _HiPageMHAHost,
    check_minimax_paged_supported,
)
from sglang.srt.managers.hipage_paging import HiPagePagingManager
from sglang.srt.mem_cache.allocator.hipage import HiPageM3TokenToKVPoolAllocator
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

    def test_host_pool_over_the_range(self):
        main = _minimax_pool().main_pool
        fam = main._hs_va
        host = _HiPageMHAHost(
            buffer_info=main.get_device_pool_infos()[0].buffer_info,
            device_capacity_tokens=main.size,
            start_layer=main.start_layer,
            end_layer=main.end_layer,
            host_to_device_ratio=RATIO,
            page_size=P,
            pin_memory=False,
            hs_device_pool=main,
        )
        self.assertEqual(host.size, fam.host_rows)
        self.assertEqual(host.token_stride_size, ROW)
        for l, lid in enumerate(SPARSE):
            # Host slot s is row h0 + s of the layer's K and of its V region.
            self.assertEqual(
                host.k_buffer[l].data_ptr(),
                main.get_key_buffer(lid)[fam.h0].data_ptr(),
            )
            self.assertEqual(
                host.v_buffer[l].data_ptr(),
                main.get_value_buffer(lid)[fam.h0].data_ptr(),
            )
            # the block swap-in kernel's stride check
            self.assertEqual(
                host.k_buffer[l].stride(0) * host.k_buffer[l].element_size(), ROW
            )
        self.assertEqual(
            [r.data_ptr() for r in host.k_data_refs],
            [int(p) for p in host.k_data_ptrs.numpy()],
        )
        slots = host.alloc(2 * P)  # whole pages, host slots from 0
        self.assertEqual(slots.numel(), 2 * P)
        self.assertEqual(host.available_size(), host.size - 2 * P)
        host.free(slots)
        self.assertEqual(host.available_size(), host.size)

    def test_the_allocator_takes_the_range_of_the_main_pool(self):
        pool = _minimax_pool()
        allocator = HiPageM3TokenToKVPoolAllocator(
            SIZE,
            P,
            torch.bfloat16,
            "cpu",
            pool,
            need_sort=False,
            host_to_device_ratio=RATIO,
        )
        el = allocator._hs_el
        self.assertIs(el, pool.main_pool._hs_el)
        # No index keys in a range: every logical page is usable.
        self.assertEqual(el["log_max_page"], allocator.logical_attn_allocator.num_pages)
        self.assertEqual(el["dev_max_page"], SIZE // P)
        self.assertEqual(allocator.size_full, SIZE * RATIO)
        self.assertEqual(allocator.available_size(), SIZE)
        # The map is the main pool's (a weak reference to the allocator's).
        self.assertEqual(
            pool.main_pool.full_to_hisparse_device_index_mapping.data_ptr(),
            allocator.full_to_hisparse_device_index_mapping.data_ptr(),
        )
        # Rows copied below the band move in K and in V.
        main = pool.main_pool
        main.k_buffer[1][P + 3].fill_(7.0)
        main.v_buffer[1][P + 3].fill_(8.0)
        allocator.hs_copy_rows(torch.tensor([P + 3]), torch.tensor([2 * P]))
        self.assertTrue(bool((main.k_buffer[1][2 * P] == 7.0).all()))
        self.assertTrue(bool((main.v_buffer[1][2 * P] == 8.0).all()))

    def test_a_full_logical_pool_asks_for_no_band(self):
        """With no index keys in the range there is no band to grow or take back:
        a prefill short of logical or device pages reclaims or waits, and never
        reaches the band's index-key arithmetic."""
        pool = _minimax_pool()
        allocator = HiPageM3TokenToKVPoolAllocator(
            SIZE,
            P,
            torch.bfloat16,
            "cpu",
            pool,
            need_sort=False,
            host_to_device_ratio=RATIO,
        )
        self.assertFalse(allocator._hs_band)

        def no_band(*args, **kwargs):
            raise AssertionError("band")

        reclaims = []
        allocator.set_reclaimer(
            SimpleNamespace(
                hs_el_ensure_logical=no_band,
                hs_el_grow_band=no_band,
                reclaim_device=reclaims.append,
            )
        )
        # Every device page taken: the prefill needs a reclaim, then gives up.
        dev = allocator.hisparse_attn_allocator
        dev.alloc(dev.available_size())
        one = torch.tensor([0])
        out = allocator.alloc_extend(
            prefix_lens=one,
            prefix_lens_cpu=one,
            seq_lens=torch.tensor([P]),
            seq_lens_cpu=torch.tensor([P]),
            last_loc=torch.tensor([-1]),
            extend_num_tokens=P,
        )
        self.assertIsNone(out)
        self.assertEqual(reclaims, [P])


def _mask_reference(*, seq_lens, req_pool_indices, resident):
    return torch.where(resident[req_pool_indices].bool(), 0, seq_lens)


def _translate_blocks_reference(
    *,
    top_k_blocks,
    req_pool_indices,
    seq_lens,
    resident,
    req_to_token,
    mapping,
    num_real_reqs,
    output,
    sparse_block_size,
    fill_padding=False,
):
    B = sparse_block_size
    if fill_padding:
        output[int(num_real_reqs[0]) :, : top_k_blocks.shape[1] * B] = -1
    for row in range(min(int(num_real_reqs[0]), req_pool_indices.numel())):
        rid = int(req_pool_indices[row])
        if not int(resident[rid]):
            continue
        for j, block in enumerate(top_k_blocks[row].tolist()):
            pos = block * B + torch.arange(B)
            ok = (block >= 0) & (pos < int(seq_lens[row]))
            slots = mapping[
                req_to_token[rid, pos.clamp(0, req_to_token.shape[1] - 1)].long()
            ]
            output[row, j * B : (j + 1) * B] = torch.where(ok, slots, -1).to(
                torch.int32
            )


class _Redirects:
    """Paging as the swap-in path sees it: records the tables it redirects."""

    def __init__(self):
        self.redirected, self.cached = [], []

    def redirect(self, locs, layer_id):
        self.redirected.append((locs.clone(), layer_id))
        return locs + 0  # a fresh table, as the redirect kernel's output

    def read_through_row_cache(self, locs, layer_id):
        self.cached.append(layer_id)
        return locs


def _swap_in_coordinator(enable_resident, num_reqs=3, top_k=2, block=8):
    """A MiniMax-M3 coordinator with request slot 1 resident and slots 0, 2 buffered."""
    coordinator = object.__new__(HiPageM3Coordinator)
    coordinator.is_m3_hisparse = True
    coordinator.enable_resident = enable_resident
    coordinator.device_buffer_size = 4 * block
    coordinator.top_k_device_locs_buffer = torch.full(
        (4, coordinator.device_buffer_size), -9, dtype=torch.int32
    )
    coordinator.req_resident = torch.tensor([0, 1, 0, 0], dtype=torch.int8)
    context = 4 * block
    coordinator.req_to_token_pool = SimpleNamespace(
        req_to_token=torch.arange(4 * context, dtype=torch.int32).view(4, context)
    )
    h0 = 1000
    # slot 1's first page on host (read in place), the rest on device
    mapping = torch.arange(4 * context + 1, dtype=torch.int64) + 100
    mapping[context : context + block] = h0 + 7 * block + torch.arange(block)
    coordinator.token_to_kv_pool_allocator = SimpleNamespace(
        full_to_hisparse_device_index_mapping=mapping
    )
    coordinator.num_real_reqs = torch.tensor([num_reqs], dtype=torch.int32)
    coordinator.mem_pool_device = SimpleNamespace(
        start_layer=3,
        layer_router=SimpleNamespace(
            read=lambda layer_id: SimpleNamespace(key=lambda: None, value=lambda: None)
        ),
    )
    coordinator.mem_pool_host = SimpleNamespace(
        k_buffer=[None] * 8, v_buffer=[None] * 8
    )
    L = 8
    coordinator.req_device_buffer_tokens = torch.zeros((L, 4, 1), dtype=torch.int32)
    coordinator.req_device_buffer_token_locs = torch.zeros((L, 4, 1), dtype=torch.int32)
    coordinator.lru_slots = torch.zeros((L, 4, 1), dtype=torch.int16)
    coordinator.req_to_host_pool = None
    coordinator.item_size_bytes = ROW
    coordinator.swap_in_block_size = 256
    coordinator.skip_io = False
    coordinator.paging = _Redirects()
    return coordinator, mapping, h0


class TestPagedMiniMaxSwapIn(CustomTestCase):
    BLOCK = 8

    def _run(self, enable_resident, variant=None, all_resident=False, num_reqs=3):
        coordinator, mapping, h0 = _swap_in_coordinator(
            enable_resident, num_reqs=num_reqs
        )
        if all_resident:
            coordinator.req_resident.fill_(1)
        swaps = []

        def swap_in(**kw):
            swaps.append(kw["seq_lens"].clone())
            # the swap-in kernel's table: buffered rows' hot-buffer slots, -1 for
            # zero-length (resident) rows
            out = kw["top_k_device_locs"]
            for row, n in enumerate(kw["seq_lens"].tolist()):
                out[row] = -1 if n == 0 else 50 + row

        req_pool_indices = torch.tensor([0, 1, 2])
        seq_lens = torch.tensor([3 * self.BLOCK, 2 * self.BLOCK + 3, 4 * self.BLOCK])
        top_k_blocks = torch.tensor([[0, 2], [0, 2], [1, -1]], dtype=torch.int32)
        with (
            mock.patch.object(hsc, "load_blocks_to_device_buffer_mha", swap_in),
            mock.patch.object(hc, "mask_resident_seq_lens", _mask_reference),
            mock.patch.object(
                hc, "translate_resident_blocks", _translate_blocks_reference
            ),
            mock.patch.object(hc, "get_capture_attention_variant", lambda: variant),
        ):
            slots = coordinator.swap_in_selected_blocks(
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                top_k_blocks=top_k_blocks,
                layer_id=5,
                sparse_block_size=self.BLOCK,
            )
        return coordinator, slots, swaps, seq_lens, mapping, h0

    def test_resident_rows_read_their_mapped_rows_and_buffered_rows_their_buffer(self):
        coordinator, slots, swaps, seq_lens, mapping, h0 = self._run(True)
        B = self.BLOCK
        # The swap-in kernel sees the resident request with length zero.
        (lens,) = swaps
        self.assertEqual(lens.tolist(), [seq_lens[0], 0, seq_lens[2]])
        # Buffered rows: what the swap-in kernel wrote.
        self.assertTrue(bool((slots[0] == 50).all()))
        self.assertTrue(bool((slots[2] == 52).all()))
        # The resident row: block 0 on host (rows from h0), block 2 on device up to
        # the length (2 blocks + 3 positions), then -1.
        context = coordinator.req_to_token_pool.req_to_token.shape[1]
        self.assertEqual(slots[1, :B].tolist(), (h0 + 7 * B + torch.arange(B)).tolist())
        self.assertEqual(
            slots[1, B : B + 3].tolist(),
            (mapping[context + 2 * B + torch.arange(3)]).tolist(),
        )
        self.assertEqual(slots[1, B + 3 : 2 * B].tolist(), [-1] * (B - 3))
        # The table goes through the redirects of the main pool's layer 5 - 3.
        ((table, layer),) = coordinator.paging.redirected
        self.assertEqual(layer, 2)
        self.assertEqual(coordinator.paging.cached, [2])
        self.assertTrue(torch.equal(table, slots))
        self.assertEqual(tuple(slots.shape), (3, 2 * B))

    def test_stock_hisparse_is_unchanged(self):
        coordinator, slots, swaps, seq_lens, _, _ = self._run(False)
        (lens,) = swaps
        self.assertEqual(lens.tolist(), seq_lens.tolist())
        self.assertEqual(coordinator.paging.redirected, [])
        self.assertEqual(
            slots.data_ptr(), coordinator.top_k_device_locs_buffer.data_ptr()
        )
        self.assertTrue(bool((slots[1] == 51).all()))

    def test_the_all_resident_graph_runs_no_swap_in(self):
        from sglang.srt.layers.attention.graph_variants import HIPAGE_RESIDENT

        # Three resident requests, the last batch row CUDA-graph padding.
        coordinator, slots, swaps, seq_lens, mapping, h0 = self._run(
            True, variant=HIPAGE_RESIDENT, all_resident=True, num_reqs=2
        )
        B = self.BLOCK
        self.assertEqual(swaps, [])
        # Request slot 0, blocks 0 and 2: its rows on device.
        self.assertEqual(
            slots[0].tolist(),
            torch.cat([mapping[:B], mapping[2 * B : 3 * B]]).tolist(),
        )
        # Request slot 1's first block: host rows, read in place.
        self.assertEqual(slots[1, :B].tolist(), (h0 + 7 * B + torch.arange(B)).tolist())
        # The padding row selects nothing (no swap-in kernel writes it here).
        self.assertEqual(slots[2].tolist(), [-1] * (2 * B))
        ((_, layer),) = coordinator.paging.redirected
        self.assertEqual(layer, 2)


class TestPagedMiniMaxGraphVariants(CustomTestCase):
    def test_paged_residency_captures_the_resident_and_the_mixed_graph(self):
        from sglang.srt.layers.attention.graph_variants import (
            HIPAGE_MIXED,
            HIPAGE_RESIDENT,
            HiPageGraphVariants,
        )
        from sglang.srt.layers.attention.minimax_sparse.bf16_backend import (
            MiniMaxBF16SparseAttnBackend,
        )
        from sglang.srt.layers.attention.minimax_sparse.hybrid_backend import (
            MiniMaxHybridAttnBackend,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode

        sparse = object.__new__(MiniMaxBF16SparseAttnBackend)
        hybrid = object.__new__(MiniMaxHybridAttnBackend)
        hybrid.sparse = sparse
        for coordinator, want in (
            (None, None),
            (SimpleNamespace(enable_resident=False), None),
            (SimpleNamespace(enable_resident=True), HiPageGraphVariants),
        ):
            sparse.hisparse_coordinator = coordinator
            for backend in (sparse, hybrid):
                got = backend.get_decode_graph_variants(ForwardMode.DECODE, 1)
                if want is None:
                    self.assertIsNone(got)
                else:
                    self.assertIsInstance(got, want)
                    self.assertIs(got.coordinator, coordinator)
                    self.assertEqual(
                        got.capture_labels, (HIPAGE_MIXED, HIPAGE_RESIDENT)
                    )

    def test_msa_v1_captures_one_decode_graph(self):
        # MSA-v1's __init__ does not run the base's, so it never sets
        # hisparse_coordinator on the instance; the class default must hold.
        from sglang.srt.layers.attention.minimax_sparse.msa_v1_backend import (
            MiniMaxMSAV1AttnBackend,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode

        backend = object.__new__(MiniMaxMSAV1AttnBackend)
        self.assertNotIn("hisparse_coordinator", vars(backend))
        self.assertIsNone(backend.get_decode_graph_variants(ForwardMode.DECODE, 1))


class TestPagedMiniMaxRefusals(CustomTestCase):
    def test_what_paged_minimax_does_not_cover_yet(self):
        from sglang.srt import runtime_context

        no_pd = SimpleNamespace(disaggregation_mode=None)
        no_spec = SimpleNamespace(speculative_algorithm=None)
        eagle = SimpleNamespace(speculative_algorithm="EAGLE3")
        cases = (
            (dict(num_draft_tokens=3), {}, no_pd, no_spec, "speculative decoding"),
            ({}, {}, no_pd, eagle, "speculative decoding"),
            ({}, {"SGLANG_HISPARSE_PAGED_EXCLUSIVE": "1"}, no_pd, no_spec, "EXCLUSIVE"),
            (
                {},
                {"SGLANG_HISPARSE_PAGED_SHORT_RESIDENT": "1"},
                no_pd,
                no_spec,
                "SHORT_RESIDENT",
            ),
            (
                {},
                {},
                SimpleNamespace(disaggregation_mode="decode"),
                no_spec,
                "PD disaggregation",
            ),
        )
        for kw, env, disagg, spec, what in cases:
            with self.subTest(what=what, spec=spec.speculative_algorithm):
                with (
                    mock.patch.dict(os.environ, env),
                    mock.patch.object(runtime_context, "get_disagg", lambda: disagg),
                    mock.patch.object(runtime_context, "get_spec", lambda: spec),
                    mock.patch.object(torch.cuda, "is_available", lambda: True),
                    mock.patch.object(torch.version, "hip", None),
                    self.assertRaisesRegex(ValueError, f"MiniMax-M3 .*{what}"),
                ):
                    check_minimax_paged_supported(
                        num_draft_tokens=kw.get("num_draft_tokens", 0)
                    )
        with (
            mock.patch.object(runtime_context, "get_disagg", lambda: no_pd),
            mock.patch.object(runtime_context, "get_spec", lambda: no_spec),
            mock.patch.object(torch.cuda, "is_available", lambda: False),
            self.assertRaisesRegex(ValueError, "other than CUDA"),
        ):
            check_minimax_paged_supported(num_draft_tokens=0)
        with (
            mock.patch.object(runtime_context, "get_disagg", lambda: no_pd),
            mock.patch.object(runtime_context, "get_spec", lambda: no_spec),
            mock.patch.object(torch.cuda, "is_available", lambda: True),
            mock.patch.object(torch.version, "hip", None),
        ):
            check_minimax_paged_supported(num_draft_tokens=0)

    def test_the_coordinator_class_follows_the_allocator(self):
        allocator = object.__new__(HiPageM3TokenToKVPoolAllocator)
        with mock.patch.dict(os.environ, {"SGLANG_HISPARSE_PAGED": "1"}):
            self.assertIs(hc.hisparse_coordinator_cls(allocator), HiPageM3Coordinator)
        with mock.patch.dict(os.environ, {"SGLANG_HISPARSE_PAGED": ""}):
            self.assertIs(
                hc.hisparse_coordinator_cls(allocator), hsc.HiSparseCoordinator
            )

    def test_the_backend_must_take_the_slot_table_and_pages_of_one_block(self):
        from sglang.srt.layers.attention.minimax_sparse.bf16_backend import (
            MiniMaxBF16SparseAttnBackend,
        )
        from sglang.srt.layers.attention.minimax_sparse.msa_v1_backend import (
            MiniMaxMSAV1AttnBackend,
        )
        from sglang.srt.layers.attention.minimax_sparse.rocm_backend import (
            MiniMaxROCmSparseAttnBackend,
        )

        for cls, page, error in (
            (MiniMaxBF16SparseAttnBackend, 128, None),
            (MiniMaxBF16SparseAttnBackend, 64, "page size"),
            (MiniMaxMSAV1AttnBackend, 128, "NVFP4"),
            (MiniMaxROCmSparseAttnBackend, 128, "NVFP4"),
        ):
            with self.subTest(cls=cls.__name__, page=page):
                backend = object.__new__(cls)
                backend.page_size, backend.block_size_k = page, 128
                if error is None:
                    backend._check_hisparse_paged()
                else:
                    with self.assertRaisesRegex(ValueError, error):
                        backend._check_hisparse_paged()

    def test_msa_v1_init_refuses_paged_residency(self):
        from sglang.srt.layers.attention.minimax_sparse.msa_v1_backend import (
            MiniMaxMSAV1AttnBackend,
        )
        from sglang.srt.mem_cache.minimax_m3_nvfp4_pool import MiniMaxM3Nvfp4KVPool

        runner = SimpleNamespace(
            token_to_kv_pool=object.__new__(MiniMaxM3Nvfp4KVPool),
            hisparse_coordinator=SimpleNamespace(enable_resident=True),
        )
        with self.assertRaisesRegex(ValueError, "NVFP4"):
            MiniMaxMSAV1AttnBackend(runner)

    def test_nvfp4_pool_refuses_paged_residency_before_mapping(self):
        from sglang.srt.mem_cache.minimax_m3_nvfp4_pool import MiniMaxM3Nvfp4KVPool

        kwargs = dict(
            dense_layer_ids=[],
            sparse_layer_ids=[0, 1],
            disable_value_sparse_layer_ids=[0, 1],
            enable_hisparse=True,
        )
        with (
            mock.patch.dict(os.environ, {"SGLANG_HISPARSE_PAGED": "1"}),
            mock.patch.object(
                MiniMaxSparseKVPool, "__init__", side_effect=AssertionError("mapped")
            ),
            self.assertRaisesRegex(ValueError, "NVFP4 KV"),
        ):
            MiniMaxM3Nvfp4KVPool(**kwargs)


if __name__ == "__main__":
    unittest.main(verbosity=3)
