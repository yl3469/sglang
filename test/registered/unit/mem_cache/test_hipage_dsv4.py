"""HiPage (SGLANG_HISPARSE_PAGED) on DeepSeek-V4's ratio-4 layers.

The ratio-4 HiPage pool puts its device pages and the host pool's pages in one
address range per layer, so a map entry at or above host_row0 names a host row that
attention reads in place. These cases check, on CPU with a stand-in for the CUDA
address range, the parts that decide which rows a request reads: the range's layout,
the host pool over it, the allocator's paged hooks and the coordinator's decode prep.
"""

import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.managers import hipage_coordinator as hc
from sglang.srt.managers import hisparse_coordinator as base_coordinator
from sglang.srt.managers.hipage_coordinator import (
    HiPageDSV4Coordinator,
    _HiPageDSV4Host,
)
from sglang.srt.managers.hipage_paging import HiPagePagingManager
from sglang.srt.mem_cache.allocator.hipage import HiPageDSV4TokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
    DeepSeekV4TokenToKVPool,
    HiSparseC4DevicePool,
)
from sglang.srt.mem_cache.hipage_memory_pool import HiPageC4DevicePool
from sglang.srt.runtime_context import get_context, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

PAGE = 256  # logical page (tokens)
C4 = 64  # ratio-4 page (rows)
PAGE_BYTES = 37440  # a V4 ratio-4 page: 64 x 584 B padded to 576 B units
RATIOS = [0, 4, 128, 4, 128, 4]  # ratio-4 layers: 1, 3, 5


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


def _pool(full_size=PAGE * 16):
    return DeepSeekV4TokenToKVPool(
        max_num_reqs=4,
        swa_size=full_size,
        c4_size=full_size // 8,  # 512 device rows: half of the logical ratio-4 space
        c128_size=full_size // 128,  # sizes the logical ratio-4 space (1024 rows)
        c4_state_pool_size=16,
        c128_state_pool_size=16,
        page_size=PAGE,
        swa_page_size=PAGE,
        dtype=torch.float8_e4m3fn,
        c4_state_dtype=torch.float32,
        c128_state_dtype=torch.float32,
        qk_nope_head_dim=448,
        qk_rope_head_dim=64,
        indexer_head_dim=128,
        layer_num=len(RATIOS),
        device="cpu",
        enable_memory_saver=False,
        compression_ratios=RATIOS,
        full_size=full_size,
        enable_hisparse=True,
    )


class _PoolCase(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        override = get_context().override_server_args(page_size=PAGE)
        override.install()
        self.addCleanup(override.restore)
        patcher = mock.patch.dict(
            sys.modules,
            {"sglang.srt.mem_cache.hipage_elastic": _fake_elastic_module()},
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _paged_pool(self, resident=""):
        env = {
            "SGLANG_HISPARSE_PAGED": "1",
            "SGLANG_HISPARSE_RESIDENT_LAYERS": resident,
        }
        with mock.patch.dict(os.environ, env):
            return _pool()


class TestPagedC4Pool(_PoolCase):
    def test_device_and_host_pages_share_one_page_index_space(self):
        pool = self._paged_pool()
        c4 = pool.c4_kv_pool
        self.assertIsInstance(c4, HiPageC4DevicePool)
        fam = c4._hs_va
        self.assertIsNotNone(fam)
        self.assertEqual(fam.layer_num, 3)
        # Host rows for the whole logical ratio-4 space and its padding page.
        self.assertEqual(fam.host_rows, pool.c4_logical_size + C4)
        # A padded page is 64 rows of 585 B: host row 0 starts a page.
        self.assertEqual(fam.item * C4, PAGE_BYTES)
        self.assertEqual(fam.h0 % C4, 0)
        self.assertEqual(fam.h0 * fam.item, fam.h0 // C4 * PAGE_BYTES)
        for layer in range(3):
            unified = c4.get_key_buffer(layer)
            self.assertEqual(unified.dtype, c4.dtype)  # as without paging
            self.assertEqual(unified.shape[1], PAGE_BYTES)
            self.assertEqual(unified.shape[0], (fam.h0 + fam.host_rows) // C4)
            # Device pages first: the writers' and the swap-in's buffer is its prefix.
            self.assertEqual(unified.data_ptr(), c4.kv_buffer[layer].data_ptr())
            self.assertEqual(c4.kv_buffer[layer].shape[1], PAGE_BYTES)
        # Host slot s is row host_row0 + s: page (h0 + s) // 64 of the attention view.
        host = c4.hs_host_region()
        host[1][2, :8] = torch.arange(1, 9, dtype=torch.uint8)
        self.assertEqual(
            c4.get_key_buffer(1).view(torch.uint8)[fam.h0 // C4 + 2, :8].tolist(),
            list(range(1, 9)),
        )
        geo = c4.hs_paged_geometry()
        self.assertEqual(
            (geo.page_rows, geo.row_stride, geo.compress_ratio, geo.row_copy),
            (C4, PAGE_BYTES // C4, 4, "dsv4_split"),
        )
        self.assertFalse(geo.rowcache_needs_prefetch)
        # Mapped once, no band lent from index keys.
        el = c4._hs_el
        self.assertIsNone(el["ik"])
        self.assertTrue(el["pinned"])
        self.assertEqual(
            (el["k_min"], el["k_max"], el["band_max"]), (c4.size,) * 2 + (0,)
        )
        self.assertEqual(el["dev_max_page"], c4.size // C4)

    def test_resident_layers_stay_out_of_the_range(self):
        # SGLANG_HISPARSE_RESIDENT_LAYERS: layer 3 keeps its whole history in plain
        # device rows of its own; the range, its host rows, its pointers (and so the
        # paging groups and the row cache) cover the two offloaded layers only.
        pool = self._paged_pool(resident="3,")
        c4, resident = pool.c4_kv_pool, pool.c4_resident_kv_pool
        self.assertIsInstance(c4, HiPageC4DevicePool)
        self.assertEqual(c4.layer_num, 2)
        self.assertEqual(c4._hs_va.layer_num, 2)
        self.assertEqual(len(c4.hs_layer_ptrs()), 2)
        self.assertEqual(len(c4.hs_host_region()), 2)
        # The offloaded layers keep host rows for the whole logical space.
        self.assertEqual(c4._hs_va.host_rows, pool.c4_logical_size + C4)
        self.assertNotIsInstance(resident, HiSparseC4DevicePool)
        self.assertIsNone(getattr(resident, "_hs_va", None))
        self.assertEqual(resident.layer_num, 1)
        # Plain device rows for the full logical pool: every logical ratio-4 row the
        # allocator's map can name (its padding page included) is a row of its own.
        self.assertGreaterEqual(
            resident.kv_buffer[0].shape[0] * C4, pool.c4_logical_size + C4
        )
        # Reads: the resident layer its own rows, an offloaded one its range.
        self.assertEqual(
            pool.get_extra_key_buffer(3).data_ptr(),
            resident.get_key_buffer(0).data_ptr(),
        )
        self.assertEqual(
            pool.get_extra_key_buffer(5).data_ptr(), c4.get_key_buffer(1).data_ptr()
        )
        # Index keys of their own, after the offloaded layers'.
        self.assertEqual([pool.index_layer_id(l) for l in (1, 3, 5)], [0, 2, 1])

    def test_without_resident_layers_the_range_holds_every_ratio_four_layer(self):
        pool = self._paged_pool(resident="")
        self.assertIsNone(pool.c4_resident_kv_pool)
        self.assertEqual(pool.c4_kv_pool._hs_va.layer_num, 3)
        self.assertEqual(
            [pool.index_layer_id(l) for l in (1, 3, 5)],
            [pool.layer_mapping[l].compress_layer_id for l in (1, 3, 5)],
        )

    def test_paged_off_builds_the_plain_pool(self):
        with mock.patch.dict(os.environ, {"SGLANG_HISPARSE_PAGED": ""}):
            pool = _pool()
        c4 = pool.c4_kv_pool
        self.assertIs(type(c4), HiSparseC4DevicePool)
        self.assertEqual(c4.get_key_buffer(0).data_ptr(), c4.kv_buffer[0].data_ptr())
        self.assertEqual(c4.get_key_buffer(0).shape, c4.kv_buffer[0].shape)

    def test_other_layouts_are_refused(self):
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import KVLayout

        with self.assertRaisesRegex(ValueError, "V4 KV layout"):
            HiPageC4DevicePool(
                512,
                C4,
                torch.float8_e4m3fn,
                448,
                64,
                1,
                "cpu",
                False,
                kv_layout=KVLayout.V41,
                global_page_size=PAGE,
                hs_host_rows=1088,
            )

    def test_host_pool_over_the_range(self):
        pool = self._paged_pool()
        c4 = pool.c4_kv_pool
        host = _HiPageDSV4Host(
            pool_name="dsv4_hisparse_c4",
            device_buffers=c4.kv_buffer,
            item_bytes=c4.bytes_per_page_padded,
            num_host_pages=c4._hs_va.host_rows // C4,
            slot_page_size=C4,
            layout="layer_first",
            pin_memory=False,
            hs_device_pool=c4,
        )
        self.assertEqual(host.size, c4._hs_va.host_rows)
        self.assertEqual(
            [b.data_ptr() for b in host.kv_buffer],
            [int(p) for p in host.data_ptrs.numpy()],
        )
        self.assertEqual(
            host.kv_buffer[0].data_ptr(),
            c4.get_key_buffer(0)[c4._hs_va.h0 // C4].data_ptr(),
        )
        slots = host.alloc(70)  # whole pages
        self.assertEqual(slots.numel(), 2 * C4)
        self.assertEqual(host.available_size(), host.size - 2 * C4)
        host.free(slots)
        self.assertEqual(host.available_size(), host.size)


class TestPagedHostPoolLog(_PoolCase):
    def test_the_host_pool_line_is_the_one_sizing_tools_read(self):
        # choose_resident_layers.py reads the offloaded layer count and the page
        # bytes from this line; under HiPage the host pool is mapped, not allocated.
        import re

        pool = self._paged_pool(resident="3,")
        c4 = pool.c4_kv_pool
        with self.assertLogs(hc.logger, "INFO") as logs:
            _HiPageDSV4Host(
                pool_name="dsv4_hisparse_c4",
                device_buffers=c4.kv_buffer,
                item_bytes=c4.bytes_per_page_padded,
                num_host_pages=c4._hs_va.host_rows // C4,
                slot_page_size=C4,
                layout="layer_first",
                pin_memory=False,
                hs_device_pool=c4,
            )
        found = re.findall(
            r"paged pool 'dsv4_hisparse_c4' \(layers=([0-9]+), pages=[0-9]+, "
            r"item_bytes=([0-9]+)",
            "\n".join(logs.output),
        )
        self.assertEqual(found, [("2", str(PAGE_BYTES))])


class _Reclaimer:
    """The coordinator as the allocator sees it under paged residency."""

    def __init__(self, allocator, reclaimable=0):
        self.allocator = allocator
        self.reclaimable = reclaimable
        self.reclaims = []
        self.drains = 0
        self.forgot = 0

    def reclaimable_slots(self):
        return self.reclaimable

    def reclaim_device(self, need_slots):
        # Moving resident pages to host frees their frames.
        self.reclaims.append(need_slots)
        dev = self.allocator.hisparse_attn_allocator
        dev.free(self.allocator.taken[:need_slots])
        self.allocator.taken = self.allocator.taken[need_slots:]
        return True

    def run_deferred_releases(self, block=False):
        self.drains += 1

    def forget_spare_scratch(self):
        self.forgot += 1


class TestPagedDSV4Allocator(_PoolCase):
    def _allocator(self):
        pool = self._paged_pool()
        logical = PagedTokenToKVPoolAllocator(
            PAGE * 16, PAGE, pool.dtype, "cpu", pool, need_sort=False
        )
        # (the SWA allocator V4 runs with reports its full-attention side so)
        logical.full_available_size = logical.available_size
        allocator = HiPageDSV4TokenToKVPoolAllocator(logical)
        # CPU tensors: the allocators' native paths, also where Triton runs on GPUs
        logical.use_triton_kernels = False
        allocator.hisparse_attn_allocator.use_triton_kernels = False
        self.assertIs(allocator._hs_el, pool.c4_kv_pool._hs_el)
        allocator.host_row0 = pool.c4_kv_pool._hs_va.h0
        return allocator

    def _one_page_request(self, allocator):
        locs = allocator.logical_attn_allocator.alloc(PAGE)
        compressed = allocator.hisparse_kvcache.translate_loc_from_full_to_compressed(
            locs
        )
        slots = allocator.hisparse_attn_allocator.alloc(len(compressed))
        allocator.full_to_hisparse_device_index_mapping[compressed] = slots
        return locs, compressed

    def test_a_page_on_host_frees_no_frame(self):
        allocator = self._allocator()
        allocator.set_reclaimer(_Reclaimer(allocator))
        locs, compressed = self._one_page_request(allocator)
        dev = allocator.hisparse_attn_allocator
        free = dev.available_size()
        # The page left the device pool: its frame is free, the map names host rows.
        dev.free(allocator.full_to_hisparse_device_index_mapping[compressed])
        allocator.full_to_hisparse_device_index_mapping[compressed] = (
            allocator.host_row0 + torch.arange(C4)
        )
        allocator.free_group_begin()  # no deferred frees under paged residency
        allocator.free(locs)
        self.assertFalse(
            allocator.full_to_hisparse_device_index_mapping[compressed].any()
        )
        allocator.free_group_end()
        self.assertEqual(dev.available_size(), free + C4)

    def test_admission_counts_rows_that_can_move_to_host(self):
        allocator = self._allocator()
        rows = allocator.hisparse_attn_allocator.available_size()
        before = allocator.full_available_size()
        allocator.set_reclaimer(_Reclaimer(allocator, reclaimable=2 * C4))
        self.assertEqual(
            allocator.full_available_size(),
            min(
                allocator.logical_attn_allocator.full_available_size(),
                (rows + 2 * C4) * 4,
            ),
        )
        self.assertGreater(allocator.full_available_size(), before)
        self.assertEqual(allocator.available_size(), allocator.full_available_size())

    def test_a_short_prefill_reclaims_its_ratio_four_rows(self):
        allocator = self._allocator()
        reclaimer = _Reclaimer(allocator)
        allocator.set_reclaimer(reclaimer)
        dev = allocator.hisparse_attn_allocator
        allocator.taken = dev.alloc(dev.available_size())  # every frame holds a page
        locs = allocator.alloc_extend(
            prefix_lens=torch.tensor([0]),
            prefix_lens_cpu=torch.tensor([0]),
            seq_lens=torch.tensor([PAGE]),
            seq_lens_cpu=torch.tensor([PAGE]),
            last_loc=torch.tensor([-1]),
            extend_num_tokens=PAGE,
        )
        self.assertEqual(reclaimer.reclaims, [C4])  # one ratio-4 page, in rows
        self.assertIsNotNone(locs)
        compressed = allocator.hisparse_kvcache.translate_loc_from_full_to_compressed(
            locs
        )
        self.assertTrue(
            bool(
                (allocator.full_to_hisparse_device_index_mapping[compressed] > 0).all()
            )
        )

    def test_a_buffered_prompt_is_charged_its_hot_buffer(self):
        allocator = self._allocator()
        allocator.configure_paged_buffer(device_buffer_size=128, padded_buffer_size=192)

        def reserve(tokens, has_slot=False):
            return allocator.request_slot_reserve(
                has_req_pool_slot=has_slot, prefill_tokens=tokens
            )

        self.assertEqual(reserve(300), 0)  # paging off: no reclaimer
        allocator.set_reclaimer(_Reclaimer(allocator))
        # 75 rows on two prefill pages; the buffer adds one page of rows.
        self.assertEqual(reserve(300), (192 - 128) * 4)
        self.assertEqual(reserve(4), (192 - 64) * 4)
        self.assertEqual(reserve(300, has_slot=True), 0)
        self.assertEqual(reserve(1000), 0)  # 250 rows: resident, keeps its pages

    def test_a_buffered_prompt_holds_its_hot_buffer_rows(self):
        allocator = self._allocator()
        allocator.configure_paged_buffer(device_buffer_size=128, padded_buffer_size=192)
        reclaimer = _Reclaimer(allocator)
        allocator.set_reclaimer(reclaimer)
        dev = allocator.hisparse_attn_allocator
        free = dev.available_size()
        admit = allocator.available_size()
        # 75 rows on two prefill pages: the buffer adds one page, held now.
        slots = allocator.alloc_buffer_extra(300)
        self.assertEqual(slots.numel(), 192 - 128)
        self.assertEqual(dev.available_size(), free - (192 - 128))
        # A later admission no longer sees the held rows.
        self.assertEqual(allocator.available_size(), admit - (192 - 128) * 4)
        self.assertEqual(allocator.alloc_buffer_extra(1000).numel(), 0)  # resident
        allocator.free_buffer_extra(slots)
        self.assertEqual(dev.available_size(), free)
        # Short of rows: resident pages move to host for them.
        allocator.taken = dev.alloc(dev.available_size())
        slots = allocator.alloc_buffer_extra(300)
        self.assertEqual(reclaimer.reclaims, [192 - 128])
        self.assertEqual(slots.numel(), 192 - 128)
        # Nothing left to move: the hold does not fit.
        reclaimer.reclaim_device = lambda need: False
        self.assertIsNone(allocator.alloc_buffer_extra(300))

    def test_a_prepopulated_prompt_takes_rows_as_a_prefill_does(self):
        # A fake-transfer decode server: the logical rows are taken at
        # pre-allocation, the ratio-4 rows after them.
        allocator = self._allocator()
        reclaimer = _Reclaimer(allocator)
        allocator.set_reclaimer(reclaimer)
        mapping = allocator.full_to_hisparse_device_index_mapping
        locs = allocator.logical_attn_allocator.alloc(4 * PAGE)[:1000]
        compressed = allocator.hisparse_kvcache.translate_loc_from_full_to_compressed(
            locs
        )
        self.assertEqual(compressed.numel(), 250)
        rows = allocator.alloc_c4_rows(compressed)
        self.assertEqual(reclaimer.reclaims, [])  # room enough: nothing moves
        self.assertTrue(torch.equal(mapping[compressed], rows))
        # Fresh pages, page-aligned and contiguous within each page, below host rows.
        self.assertTrue(bool((rows < allocator.host_row0).all()))
        self.assertTrue(bool((rows >= C4).all()))  # never the padding page
        self.assertTrue(bool((rows[::C4] % C4 == 0).all()))
        for page in range(4):
            run = rows[page * C4 : (page + 1) * C4]
            self.assertTrue(torch.equal(run - run[0], torch.arange(run.numel())))
        self.assertEqual(allocator.alloc_c4_rows(compressed[:0]).numel(), 0)

    def test_a_prepopulated_prompt_reclaims_only_when_short(self):
        allocator = self._allocator()
        reclaimer = _Reclaimer(allocator)
        allocator.set_reclaimer(reclaimer)
        dev = allocator.hisparse_attn_allocator
        allocator.taken = dev.alloc(dev.available_size() - C4)  # one free page
        mapping = allocator.full_to_hisparse_device_index_mapping
        locs = allocator.logical_attn_allocator.alloc(2 * PAGE)[:300]  # 75 rows
        compressed = allocator.hisparse_kvcache.translate_loc_from_full_to_compressed(
            locs
        )
        self.assertIsNotNone(allocator.alloc_c4_rows(compressed))
        self.assertEqual(reclaimer.reclaims, [2 * C4])  # two pages, in rows
        self.assertTrue(bool((mapping[compressed] > 0).all()))
        # Nothing left to move: no rows, and the map is left alone.
        allocator.free(locs)
        allocator.taken = torch.cat([allocator.taken, dev.alloc(dev.available_size())])
        reclaimer.reclaim_device = lambda need: False
        self.assertIsNone(allocator.alloc_c4_rows(compressed))
        self.assertFalse(bool(mapping[compressed].any()))

    def test_clear_keeps_the_reserved_pages(self):
        allocator = self._allocator()
        reclaimer = _Reclaimer(allocator)
        allocator.set_reclaimer(reclaimer)
        scratch = allocator.hs_alloc_below(C4, allocator._hs_el["k_min"] + C4)
        allocator.hs_keep_reserved(scratch)
        allocator.clear()
        self.assertEqual((reclaimer.drains, reclaimer.forgot), (1, 1))
        page = int(scratch[0]) // C4
        self.assertNotIn(page, allocator.hisparse_attn_allocator.free_pages.tolist())


class TestPagedDSV4BufferHold(_PoolCase):
    """A buffered prompt's hot-buffer rows are held from its request slot on, so
    requests admitted before its staging completes cannot take them."""

    _allocator = TestPagedDSV4Allocator._allocator

    def test_buffer_rows_held_from_the_request_slot_to_staging(self):
        # Short prompts only, so nothing is resident and nothing can be reclaimed.
        allocator = self._allocator()
        allocator.configure_paged_buffer(device_buffer_size=128, padded_buffer_size=192)
        allocator.set_reclaimer(_Reclaimer(allocator))
        dev = allocator.hisparse_attn_allocator
        coordinator = object.__new__(HiPageDSV4Coordinator)
        coordinator.page_size = C4
        coordinator.compress_ratio = 4
        coordinator.device_buffer_size = 128
        coordinator.padded_buffer_size = 192
        coordinator.enable_resident = True
        coordinator.is_dsv4_hisparse = True
        coordinator.hs_short_resident = False
        coordinator.token_to_kv_pool_allocator = allocator

        def no_reclaim(need):
            raise AssertionError("nothing is resident")

        coordinator.reclaim_device = no_reclaim

        def req(rid, tokens):
            return SimpleNamespace(
                rid=f"r{rid}",
                kv=SimpleNamespace(req_pool_idx=rid, kv_allocated_len=tokens),
                full_untruncated_fill_ids=[0] * tokens,
                extend_end=tokens,
                hisparse_staging=True,
            )

        a, long_req = req(1, 300), req(2, 1000)
        free = dev.available_size()
        coordinator.reserve_buffered_host_rows([a, long_req])
        coordinator.reserve_buffered_host_rows([a])  # a later chunk: held once
        self.assertEqual(set(coordinator._recv_buffer_hold), {1})
        self.assertEqual(dev.available_size(), free - (192 - 128))
        # Requests admitted before a's staging completes take every free row.
        dev.alloc(dev.available_size())

        built = []
        coordinator.alloc_device_buffer = lambda r: built.append(
            (r.rid, dev.available_size())
        )
        coordinator._can_stay_resident = lambda r: False
        coordinator.run_deferred_releases = lambda: None
        coordinator.tp_world_size = 1
        coordinator._skip_first_backup = {}
        done = SimpleNamespace(query=lambda: True)

        class _Queue(list):
            def items(self):
                return list(self)

        coordinator.ack_staging_queue = _Queue([(None, done, a)])
        with mock.patch.object(base_coordinator, "move", lambda items, dst: None):
            ready = coordinator.move_ready_reqs([])
        self.assertEqual(ready, [a])
        self.assertEqual(built, [("r1", 192 - 128)])  # its held rows, given back
        self.assertFalse(coordinator._recv_buffer_hold)


class TestPagedDSV4Coordinator(CustomTestCase):
    def test_the_coordinator_follows_the_switch_and_the_allocator(self):
        dsv4 = object.__new__(HiPageDSV4TokenToKVPoolAllocator)
        with mock.patch.dict(os.environ, {"SGLANG_HISPARSE_PAGED": "1"}):
            self.assertIs(hc.hisparse_coordinator_cls(dsv4), HiPageDSV4Coordinator)
            self.assertIs(hc.hisparse_coordinator_cls(object()), hc.HiPageCoordinator)
        with mock.patch.dict(os.environ, {"SGLANG_HISPARSE_PAGED": ""}):
            self.assertIs(
                hc.hisparse_coordinator_cls(dsv4), base_coordinator.HiSparseCoordinator
            )

    def test_what_paged_v4_does_not_cover_is_refused(self):
        def check(
            env=None,
            mode="null",
            backend="flashmla",
            draft=0,
            algo=None,
            transfer="mooncake",
        ):
            with (
                mock.patch.dict(os.environ, env or {}),
                mock.patch(
                    "sglang.srt.runtime_context.get_disagg",
                    lambda: SimpleNamespace(
                        disaggregation_mode=mode,
                        disaggregation_transfer_backend=transfer,
                    ),
                ),
                mock.patch(
                    "sglang.srt.runtime_context.get_exec",
                    lambda: SimpleNamespace(
                        kernel=SimpleNamespace(dsv4_attn_backend=backend)
                    ),
                ),
                mock.patch(
                    "sglang.srt.runtime_context.get_spec",
                    lambda: SimpleNamespace(speculative_algorithm=algo),
                ),
                mock.patch.object(torch.cuda, "is_available", lambda: True),
                mock.patch.object(torch.version, "hip", None),
            ):
                hc.check_dsv4_paged_supported(num_draft_tokens=draft)

        check()
        # A decode-only emulation: a decode server whose prompts are prepopulated.
        check(mode="decode", transfer="fake")
        fake_decode = dict(mode="decode", transfer="fake")
        for kwargs, what in (
            (dict(mode="decode", transfer="nixl"), "PD"),
            (dict(mode="prefill", transfer="fake"), "PD"),
            (dict(draft=3, **fake_decode), "speculative"),
            (dict(backend="flashmla_mega", **fake_decode), "flashmla_mega"),
            (
                dict(env={"SGLANG_HISPARSE_PAGED_EXCLUSIVE": "1"}, **fake_decode),
                "EXCLUSIVE",
            ),
            (dict(draft=3), "speculative"),
            (dict(algo="DSPARK"), "speculative"),
            (dict(env={"SGLANG_HISPARSE_PAGED_EXCLUSIVE": "1"}), "EXCLUSIVE"),
            (dict(env={"SGLANG_HISPARSE_PAGED_SHORT_RESIDENT": "1"}), "SHORT_RESIDENT"),
            (dict(mode="decode"), "PD"),
            (dict(backend="flashmla_mega"), "flashmla_mega"),
            (dict(backend="trtllm"), "trtllm"),
        ):
            with self.subTest(what=what), self.assertRaisesRegex(ValueError, what):
                check(**kwargs)

    def _coordinator(self, free_rows=0):
        coordinator = object.__new__(HiPageDSV4Coordinator)
        coordinator.page_size = C4
        coordinator.compress_ratio = 4
        coordinator.padded_buffer_size = 192
        reclaims = []
        free = [free_rows]
        coordinator.token_to_kv_pool_allocator = SimpleNamespace(
            hisparse_attn_allocator=SimpleNamespace(available_size=lambda: free[0])
        )

        def reclaim_device(need):
            reclaims.append(need)
            free[0] += 64
            return True

        coordinator.reclaim_device = reclaim_device
        return coordinator, reclaims

    def test_a_buffered_arrival_reclaims_its_buffer_shortfall(self):
        coordinator, reclaims = self._coordinator()
        req = SimpleNamespace(rid="r", extend_end=300)  # 75 rows on two pages
        coordinator._reclaim_for_buffer(req)
        self.assertEqual(reclaims, [192 - 128])
        coordinator, reclaims = self._coordinator(free_rows=64)
        coordinator._reclaim_for_buffer(req)
        self.assertEqual(reclaims, [])
        coordinator, reclaims = self._coordinator()
        with self.assertRaisesRegex(RuntimeError, "no room for the hot buffer"):
            coordinator._reclaim_for_buffer(SimpleNamespace(rid="r", extend_end=4))

    def test_resident_decode_takes_a_row_every_fourth_token(self):
        rid, rows0 = 1, 4 * C4  # a resident request with four whole pages of rows
        coordinator = object.__new__(HiPageDSV4Coordinator)
        coordinator.compress_ratio = 4
        coordinator.page_size = C4
        coordinator.device_buffer_size = 128
        coordinator.enable_resident = True
        coordinator._resident = {rid: object()}
        coordinator._gpu_rows = lambda rows: torch.tensor(rows, dtype=torch.int64)
        coordinator.reclaim_device = lambda need: True
        req_to_token = torch.zeros((2, 8 * PAGE), dtype=torch.int32)
        req_to_token[rid] = torch.arange(8 * PAGE, 16 * PAGE)  # logical pages 8..15
        coordinator.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token)
        base = 8 * PAGE // 4  # the request's first logical ratio-4 row
        mapping = torch.zeros(16 * PAGE // 4 + 1, dtype=torch.int64)
        dev = PagedTokenToKVPoolAllocator(
            32 * C4, C4, torch.uint8, "cpu", None, need_sort=False
        )
        dev.use_triton_kernels = False  # CPU tensors
        first = dev.alloc(rows0)  # the prefill's rows, page-aligned
        mapping[base : base + rows0] = first
        coordinator.token_to_kv_pool_allocator = SimpleNamespace(
            hisparse_attn_allocator=dev,
            full_to_hisparse_device_index_mapping=mapping,
            get_last_loc_compressed=lambda locs: (locs - 3) // 4,
        )
        coordinator.mem_pool_device = SimpleNamespace(
            full_to_hisparse_device_index_mapping=mapping
        )
        coordinator.req_to_device_buffer = torch.zeros((2, 192), dtype=torch.int64)
        coordinator.req_device_buffer_token_locs = torch.full(
            (3, 2, 192), -1, dtype=torch.int32
        )
        new_rows = []
        for seq in range(4 * rows0 + 1, 4 * rows0 + 9):
            before = dev.available_size()
            mapped = coordinator._map_resident_batch(
                torch.tensor([seq]),
                req_to_token[rid, seq - 1 : seq].long(),
                torch.tensor([rid]),
                torch.tensor([seq]),
                torch.tensor([rid]),
            )
            self.assertTrue(mapped)  # every batch: nothing is left to the buffer path
            took = before - dev.available_size()
            if seq % 4:
                self.assertEqual(took, 0)
                continue
            row = seq // 4 - 1
            new_rows.append(int(mapping[base + row]))
            self.assertEqual(took, C4 if row % C4 == 0 else 0)
        # Row 256 opens a fresh page; row 257 follows it in that page.
        self.assertEqual(len(new_rows), 2)
        self.assertEqual(new_rows[0] % C4, 0)
        self.assertNotIn(new_rows[0] // C4, (first // C4).tolist())
        self.assertEqual(new_rows[1], new_rows[0] + 1)
        # A resident request has no buffer: its reserved column is left alone.
        self.assertTrue(bool((coordinator.req_device_buffer_token_locs == -1).all()))


class TestPagedDSV4Prepopulate(_PoolCase):
    """A decode server with the fake transfer backend (decode-only emulation): a
    prompt arrives with its logical rows taken and no KV written. HiPage places
    its ratio-4 rows as a local prefill and its staging copy leave them (device
    rows, and host slots nothing is copied to); from admission on, the paging
    code runs as after a local prefill."""

    BUFFER, PADDED = 128, 192
    _allocator = TestPagedDSV4Allocator._allocator

    def setUp(self):
        super().setUp()
        allocator = self._allocator()
        allocator.configure_paged_buffer(
            device_buffer_size=self.BUFFER, padded_buffer_size=self.PADDED
        )
        c4 = allocator.hisparse_kvcache
        host = _HiPageDSV4Host(
            pool_name="dsv4_hisparse_c4",
            device_buffers=c4.kv_buffer,
            item_bytes=c4.bytes_per_page_padded,
            num_host_pages=c4._hs_va.host_rows // C4,
            slot_page_size=C4,
            layout="layer_first",
            pin_memory=False,
            hs_device_pool=c4,
        )

        def no_copy(*args, **kwargs):
            raise AssertionError("a prepopulated prompt copies no KV")

        for name in (
            "backup_from_device_all_layer",
            "backup_tokens_from_device_all_layer",
            "load_to_device_per_layer",
        ):
            setattr(host, name, no_copy)
        slots, layers = 4, c4.layer_num
        co = object.__new__(HiPageDSV4Coordinator)
        co.page_size, co.compress_ratio = C4, 4
        co.device_buffer_size, co.padded_buffer_size = self.BUFFER, self.PADDED
        co.enable_resident = co.is_dsv4_hisparse = True
        co.token_to_kv_pool_allocator = allocator
        co.mem_pool_device = c4
        co.mem_pool_host = host
        co.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.zeros((slots, PAGE * 16), dtype=torch.int32)
        )
        co.req_to_host_pool = torch.full(
            (slots, allocator.hs_logical_rows()), -1, dtype=torch.int64
        )
        co.req_to_host_pool_allocated_len = torch.zeros(slots, dtype=torch.int64)
        co.req_to_device_buffer = torch.zeros((slots, self.PADDED), dtype=torch.int64)
        co.req_device_buffer_size = torch.zeros(slots, dtype=torch.int64)
        shape = (layers, slots, self.PADDED)
        co.req_device_buffer_tokens = torch.full(shape, -1, dtype=torch.int32)
        co.req_device_buffer_token_locs = torch.full(shape, -1, dtype=torch.int32)
        co._device_buffer_arange_i32 = torch.arange(self.BUFFER, dtype=torch.int32)
        co._lru_init = torch.arange(self.BUFFER, dtype=torch.int16)
        co.lru_slots = co._lru_init.repeat(layers, slots, 1)
        co.req_resident = torch.zeros(slots, dtype=torch.int8)
        co._resident, co._hs_staged_len, co._hs_dev_len = {}, {}, {}
        co._skip_first_backup = [False] * slots
        co.decode_producer_stream = None
        co._has_pending_backup = False
        co.write_staging_stream = SimpleNamespace(synchronize=lambda: None)
        co.spec_swap = mock.MagicMock()
        co.paging = mock.MagicMock(num_evictable_pages=0, _n_onhost=0)
        co.paging.registered_len = {}

        def reclaim_device(need):
            raise AssertionError("room enough: nothing moves to host")

        co.reclaim_device = reclaim_device
        allocator.set_reclaimer(co)
        self.co, self.allocator, self.host = co, allocator, host
        self.dev = allocator.hisparse_attn_allocator
        self.mapping = allocator.full_to_hisparse_device_index_mapping
        self.h0 = allocator.host_row0

    def _request(self, rid, tokens):
        """Pre-allocation's logical rows (the decode prealloc's own work), then
        the prompt's placement."""
        locs = self.allocator.logical_attn_allocator.alloc(-(-tokens // PAGE) * PAGE)
        self.co.req_to_token_pool.req_to_token[rid, :tokens] = locs[:tokens].to(
            torch.int32
        )
        req = SimpleNamespace(
            rid=f"r{rid}",
            kv=SimpleNamespace(
                req_pool_idx=rid, kv_allocated_len=tokens, kv_committed_len=tokens
            ),
            full_untruncated_fill_ids=[0] * (tokens + 1),
            extend_end=tokens,
            hisparse_staging=False,
        )
        host = self.co.prepopulate_prompt(req, tokens)
        return req, locs, host

    def _rows(self, req):
        rid = req.kv.req_pool_idx
        logical = self.co.req_to_token_pool.req_to_token[rid, 3 : req.extend_end : 4]
        return self.mapping[logical.to(torch.int64) // 4]

    def test_a_long_prompt_is_placed_and_admitted_resident(self):
        co, dev = self.co, self.dev
        dev_free, host_free = dev.available_size(), self.host.available_size()
        # 1000 tokens: 250 ratio-4 rows on four fresh pages.
        a, a_locs, a_host = self._request(1, 1000)
        rows = self._rows(a)
        self.assertEqual(rows.numel(), 250)
        self.assertTrue(bool((rows < self.h0).all()) and bool((rows > 0).all()))
        self.assertTrue(bool((rows[::C4] % C4 == 0).all()))
        self.assertEqual(dev.available_size(), dev_free - 4 * C4)
        self.assertEqual(a_host.numel(), 250)  # staging's host slots, uncopied
        self.assertEqual(int(co.req_to_host_pool_allocated_len[1]), 4 * C4)
        self.assertEqual(co._hs_staged_len[1], 250)
        self.assertTrue(a.hisparse_staging)
        self.assertFalse(co._recv_buffer_hold)  # long: no hot buffer
        co.paging.register.assert_not_called()  # nothing leaves before admission

        # Admission: resident on its prompt pages, which paging takes over.
        co.admit_request_direct(a)
        self.assertFalse(a.hisparse_staging)
        self.assertIn(1, co._resident)
        self.assertEqual(int(co.req_resident[1]), 1)
        self.assertEqual(int(co.req_device_buffer_size[1]), 0)
        self.assertTrue(co._skip_first_backup[1])
        co.paging.register.assert_called_once_with(1, a)
        co.spec_swap.allocate_scratch.assert_not_called()  # no hot buffer

        # It ends: paging lets its pages go; the allocator frees its rows and the
        # coordinator its host slots.
        co.release_request(a)
        self.assertNotIn(1, co._resident)
        co.paging.release.assert_called_once_with(1)
        self.allocator.free(a_locs)
        self.assertEqual(dev.available_size(), dev_free)
        self.assertEqual(self.host.available_size(), host_free)

    def test_a_short_prompt_holds_and_then_builds_its_hot_buffer(self):
        co, dev = self.co, self.dev
        free = dev.available_size()
        # 300 tokens: 75 rows on two pages; its buffer adds one page, held now.
        c, _, _ = self._request(1, 300)
        self.assertEqual(set(co._recv_buffer_hold), {1})
        self.assertEqual(dev.available_size(), free - 3 * C4)
        co.admit_request_direct(c)
        self.assertFalse(co._recv_buffer_hold)
        self.assertNotIn(1, co._resident)
        self.assertEqual(int(co.req_device_buffer_size[1]), self.PADDED)
        self.assertEqual(dev.available_size(), free - 3 * C4)  # the same rows
        buffer = co.req_to_device_buffer[1]
        self.assertTrue(bool((buffer > 0).all()) and bool((buffer < self.h0).all()))
        self.assertEqual(int(torch.unique(buffer).numel()), self.PADDED)
        self.assertTrue(co._skip_first_backup[1])
        co.spec_swap.allocate_scratch.assert_called_once_with(1)

    def test_an_aborted_prompt_gives_everything_back(self):
        co, dev = self.co, self.dev
        free, host_free = dev.available_size(), self.host.available_size()
        for rid, tokens in ((1, 300), (2, 1000)):
            req, locs, _ = self._request(rid, tokens)
            co.release_request(req)  # before admission: still in staging
            self.assertFalse(req.hisparse_staging)
            self.allocator.free(locs)  # release_kv_cache's free of the logical rows
            self.assertFalse(co._recv_buffer_hold)
            self.assertEqual(dev.available_size(), free)
            self.assertEqual(self.host.available_size(), host_free)
        co.paging.register.assert_not_called()

    def test_a_prompt_short_of_rows_moves_resident_pages_to_host(self):
        co, dev = self.co, self.dev
        reclaims = []

        def reclaim_device(need):
            reclaims.append(need)
            dev.free(taken[:need])
            return True

        co.reclaim_device = reclaim_device
        taken = dev.alloc(dev.available_size() - C4)  # one free page
        self._request(1, 1000)  # four pages
        self.assertEqual(reclaims, [4 * C4])

    def test_admission_without_paging_is_unchanged(self):
        # Stock HiSparse on a fake decode: a padded hot buffer, all misses.
        co = object.__new__(HiPageDSV4Coordinator)
        co.enable_resident, co.is_dsv4_hisparse = False, True
        co.compress_ratio, co.device_buffer_size = 4, self.BUFFER
        co.req_device_buffer_tokens = torch.zeros((1, 2, self.PADDED))
        co._skip_first_backup = [False] * 2
        co.spec_swap = mock.MagicMock()
        co.alloc_device_buffer = mock.MagicMock()
        co.prepopulate_prompt = mock.MagicMock()
        req = SimpleNamespace(
            rid="r",
            kv=SimpleNamespace(req_pool_idx=1, kv_allocated_len=4000),
            hisparse_staging=False,
        )
        co.admit_request_direct(req)
        co.alloc_device_buffer.assert_called_once_with(req)
        co.prepopulate_prompt.assert_not_called()
        self.assertTrue(
            bool((co.req_device_buffer_tokens[:, 1, : self.BUFFER] == -1).all())
        )


class TestPagedDSV4FakeDecodeQueue(CustomTestCase):
    """A fake-transfer decode server under HiPage admits by device rows: those
    free and those moving resident pages to host would free."""

    def _queue(self, enable_resident):
        from sglang.srt.disaggregation.decode import DecodePreallocQueue

        queue = object.__new__(DecodePreallocQueue)
        queue.scheduler = SimpleNamespace(
            enable_hisparse=True,
            hisparse_coordinator=SimpleNamespace(
                enable_resident=enable_resident, is_dsv4_hisparse=True
            ),
            last_batch=None,
        )
        queue.token_to_kv_pool_allocator = SimpleNamespace(
            full_available_size=lambda: 4000,
            logical_attn_allocator=SimpleNamespace(
                full_available_size=lambda: 9000, available_size=lambda: 9000
            ),
        )
        queue._need_space_for_single_req = lambda retractable: 0
        queue._active_reserved_tokens = lambda extra_reserved_reqs: 100
        queue._budgets_count_from_zero = lambda: False
        queue._uses_swa_tail_prealloc = lambda: True
        queue._retracted_token_counts = lambda: (0, None)
        return queue

    def test_the_budget_reads_device_rows_under_paging(self):
        self.assertEqual(self._queue(True)._allocatable_token_budgets(), 4000 - 100)
        # Stock HiSparse admits by the logical pool (the host holds the prompt).
        self.assertEqual(self._queue(False)._allocatable_token_budgets(), 9000 - 100)
        self.assertTrue(self._queue(True)._hisparse_paged())
        self.assertFalse(self._queue(False)._hisparse_paged())

    def _drain_blocks(self, attn_tp_size):
        queue = self._queue(True)
        drain = mock.Mock()
        queue.scheduler.hisparse_coordinator.run_deferred_releases = drain
        with mock.patch(
            "sglang.srt.disaggregation.decode.get_parallel",
            return_value=SimpleNamespace(attn_tp_size=attn_tp_size),
        ):
            queue._drain_paged_releases()
        drain.assert_called_once()
        return drain.call_args.kwargs["block"]

    def test_the_drain_waits_when_attention_tp_ranks_must_agree(self):
        # One rank (the DP-attention shape): release what has run, so the forward
        # in flight keeps overlapping.
        self.assertFalse(self._drain_blocks(1))
        # Several: each rank's GPU may be elsewhere, and the released rows decide
        # which requests every rank pre-allocates.
        self.assertTrue(self._drain_blocks(4))


class _Launch:
    """Records a Triton launch: kernel[grid](*args, **constexprs)."""

    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        return lambda *args, **kw: self.calls.append((grid, args, kw))


class TestPagedDSV4RowCache(CustomTestCase):
    def test_a_v4_row_is_copied_as_its_value_and_its_scale(self):
        from sglang.srt.managers import hipage_paging as hp
        from sglang.srt.mem_cache.hipage_layout import HiPageRowGeometry

        paging = object.__new__(HiPagePagingManager)
        paging._geo = HiPageRowGeometry(
            page_rows=C4,
            row_stride=PAGE_BYTES // C4,
            compress_ratio=4,
            row_copy="dsv4_split",
            rowcache_needs_prefetch=False,
        )
        paging._row = paging._geo.row_stride
        paging._rc_blocks = 2
        paging._layer_k = [0, 1]
        paging.gptrs = torch.zeros((2, 1), dtype=torch.int64)
        paging.rc_src = paging.rc_dst = torch.zeros((2, 8), dtype=torch.int32)
        paging.rc_total = torch.zeros((2, 1), dtype=torch.int32)
        split, linear = _Launch(), _Launch()
        with (
            mock.patch.object(hp.paging_kernels, "row_cache_copy_dsv4", split),
            mock.patch.object(hp.paging_kernels, "row_cache_copy", linear),
        ):
            paging._rc_copy(1, 1, inline=True)
        self.assertEqual(linear.calls, [])
        ((grid, args, kw),) = split.calls
        self.assertEqual(grid, (8,))
        self.assertEqual(args[1], 1)  # the layer's pointer column
        # 8-byte words: a page of 4680, a slot's 72 value words, scales from word 4608
        self.assertEqual(
            (kw["PAGE"], kw["PAGE_W"], kw["VAL_W"], kw["SCALE_OFF_W"], kw["TILE"]),
            (C4, PAGE_BYTES // 8, 576 // 8, C4 * 576 // 8, 128),
        )

    def test_the_resident_page_table_is_built_once_per_forward(self):
        built = []

        def table(*, page_table, mapping, seq_lens, page_size):
            built.append((page_table.data_ptr(), seq_lens.tolist(), page_size))
            return mapping[page_table.long() * page_size] // page_size

        coordinator = object.__new__(HiPageDSV4Coordinator)
        coordinator.page_size = C4
        coordinator._hs_pt_memo = None
        mapping = torch.arange(16 * C4, dtype=torch.int64) + 3 * C4
        coordinator.token_to_kv_pool_allocator = SimpleNamespace(
            full_to_hisparse_device_index_mapping=mapping
        )
        page_table = torch.tensor([[2, 5], [7, 0]], dtype=torch.int32)
        lens = torch.tensor([100, 30])
        owner, other = object(), object()
        with (
            mock.patch.object(hc, "resident_page_table", table),
            mock.patch.object(torch.cuda, "is_current_stream_capturing", lambda: False),
        ):
            first = coordinator.resident_page_table_for(page_table, lens, owner=owner)
            again = coordinator.resident_page_table_for(page_table, lens, owner=owner)
            coordinator.resident_page_table_for(page_table, lens, owner=other)
        self.assertIs(first, again)
        self.assertEqual(len(built), 2)
        self.assertEqual(built[0][1:], ([100, 30], C4))
        self.assertEqual(first.tolist(), [[5, 8], [10, 3]])


class _Host:
    """A V4 host pool that records how rows reach it."""

    page_size = C4

    def __init__(self):
        self.calls = []

    def alloc_paged_token_slots(self, table, allocated, rid, start, n):
        table[rid, start : start + n] = 10 * C4 + torch.arange(start, start + n)
        return table[rid, start : start + n]

    def backup_tokens_from_device_all_layer(self, host_locs, device_locs):
        self.calls.append(("rows", host_locs.tolist(), device_locs.tolist()))

    def backup_from_device_all_layer(self, pool, host_locs, device_locs, io_backend):
        self.calls.append(("pages", host_locs.tolist(), device_locs.tolist()))


class TestPagedDSV4Seal(CustomTestCase):
    def test_a_seal_from_inside_a_page_copies_its_head_by_rows(self):
        rid = 0
        req_to_token = torch.arange(4 * PAGE, dtype=torch.int32).unsqueeze(0)
        mapping = torch.arange(4 * C4 + 1, dtype=torch.int64) + 5 * C4
        host = _Host()
        paging = object.__new__(HiPagePagingManager)
        paging._check = True
        paging.stats = [0] * 5
        paging.register = mock.MagicMock()
        from sglang.srt.mem_cache.hipage_layout import HiPageRowGeometry

        paging._coordinator = SimpleNamespace(
            page_size=C4,
            hs_spec_res=False,
            hs_geo=HiPageRowGeometry(
                page_rows=C4, row_stride=585, compress_ratio=4, row_copy="dsv4_split"
            ),
            req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
            token_to_kv_pool_allocator=SimpleNamespace(
                full_to_hisparse_device_index_mapping=mapping
            ),
            mem_pool_host=host,
            mem_pool_device=None,
            req_to_host_pool=torch.full((1, 4 * C4), -1, dtype=torch.int64),
            req_to_host_pool_allocated_len=torch.zeros(1, dtype=torch.int64),
            _resident={
                rid: SimpleNamespace(kv=SimpleNamespace(kv_allocated_len=4 * 200))
            },
            _hs_staged_len={rid: 100},
        )
        paging.seal_all()  # rows [100, 192): the staged prefix ends inside page 1
        kinds = [c[0] for c in host.calls]
        self.assertEqual(kinds, ["rows", "pages"])
        _, head_host, head_dev = host.calls[0]
        self.assertEqual(head_host, [10 * C4 + r for r in range(100, 128)])
        self.assertEqual(head_dev, [5 * C4 + r for r in range(100, 128)])
        _, body_host, body_dev = host.calls[1]
        self.assertEqual(body_host, [10 * C4 + r for r in range(128, 192)])
        self.assertEqual(body_dev[0], 5 * C4 + 128)
        self.assertEqual(paging._coordinator._hs_staged_len[rid], 192)


if __name__ == "__main__":
    unittest.main()
