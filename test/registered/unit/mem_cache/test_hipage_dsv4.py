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
        def check(env=None, mode="null", backend="flashmla", draft=0, algo=None):
            with (
                mock.patch.dict(os.environ, env or {}),
                mock.patch(
                    "sglang.srt.runtime_context.get_disagg",
                    lambda: SimpleNamespace(disaggregation_mode=mode),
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
        # MTP (EAGLE with the NextN layer; NEXTN is its alias) is covered.
        check(draft=4, algo="EAGLE")
        check(draft=8, algo="NEXTN")
        for kwargs, what in (
            (dict(env={"SGLANG_HISPARSE_PAGED_EXCLUSIVE": "1"}), "EXCLUSIVE"),
            (dict(env={"SGLANG_HISPARSE_PAGED_SHORT_RESIDENT": "1"}), "SHORT_RESIDENT"),
            (dict(mode="decode"), "PD"),
            (dict(mode="decode", draft=4, algo="EAGLE"), "PD"),
            (dict(backend="flashmla_mega"), "flashmla_mega"),
            (dict(backend="trtllm"), "trtllm"),
            (
                dict(env={"SGLANG_HISPARSE_PAGED_EXCLUSIVE": "1"}, draft=4),
                "EXCLUSIVE",
            ),
            (
                dict(env={"SGLANG_RAGGED_VERIFY_MODE": "compact"}, draft=4),
                "compact",
            ),
            (dict(algo="DSPARK"), "DSPARK"),
            (dict(draft=4, algo="DSPARK"), "DSPARK"),
            (dict(draft=4, algo="UNO"), "UNO"),
            (dict(draft=4, algo="DFLASH"), "DFLASH"),
            (dict(draft=9, algo="EAGLE"), "9 draft tokens"),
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
        coordinator.spec_swap = SimpleNamespace(enabled=False)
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


class TestPagedDSV4SpecResidency(CustomTestCase):
    """Paged residency with MTP: before a verify, every resident request's rows
    up to those its allocated tokens complete (kv_allocated_len // 4, reserved
    ahead) get device rows mirrored page for page, so the verify writes them
    through the map in place."""

    RID = 1
    FRAMES = 32

    def _coordinator(self, staged_rows, ratio=4):
        cls = HiPageDSV4Coordinator if ratio == 4 else hc.HiPageCoordinator
        c = object.__new__(cls)
        c.page_size = C4
        c.compress_ratio = ratio
        c.is_dsv4_hisparse = ratio == 4
        c.hs_geo = SimpleNamespace(compress_ratio=ratio)
        c.enable_resident = True
        c.hs_el = None  # no band
        c.reclaim_device = mock.MagicMock(return_value=True)
        c.paging = SimpleNamespace(
            step=lambda: None,
            _check=True,
            num_device_pages=self.FRAMES,
            host_row0=self.FRAMES * C4,
            evictable=torch.zeros(self.FRAMES, dtype=torch.bool),
            registered_len={},
        )
        req_to_token = torch.zeros((2, 8 * PAGE), dtype=torch.int32)
        req_to_token[self.RID] = torch.arange(8 * PAGE, 16 * PAGE)  # pages 8..15
        req_to_token[0] = torch.arange(16 * PAGE, 24 * PAGE)  # pages 16..23
        c.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token)
        mapping = torch.zeros(24 * PAGE + 1, dtype=torch.int64)
        dev = PagedTokenToKVPoolAllocator(
            self.FRAMES * C4, C4, torch.uint8, "cpu", None, need_sort=False
        )
        dev.use_triton_kernels = False  # CPU tensors
        dev.alloc(C4)  # a page someone else holds: the request's are not 1, 2...
        c._hs_dev_len = {}
        for rid in (self.RID, 0):  # both requests' prefill rows, page-aligned
            prefill = dev.alloc(-(-staged_rows // C4) * C4)
            logical = req_to_token[rid, 0 : ratio * staged_rows : ratio].long() // ratio
            mapping[logical] = prefill[:staged_rows]
            c._hs_dev_len[rid] = staged_rows
        c.token_to_kv_pool_allocator = SimpleNamespace(
            hisparse_attn_allocator=dev, full_to_hisparse_device_index_mapping=mapping
        )
        c._hs_arange_page = torch.arange(C4)
        c._hs_spec_steps = [0, 0, 0]
        c.hs_spec_reclaims = [0, 0]
        c._resident = {}
        return c, dev, mapping

    def _req(self, rid, allocated, committed):
        return SimpleNamespace(
            kv=SimpleNamespace(
                req_pool_idx=rid,
                kv_allocated_len=allocated,
                kv_committed_len=committed,
            )
        )

    def _rows(self, c, mapping, end, ratio=4, rid=RID):
        r2t = c.req_to_token_pool.req_to_token
        return mapping[r2t[rid, 0 : ratio * end : ratio].long() // ratio]

    def _assert_mirrored(self, slots):
        # Row p sits at p % 64 of its page, and all rows of a page share one frame.
        p = torch.arange(len(slots))
        self.assertTrue(bool((slots % C4 == p % C4).all()))
        frames = slots // C4
        for page in range(-(-len(slots) // C4)):
            self.assertEqual(len(set(frames[page * C4 : (page + 1) * C4].tolist())), 1)
        self.assertEqual(len(set(frames.tolist())), -(-len(slots) // C4))

    def test_rows_are_mirrored_page_for_page(self):
        """kv_allocated_len not a multiple of 4: only the rows it completes. The
        rest of the page that holds row L - 1 first, then whole new pages."""
        c, dev, mapping = self._coordinator(staged_rows=70)
        req = self._req(self.RID, allocated=4 * 150 + 3, committed=4 * 70 + 2)
        c._resident[self.RID] = req
        other = self._req(0, allocated=4 * 9, committed=4 * 9)  # buffered
        batch = SimpleNamespace(reqs=[other, req])
        free = dev.available_size()
        self.assertEqual(c._hs_spec_res_prepare(batch), [1])
        self.assertEqual(c._hs_dev_len[self.RID], 150)
        self.assertEqual(free - dev.available_size(), C4)  # rows [128, 150): one page
        slots = self._rows(c, mapping, 150)
        self._assert_mirrored(slots)
        # Rows past the allocated tokens' last complete row stay unmapped.
        self.assertEqual(int(self._rows(c, mapping, 151)[150]), 0)
        # Next round: rows [150, 192) in the open page, [192, 200) on a new one.
        req.kv.kv_committed_len, req.kv.kv_allocated_len = 4 * 150, 4 * 200 + 1
        free = dev.available_size()
        c._hs_spec_res_prepare(batch)
        self.assertEqual(c._hs_dev_len[self.RID], 200)
        self.assertEqual(free - dev.available_size(), C4)
        later = self._rows(c, mapping, 200)
        self.assertTrue(torch.equal(later[:150], slots))  # earlier rows stay
        self._assert_mirrored(later)
        # Nothing new reserved: nothing moves.
        free = dev.available_size()
        c._hs_spec_res_prepare(batch)
        self.assertEqual(dev.available_size(), free)

    def test_two_requests_each_get_whole_pages(self):
        """Requests of one verify batch take whole pages each: the rest of a
        request's last new page is its next round's partial page."""
        c, dev, mapping = self._coordinator(staged_rows=70)
        reqs = [
            self._req(rid, allocated=4 * (130 + 7 * rid) + 1, committed=4 * 70)
            for rid in (0, self.RID)
        ]
        c._resident = {q.kv.req_pool_idx: q for q in reqs}
        batch = SimpleNamespace(reqs=reqs)
        self.assertEqual(c._hs_spec_res_prepare(batch), [0, 1])
        for q in reqs:
            q.kv.kv_allocated_len += 4 * 64
        c._hs_spec_res_prepare(batch)
        slots = [
            self._rows(c, mapping, q.kv.kv_allocated_len // 4, rid=q.kv.req_pool_idx)
            for q in reqs
        ]
        for one in slots:
            self._assert_mirrored(one)
        # No device row is shared between the two requests.
        both = torch.cat(slots)
        self.assertEqual(len(set(both.tolist())), both.numel())

    def test_ratio_one_maps_tokens_as_before(self):
        """DSA (ratio 1): positions are tokens, E is kv_allocated_len."""
        c, dev, mapping = self._coordinator(staged_rows=70, ratio=1)
        req = self._req(self.RID, allocated=192, committed=70)
        c._resident[self.RID] = req
        c._hs_spec_res_prepare(SimpleNamespace(reqs=[req]))
        self.assertEqual(c._hs_dev_len[self.RID], 192)
        self._assert_mirrored(self._rows(c, mapping, 192, ratio=1))

    def test_check_refuses_a_verify_into_a_registered_page(self):
        """SGLANG_HISPARSE_PAGED_CHECK: a row a verify may write (from the
        committed rows on) must not sit in a registered frame."""
        c, dev, mapping = self._coordinator(staged_rows=70)
        req = self._req(self.RID, allocated=4 * 150, committed=4 * 129)
        c._resident[self.RID] = req
        batch = SimpleNamespace(reqs=[req])
        c._hs_spec_res_prepare(batch)  # rows [129, 150) are in an open page
        # A seal that counted the allocated length would register that page.
        frame = int(self._rows(c, mapping, 150)[140]) // C4
        c.paging.evictable[frame] = True
        with self.assertRaisesRegex(RuntimeError, "unregistered device pages"):
            c._hs_spec_res_prepare(batch)
        c.paging.evictable[frame] = False
        c.paging.registered_len[self.RID] = 192
        with self.assertRaisesRegex(RuntimeError, "unregistered device pages"):
            c._hs_spec_res_prepare(batch)
        c.paging.registered_len[self.RID] = 128
        c._hs_spec_res_prepare(batch)

    def test_sealable_end_stops_at_the_committed_rows(self):
        """Under MTP a page holding rows a verify may rewrite (at or above the
        committed length) is never sealed: it may not be registered, copied to
        host or evicted."""
        c = object.__new__(HiPageDSV4Coordinator)
        c.page_size = C4
        c.hs_spec_res = True
        c.hs_geo = SimpleNamespace(compress_ratio=4)
        paging = object.__new__(HiPagePagingManager)
        paging._coordinator = c
        req = self._req(self.RID, allocated=4 * 200 + 3, committed=4 * 129 + 2)
        self.assertEqual(paging.sealable_end(req), 128)
        c.hs_spec_res = False  # without MTP: below the page being written
        self.assertEqual(paging.sealable_end(req), 192)

    def test_scratch_takes_device_pages_not_a_band(self):
        """V4's range lends no band: a request's swap scratch comes from the device
        pool's free pages, after moving resident pages to host if they are short."""
        allocator = mock.MagicMock()
        allocator.hisparse_attn_allocator.available_size.return_value = 0
        allocator.hisparse_attn_allocator.alloc.side_effect = lambda n: torch.arange(
            C4, C4 + n
        )
        coordinator = SimpleNamespace(
            hs_spec_res=True,
            hs_el={"ik": None, "kv": None},
            token_to_kv_pool_allocator=allocator,
            reclaim_device=mock.MagicMock(return_value=True),
            hs_spec_reclaims=[0, 0],
        )
        spec = object.__new__(hc.HiPageSpecSwapManager)
        spec._coordinator = coordinator
        spec.enabled = True
        spec.is_dsv4 = True
        spec.scratch_capacity = 2 * C4
        spec._scratch_reqs = set()
        spec._spare_scratch = []
        spec.req_to_scratch = torch.zeros((3, 2, 2 * C4), dtype=torch.int32)
        spec.allocate_scratch(1)
        allocator._hs_el_alloc_below_or_evict.assert_not_called()
        coordinator.reclaim_device.assert_called_once_with(2 * C4)
        self.assertTrue(
            bool((spec.req_to_scratch[:, 1] == torch.arange(C4, 3 * C4)).all())
        )
        # A range that lends a band (DSA) keeps its scratch below the band.
        coordinator.hs_el = {"ik": object(), "kv": None}
        allocator._hs_el_alloc_below_or_evict.side_effect = lambda n: torch.arange(n)
        spec.allocate_scratch(0)
        allocator._hs_el_alloc_below_or_evict.assert_called_once_with(2 * C4)

    def test_scratch_is_taken_with_the_request_slot(self):
        """Admission charges a request's scratch; it is allocated with the request
        slot (before its buffer hold), not at staging, so nothing admitted
        meanwhile can take its rows."""
        coordinator = object.__new__(HiPageDSV4Coordinator)
        coordinator.spec_swap = mock.MagicMock()
        coordinator.allocate_spec_scratch([3, 5])
        self.assertEqual(
            coordinator.spec_swap.allocate_scratch.call_args_list,
            [mock.call(3), mock.call(5)],
        )

    def _staging_coordinator(self, check=True):
        c = object.__new__(HiPageDSV4Coordinator)
        c.compress_ratio = 4
        c.device_buffer_size = 128  # a prompt of up to 512 tokens stays buffered
        c.is_dsv4_hisparse = True
        c.enable_resident = True
        c.hs_spec_res = True
        c.hs_short_resident = False
        c.paging = SimpleNamespace(_check=check)
        c._recv_buffer_hold = None
        c._reclaim_for_buffer = lambda req: None
        c.built = []
        c.alloc_device_buffer = lambda req: c.built.append(("buffered", req.rid))
        c._make_resident = lambda req: c.built.append(("resident", req.rid))
        return c

    def _stage(self, c, prompt, allocated):
        req = SimpleNamespace(
            rid="r",
            kv=SimpleNamespace(req_pool_idx=self.RID, kv_allocated_len=allocated),
            full_untruncated_fill_ids=[0] * prompt,
        )
        c._place_ready_req(req)

    def test_check_staging_keeps_the_hold_decision(self):
        """Under CHECK, staging asserts that the buffered/resident decision made on
        the prompt at the request slot (the buffer hold) still holds with the
        allocated length."""
        for prompt, allocated, kind in (
            (512, 512, "buffered"),  # 128 rows: fits the buffer
            (513, 515, "buffered"),  # still 128 rows
            (516, 516, "resident"),  # 129 rows
            (1000, 1003, "resident"),
        ):
            with self.subTest(prompt=prompt, allocated=allocated):
                c = self._staging_coordinator()
                self._stage(c, prompt, allocated)
                self.assertEqual(c.built, [(kind, "r")])
        for prompt, allocated in ((512, 516), (509, 520)):
            with self.subTest(prompt=prompt, allocated=allocated):
                c = self._staging_coordinator()
                with self.assertRaisesRegex(RuntimeError, "held as buffered/resident"):
                    self._stage(c, prompt, allocated)
                self.assertEqual(c.built, [])
        # Without CHECK the decision is the allocated length's, unchecked.
        c = self._staging_coordinator(check=False)
        self._stage(c, 512, 516)
        self.assertEqual(c.built, [("resident", "r")])

    def test_v4_paged_decode_prep_refuses_speculative_decoding(self):
        """A verify binds its rows in prepare_verify: V4's paged decode prep must
        never run under speculative decoding."""
        c = object.__new__(HiPageDSV4Coordinator)
        c.enable_resident = True
        c.compress_ratio = 4
        c._resident = {}
        seq = torch.tensor([517])  # closes no row: nothing to map
        args = (seq, torch.tensor([7]), torch.tensor([self.RID]), seq, seq.new([1]))
        c.spec_swap = SimpleNamespace(enabled=True)
        with self.assertRaisesRegex(AssertionError, "ran under speculative decoding"):
            c._map_resident_batch(*args)
        c.spec_swap = SimpleNamespace(enabled=False)
        self.assertTrue(c._map_resident_batch(*args))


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
