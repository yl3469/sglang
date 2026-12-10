"""HiPage (SGLANG_HISPARSE_PAGED) on MiniMax-M3.1's packed NVFP4 main KV pool.

A page row holds a 128-token page's K, K scale, V and V scale; MSA-v1 attention
reads a request's 16 selected blocks as whole pages through a page table. HiPage
puts every layer's device page rows, each followed by its host page rows, in one
address range, so a map entry at or above host_row0 names a host page that
attention reads in place. These cases check, on CPU with a stand-in for the CUDA
address range, the range's layout and the views attention gets, the host pool over
the range, the allocator, the coordinator's page translation for resident
requests, the stock page backups it leaves to paging, and the refusals.
"""

import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.managers import hipage_coordinator as hc
from sglang.srt.managers import hisparse_coordinator as hsc
from sglang.srt.managers.hipage_coordinator import (
    HiPageM3Coordinator,
    HiPageM31Coordinator,
    _HiPageNvfp4Host,
    check_minimax31_paged_supported,
)
from sglang.srt.mem_cache.allocator.hipage import HiPageM31TokenToKVPoolAllocator
from sglang.srt.mem_cache.hipage_layout import HiPageRowGeometry
from sglang.srt.mem_cache.minimax_m3_nvfp4_pool import MiniMaxM3Nvfp4KVPool
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

P = 128
ROW = 18432  # one head: K 8192 + K scale 1024 + V 8192 + V scale 1024
ITEM = ROW // P  # 144 B: a row's stride in address arithmetic
SIZE = 4 * P  # device tokens of the main pool
RATIO = 4
LAYERS = 3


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

    def layers_view(self, nbytes):
        return self.mem[:, :nbytes]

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


def _pool(paged=True, head_num=1):
    ids = list(range(LAYERS))
    with mock.patch.dict(os.environ, {"SGLANG_HISPARSE_PAGED": "1" if paged else ""}):
        return MiniMaxM3Nvfp4KVPool(
            size=SIZE,
            page_size=P,
            dtype=torch.float8_e4m3fn,
            head_num=head_num,
            head_dim=128,
            idx_head_dim=128,
            dense_layer_ids=[],
            sparse_layer_ids=ids,
            disable_value_sparse_layer_ids=ids,
            device="cpu",
            start_layer=0,
            end_layer=LAYERS,
            enable_hisparse=True,
            host_to_device_ratio=RATIO,
        )


def _host(main):
    return _HiPageNvfp4Host(
        main.get_device_pool_infos()[0].buffer_info,
        page_size=P,
        device_capacity_tokens=main.size,
        start_layer=main.start_layer,
        end_layer=main.end_layer,
        host_to_device_ratio=RATIO,
        hs_device_pool=main,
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


class TestPagedNvfp4Pool(_PoolCase):
    def test_page_rows_and_host_pages_share_one_range(self):
        from sglang.srt.mem_cache.hipage_memory_pool import HiPageNvfp4MainKVPool

        main = _pool().main_pool
        self.assertIsInstance(main, HiPageNvfp4MainKVPool)
        fam = main._hs_va
        self.assertEqual((fam.layer_num, fam.item, fam.page), (LAYERS, ITEM, P))
        self.assertEqual(fam.h0 % P, 0)
        self.assertGreaterEqual(fam.h0, (SIZE + P) // P * P)
        # Host rows for the host pool: the logical pool and its padding page.
        self.assertEqual(fam.host_rows, (SIZE * RATIO // P + 1) * P)
        unified_pages = (fam.h0 + fam.host_rows) // P
        for layer in range(LAYERS):
            # Device page rows first: the writers' and the swap-in's rows are a prefix.
            rows = main.rows[layer]
            self.assertEqual(tuple(rows.shape), (main.num_pages, ROW))
            self.assertEqual(rows.data_ptr(), fam.view(layer, 1).data_ptr())
            self.assertEqual(main.slab[layer].data_ptr(), rows.data_ptr())
            # Attention's views reach every page of the range, device and host.
            for buf in (main.k_buffer, main.v_buffer):
                self.assertEqual(buf[layer].shape[0], unified_pages)
            self.assertEqual(main.k_buffer[layer].data_ptr(), rows.data_ptr())
            self.assertEqual(main.hs_layer_ptrs()[layer], [rows.data_ptr()])
        geo = main.hs_paged_geometry()
        self.assertEqual(
            (geo.page_rows, geo.row_stride, geo.compress_ratio, geo.row_copy),
            (P, ITEM, 1, "none"),
        )
        self.assertEqual(geo.tensors_per_layer, 1)
        el = main._hs_el
        self.assertIsNone(el["ik"])
        self.assertTrue(el["pinned"])
        self.assertEqual((el["k_min"], el["k_max"], el["row"]), (SIZE, SIZE, ITEM))

    def test_attention_reads_a_host_slot_as_its_host_page(self):
        main = _pool().main_pool
        fam = main._hs_va
        host = main.hs_host_region()
        self.assertEqual(tuple(host.shape), (LAYERS, fam.host_rows // P, ROW))
        layer, host_page = 1, 3
        # The page row of host page 3: its K bytes 7, its V bytes 9.
        k_off, v_off = 0, 8192 + 1024
        host[layer, host_page, k_off : k_off + 8192] = 7
        host[layer, host_page, v_off : v_off + 8192] = 9
        # A map entry h0 + s (s = 3 * 128 + r) names page (h0 + s) // 128.
        page = (fam.h0 + host_page * P + 5) // P
        self.assertTrue(bool((main.k_buffer[layer][page] == 7).all()))
        self.assertTrue(bool((main.v_buffer[layer][page] == 9).all()))
        self.assertFalse(bool((main.k_buffer[0][page] == 7).any()))
        # Writers address device pages only.
        main.set_quantized_kv_buffer(
            layer,
            torch.tensor([P + 2]),
            torch.full((1, 1, 64), 5, dtype=torch.uint8),
            torch.full((1, 1, 64), 6, dtype=torch.uint8),
            torch.full((1, 1, 8), 1, dtype=torch.uint8),
            torch.full((1, 1, 8), 2, dtype=torch.uint8),
        )
        self.assertTrue(bool((main.rows[layer][1, 2 * 64 : 3 * 64] == 5).all()))

    def test_paged_off_builds_the_stock_pool(self):
        from sglang.srt.mem_cache.hisparse_memory_pool import (
            HiSparseMiniMaxM3Nvfp4MainKVPool,
        )

        self.assertIs(
            type(_pool(paged=False).main_pool), HiSparseMiniMaxM3Nvfp4MainKVPool
        )

    def test_more_than_one_kv_head_is_refused_before_mapping(self):
        with self.assertRaisesRegex(ValueError, "MiniMax-M3.1 .*2 KV heads"):
            _pool(head_num=2)

    def test_host_pool_over_the_range(self):
        main = _pool().main_pool
        fam = main._hs_va
        host = _host(main)
        self.assertEqual(host.size, fam.host_rows)
        self.assertEqual(host.page_num, fam.host_rows // P)
        for layer in range(LAYERS):
            # Host page p is page row (h0 + 128 p) / 128 of the layer's region.
            self.assertEqual(
                host.layer_rows(layer).data_ptr(),
                main.k_buffer[layer][fam.h0 // P].data_ptr(),
            )
        slots = host.alloc(2 * P)  # whole pages
        self.assertEqual(host.available_size(), host.size - 2 * P)
        host.free(slots)
        self.assertEqual(host.available_size(), host.size)
        # A seal's head (rows past the staged prefix of one page) copies that whole
        # page row again: its bytes are scattered over the row.
        main.rows[2][1].copy_(torch.arange(ROW, dtype=torch.int64).to(torch.uint8))
        host.backup_tokens_from_device_all_layer(
            torch.tensor([3 * P + 100, 3 * P + 101]),
            torch.tensor([P + 100, P + 101]),
        )
        self.assertTrue(torch.equal(host.layer_rows(2)[3], main.rows[2][1]))
        self.assertTrue(
            torch.equal(
                main.k_buffer[2][fam.h0 // P + 3].flatten()[:8], main.rows[2][1][:8]
            )
        )

    def test_the_allocator_takes_the_range_and_copies_whole_pages(self):
        pool = _pool()
        allocator = HiPageM31TokenToKVPoolAllocator(
            SIZE,
            P,
            torch.float8_e4m3fn,
            "cpu",
            pool,
            need_sort=False,
            host_to_device_ratio=RATIO,
        )
        el = allocator._hs_el
        self.assertIs(el, pool.main_pool._hs_el)
        self.assertEqual(el["log_max_page"], allocator.logical_attn_allocator.num_pages)
        self.assertEqual(el["dev_max_page"], SIZE // P)
        self.assertEqual(allocator.available_size(), SIZE)
        main = pool.main_pool
        main.rows[1][1].fill_(4)
        allocator.hs_copy_rows(
            P + torch.arange(P, dtype=torch.int64), 3 * P + torch.arange(P)
        )
        self.assertTrue(bool((main.rows[1][3] == 4).all()))


class _Redirects:
    """Paging as the swap-in sees it: records the tables it redirects and moves
    host page 1 of the range into device frame 2."""

    def __init__(self, h0):
        self.h0 = h0
        self.redirected = []

    def redirect(self, rows, layer):
        self.redirected.append((rows.clone(), layer))
        out = rows.clone()
        moved = (rows >= self.h0 + P) & (rows < self.h0 + 2 * P)
        out[moved] = rows[moved] - (self.h0 + P) + 2 * P
        return out


def _translate_reference(
    *,
    top_k_blocks,
    req_pool_indices,
    seq_lens,
    resident,
    req_to_token,
    mapping,
    num_real_reqs,
    page_size,
):
    out = torch.full(top_k_blocks.shape, -2, dtype=torch.int32)
    for row in range(min(int(num_real_reqs[0]), req_pool_indices.numel())):
        rid = int(req_pool_indices[row])
        if not int(resident[rid]):
            continue
        for lane, block in enumerate(top_k_blocks[row].tolist()):
            ok = block >= 0 and block * page_size < int(seq_lens[row])
            out[row, lane] = (
                int(mapping[int(req_to_token[rid, block * page_size])]) if ok else -1
            )
    return out


class TestPagedNvfp4SwapIn(CustomTestCase):
    def _coordinator(self):
        coordinator = object.__new__(HiPageM31Coordinator)
        coordinator.enable_resident = True
        coordinator.page_size = P
        coordinator.req_resident = torch.tensor([0, 1, 0, 1], dtype=torch.int8)
        context = 8 * P
        coordinator.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.arange(4 * context, dtype=torch.int32).view(4, context)
        )
        h0 = 4096
        mapping = torch.arange(4 * context + 1, dtype=torch.int64) + 10 * P
        # slot 1: its block 0 on host page 1 (moved to frame 2 by the redirect),
        # its block 2 on host page 5 (read in place)
        mapping[context : context + P] = h0 + P + torch.arange(P)
        mapping[context + 2 * P : context + 3 * P] = h0 + 5 * P + torch.arange(P)
        coordinator.token_to_kv_pool_allocator = SimpleNamespace(
            full_to_hisparse_device_index_mapping=mapping
        )
        coordinator.num_real_reqs = torch.tensor([2], dtype=torch.int32)
        coordinator.mem_pool_device = SimpleNamespace(start_layer=0)
        coordinator.paging = _Redirects(h0)
        return coordinator, mapping, context, h0

    def test_resident_blocks_become_their_pages(self):
        coordinator, mapping, context, h0 = self._coordinator()
        req_pool_indices = torch.tensor([0, 1, 3])  # buffered, resident, padding
        seq_lens = torch.tensor([3 * P, 2 * P + 5, 6 * P])
        top_k = torch.tensor(
            [[0, 1, -1, 2], [0, 2, 3, -1], [0, 1, 2, 3]], dtype=torch.int32
        )
        seen = []

        def stock_swap_in(rpi, lens, blocks, layer_id):
            seen.append(lens.clone())
            # buffered rows: their hot pages; every other row: the kernel's -1
            pages = torch.full(blocks.shape, -1, dtype=torch.int32)
            pages[0] = torch.tensor([40, 41, -1, 42])
            return blocks, pages, blocks >= 0

        with (
            mock.patch.object(
                hsc.HiSparseCoordinator,
                "swap_in_selected_nvfp4_pages",
                lambda self, *a: stock_swap_in(*a),
            ),
            mock.patch.object(
                hc,
                "mask_resident_seq_lens",
                lambda *, seq_lens, req_pool_indices, resident: torch.where(
                    resident[req_pool_indices].bool(), 0, seq_lens
                ),
            ),
            mock.patch.object(
                hc, "translate_resident_block_rows", _translate_reference
            ),
        ):
            blocks, pages, valid = coordinator.swap_in_selected_nvfp4_pages(
                req_pool_indices, seq_lens, top_k, 2
            )
        # The stock swap-in sees resident request slots with length zero (the
        # padding row repeats a resident slot).
        ((lens,),) = [seen]
        self.assertEqual(lens.tolist(), [3 * P, 0, 0])
        # Buffered row: the stock answer.
        self.assertEqual(pages[0].tolist(), [40, 41, -1, 42])
        self.assertEqual(valid[0].tolist(), [True, True, False, True])
        # Resident row: block 0 moved into device frame 2, block 2 read in place
        # from host page row (h0 + 5 * 128) / 128, block 3 past the length.
        self.assertEqual(pages[1, :2].tolist(), [2, (h0 + 5 * P) // P])
        self.assertEqual(valid[1].tolist(), [True, True, False, False])
        # Padding row (past num_real_reqs): as the stock swap-in left it.
        self.assertEqual(pages[2].tolist(), [-1] * 4)
        self.assertEqual(valid[2].tolist(), (top_k[2] >= 0).tolist())
        ((rows, layer),) = coordinator.paging.redirected
        self.assertEqual(layer, 2)
        self.assertEqual(rows[2].tolist(), [-2] * 4)

    def test_stock_hisparse_is_unchanged(self):
        coordinator, _, _, _ = self._coordinator()
        coordinator.enable_resident = False
        sentinel = object()
        with mock.patch.object(
            hsc.HiSparseCoordinator,
            "swap_in_selected_nvfp4_pages",
            lambda self, *a: sentinel,
        ):
            self.assertIs(
                coordinator.swap_in_selected_nvfp4_pages(None, None, None, 0),
                sentinel,
            )
        self.assertEqual(coordinator.paging.redirected, [])


class TestPagedNvfp4Backups(CustomTestCase):
    def test_completed_pages_of_resident_requests_are_left_to_paging(self):
        from sglang.srt.managers.hisparse_nvfp4 import HiSparseNvfp4HotPages

        coordinator = object.__new__(HiPageM31Coordinator)
        coordinator.nvfp4_pages = HiSparseNvfp4HotPages(
            layer_num=1,
            max_num_reqs=4,
            host_table_width=16 * P,
            device_buffer_size=16 * P,
            device="cpu",
        )
        coordinator._skip_first_backup = [False] * 4
        coordinator._resident = {1: object()}
        coordinator.hs_exclusive = False
        planned = []
        coordinator.nvfp4_pages.plan_page_backups = lambda seq, rpi, skip: (
            planned.append(list(skip)) or []
        )
        # both requests just completed a page (seq_len - 1 = a page multiple)
        coordinator._nvfp4_backup_completed_pages(
            torch.tensor([2 * P + 1, 3 * P + 1]), torch.tensor([0, 1])
        )
        self.assertEqual(planned, [[False, True]])


class TestPagedNvfp4Refusals(CustomTestCase):
    def test_what_paged_minimax31_does_not_cover_yet(self):
        from sglang.srt import runtime_context

        no_pd = SimpleNamespace(disaggregation_mode=None)
        no_spec = SimpleNamespace(speculative_algorithm=None)
        cases = (
            ({}, SimpleNamespace(speculative_algorithm="DSPARK"), no_pd, "speculative"),
            ({"SGLANG_HISPARSE_PAGED_EXCLUSIVE": "1"}, no_spec, no_pd, "EXCLUSIVE"),
            (
                {"SGLANG_HISPARSE_PAGED_ROWCACHE_ROWS": "1024"},
                no_spec,
                no_pd,
                "ROWCACHE",
            ),
            ({}, no_spec, SimpleNamespace(disaggregation_mode="decode"), "PD"),
        )
        for env, spec, disagg, what in cases:
            with self.subTest(what=what):
                with (
                    mock.patch.dict(os.environ, env),
                    mock.patch.object(runtime_context, "get_disagg", lambda: disagg),
                    mock.patch.object(runtime_context, "get_spec", lambda: spec),
                    mock.patch.object(torch.cuda, "is_available", lambda: True),
                    mock.patch.object(torch.version, "hip", None),
                    self.assertRaisesRegex(ValueError, f"MiniMax-M3.1 .*{what}"),
                ):
                    check_minimax31_paged_supported(num_draft_tokens=0)
        with (
            mock.patch.object(runtime_context, "get_disagg", lambda: no_pd),
            mock.patch.object(runtime_context, "get_spec", lambda: no_spec),
            mock.patch.object(torch.cuda, "is_available", lambda: True),
            mock.patch.object(torch.version, "hip", None),
        ):
            check_minimax31_paged_supported(num_draft_tokens=0)

    def test_the_coordinator_class_follows_the_allocator(self):
        allocator = object.__new__(HiPageM31TokenToKVPoolAllocator)
        with mock.patch.dict(os.environ, {"SGLANG_HISPARSE_PAGED": "1"}):
            self.assertIs(hc.hisparse_coordinator_cls(allocator), HiPageM31Coordinator)
            self.assertNotIsInstance(HiPageM31Coordinator, HiPageM3Coordinator)

    def test_paging_refuses_the_row_cache_without_a_row_copy(self):
        from sglang.srt.managers import hipage_paging as hp

        geo = HiPageRowGeometry(
            page_rows=P,
            row_stride=ITEM,
            compress_ratio=1,
            row_copy="none",
            rowcache_needs_prefetch=False,
        )
        coordinator = SimpleNamespace(
            device="cpu",
            page_size=P,
            hs_geo=geo,
            mem_pool_device=SimpleNamespace(
                _hs_va=SimpleNamespace(
                    layer_num=2, host_rows=8 * P, host_row0=lambda r: 16 * P
                ),
                hs_layer_ptrs=lambda: [[1000], [2000]],
            ),
            hs_el=dict(k_min=4 * P, k_max=4 * P),
            token_to_kv_pool_allocator=SimpleNamespace(hs_logical_rows=lambda: 16 * P),
            _is_shared_index_layer=[False, False],
            enable_prefetch=False,
        )
        with (
            mock.patch.object(
                hp,
                "device_module",
                SimpleNamespace(Stream=lambda: None, Event=lambda: None),
            ),
            mock.patch.object(torch.Tensor, "pin_memory", lambda self: self),
            mock.patch.dict(
                os.environ, {"SGLANG_HISPARSE_PAGED_ROWCACHE_ROWS": "1024"}
            ),
            self.assertRaisesRegex(RuntimeError, "no row copy"),
        ):
            hp.HiPagePagingManager(coordinator)

    def test_msa_v1_captures_one_decode_graph_under_hipage(self):
        from sglang.srt.layers.attention.minimax_sparse.msa_v1_backend import (
            MiniMaxMSAV1AttnBackend,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode

        backend = object.__new__(MiniMaxMSAV1AttnBackend)
        backend.hisparse_coordinator = SimpleNamespace(enable_resident=True)
        self.assertIsNone(backend.get_decode_graph_variants(ForwardMode.DECODE, 1))


if __name__ == "__main__":
    unittest.main(verbosity=3)
