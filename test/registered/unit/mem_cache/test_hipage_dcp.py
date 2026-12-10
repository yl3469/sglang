"""HiPage under a split context (SGLANG_HISPARSE_PAGED_DCP, Kimi-K3.1 under --dcp-size):
the allocator hands out widened slots and mirrors each GPU's rows page by page, the pool
translates widened slots to widened slots of its own rows, a decode step opens a row for
the requests whose new position is shard 0's, the ledger's admission numbers depend on
nothing a single GPU's pending work can move, and what the split does not cover is
refused at startup."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.arg_groups.hisparse_hook import validate_hisparse_dcp
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.managers import hipage_coordinator as hc
from sglang.srt.managers.hipage_coordinator import HiPageCoordinator
from sglang.srt.mem_cache import hipage_shard
from sglang.srt.mem_cache.allocator.hipage import HiPageTokenToKVPoolAllocator
from sglang.srt.mem_cache.hipage_ledger import HiPageLedger
from sglang.srt.mem_cache.hipage_memory_pool import HiPageDSATokenToKVPool
from sglang.srt.mem_cache.hipage_shard import HiPageShardView
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

P = 4  # rows per page
N = 4  # shards
SPAN = P * N
DEVICE_ROWS = 16 * P


def _pool(shard: HiPageShardView, pinned: bool = True) -> HiPageDSATokenToKVPool:
    pool = object.__new__(HiPageDSATokenToKVPool)
    pool._hs_el = {"k_max": DEVICE_ROWS, "pinned": pinned}
    pool.hs_shard = shard
    pool.full_to_hisparse_device_index_mapping = None
    return pool


def _allocator(shard: HiPageShardView) -> HiPageTokenToKVPoolAllocator:
    pool = _pool(shard)

    def limits(allocator):
        allocator._hs_el.update(dev_max_page=1 << 30, log_max_page=1 << 30)

    with patch.object(HiPageTokenToKVPoolAllocator, "_hs_el_init_limits", limits):
        allocator = HiPageTokenToKVPoolAllocator(
            size=DEVICE_ROWS,
            page_size=P,
            dtype=torch.float8_e4m3fn,
            device="cpu",
            kvcache=pool,
            need_sort=False,
            host_to_device_ratio=2,
        )
    # CPU tensors: the torch paths of the two paged allocators.
    allocator.logical_attn_allocator.use_triton_kernels = False
    allocator.hisparse_attn_allocator.use_triton_kernels = False
    return allocator


def _extend(allocator, start: int, end: int, last_loc: int) -> torch.Tensor:
    return allocator.alloc_extend(
        prefix_lens=torch.tensor([start]),
        prefix_lens_cpu=torch.tensor([start]),
        seq_lens=torch.tensor([end]),
        seq_lens_cpu=torch.tensor([end]),
        last_loc=torch.tensor([last_loc]),
        extend_num_tokens=end - start,
    )


class TestPagedDcpAllocator(CustomTestCase):
    def test_sizes_count_tokens_outside_and_rows_inside(self):
        allocator = _allocator(HiPageShardView(count=N, rank=1))
        self.assertEqual(allocator.page_size, SPAN)  # what the scheduler rounds by
        self.assertEqual(allocator.hisparse_page_size, P)
        self.assertEqual(allocator.rows_full, 2 * DEVICE_ROWS)
        self.assertEqual(allocator.size_full, 2 * DEVICE_ROWS * N)
        self.assertEqual(allocator.logical_attn_allocator.page_size, SPAN)
        self.assertEqual(allocator.hisparse_attn_allocator.page_size, P)
        self.assertEqual(
            allocator.full_to_hisparse_device_index_mapping.numel(),
            2 * DEVICE_ROWS + P + 1,
        )

    def test_no_split_keeps_one_unit(self):
        allocator = _allocator(HiPageShardView())
        self.assertEqual(allocator.page_size, P)
        self.assertEqual(allocator.hisparse_page_size, P)
        self.assertEqual(allocator.size_full, allocator.rows_full)

    def test_the_allocator_takes_the_shard_of_its_pool(self):
        allocator = _allocator(HiPageShardView(count=N, rank=3))
        self.assertEqual(allocator.shard, HiPageShardView(count=N, rank=3))

    def test_a_split_pool_with_a_band_is_refused(self):
        pool = _pool(HiPageShardView(count=N, rank=0), pinned=False)
        with self.assertRaisesRegex(ValueError, "static ranges"):
            HiPageTokenToKVPoolAllocator(
                size=DEVICE_ROWS,
                page_size=P,
                dtype=torch.float8_e4m3fn,
                device="cpu",
                kvcache=pool,
                need_sort=False,
            )

    def test_rows_mirror_the_logical_pages_on_every_shard(self):
        num_tokens = 2 * SPAN + 5  # the prompt ends inside a row of its third page
        placed = []
        for rank in range(N):
            shard = HiPageShardView(count=N, rank=rank)
            allocator = _allocator(shard)
            free_rows = allocator.hisparse_attn_allocator.available_size()
            first = _extend(allocator, 0, 7, -1)
            rest = _extend(allocator, 7, num_tokens, int(first[-1]))
            slots = torch.cat([first, rest])
            # Widened slots: whole pages of SPAN ids, positions in order inside a page.
            self.assertTrue(
                bool((slots % SPAN == torch.arange(num_tokens) % SPAN).all())
            )
            mapping = allocator.full_to_hisparse_device_index_mapping
            extent = shard.extent(num_tokens)
            rows = (
                slots[::N] // N
            )  # the row of every N-th position: the same on every shard
            self.assertEqual(rows.numel(), extent)
            device_rows = mapping[rows]
            self.assertTrue(bool((device_rows > 0).all()))
            # Page for page: row q of a request sits at offset q % P of its page's frame.
            self.assertTrue(bool((device_rows % P == torch.arange(extent) % P).all()))
            self.assertEqual(int((mapping[:-1] > 0).sum()), extent)
            # The row this shard writes for each of its own positions is mapped.
            own = slots[rank::N]
            self.assertTrue(bool((mapping[own // N] > 0).all()))
            placed.append((slots.clone(), extent))
            allocator.free(slots)
            self.assertEqual(int((mapping[:-1] > 0).sum()), 0)
            self.assertEqual(
                allocator.hisparse_attn_allocator.available_size(), free_rows
            )
            self.assertEqual(
                allocator.logical_attn_allocator.available_size(), allocator.size_full
            )
        # Every shard was handed the same logical slots and the same number of rows.
        for slots, extent in placed[1:]:
            torch.testing.assert_close(slots, placed[0][0])
            self.assertEqual(extent, placed[0][1])

    def test_a_chunk_that_opens_no_row_takes_no_device_row(self):
        allocator = _allocator(HiPageShardView(count=N, rank=2))
        first = _extend(allocator, 0, 5, -1)  # rows 0 and 1
        before = allocator.hisparse_attn_allocator.available_size()
        mapped = int((allocator.full_to_hisparse_device_index_mapping[:-1] > 0).sum())
        more = _extend(allocator, 5, 8, int(first[-1]))  # positions 5..7 are in row 1
        self.assertEqual(more.numel(), 3)
        self.assertEqual(allocator.hisparse_attn_allocator.available_size(), before)
        self.assertEqual(
            int((allocator.full_to_hisparse_device_index_mapping[:-1] > 0).sum()),
            mapped,
        )


class TestPagedDcpTranslation(CustomTestCase):
    def test_page_tables_and_cpu_inputs_keep_shard_and_padding(self):
        pool = object.__new__(HiPageDSATokenToKVPool)
        pool.hs_shard = HiPageShardView(count=N, rank=3)
        mapping = torch.cat([torch.arange(40) + 100, torch.tensor([-1])])
        pool.full_to_hisparse_device_index_mapping = mapping
        slots = torch.tensor([[17, 18, -1], [39 * N + 3, 0, -1]])
        out = pool.translate_loc_to_hisparse_device(slots)
        expected = torch.tensor(
            [[104 * N + 1, 104 * N + 2, -1], [139 * N + 3, 100 * N, -1]]
        )
        torch.testing.assert_close(out, expected)

    def test_without_a_split_the_pool_translates_as_before(self):
        pool = object.__new__(HiPageDSATokenToKVPool)
        mapping = torch.cat([torch.arange(40) + 100, torch.tensor([-1])])
        pool.full_to_hisparse_device_index_mapping = mapping
        slots = torch.tensor([[17, 18, -1]])
        torch.testing.assert_close(
            pool.translate_loc_to_hisparse_device(slots),
            torch.tensor([[117, 118, -1]]),
        )

    def test_prefill_rows_are_gathered_through_the_map(self):
        backend = object.__new__(DeepseekSparseAttnBackend)
        rows = torch.tensor([0, 1, 5])
        backend.hisparse_coordinator = None
        self.assertIs(backend._dcp_placed_kv_rows(rows), rows)
        mapping = torch.cat([torch.arange(8) * 10, torch.tensor([-1])])
        backend.hisparse_coordinator = SimpleNamespace(
            hs_split=True,
            token_to_kv_pool_allocator=SimpleNamespace(
                full_to_hisparse_device_index_mapping=mapping
            ),
        )
        torch.testing.assert_close(
            backend._dcp_placed_kv_rows(rows), torch.tensor([0, 10, 50])
        )
        backend.hisparse_coordinator.hs_split = False
        self.assertIs(backend._dcp_placed_kv_rows(rows), rows)

    def test_the_worker_view_follows_the_switch_and_the_split(self):
        parallel = SimpleNamespace(attn_dcp_size=4, attn_dcp_rank=2)
        with patch("sglang.srt.runtime_context.get_parallel", return_value=parallel):
            with patch.object(
                hipage_shard.envs.SGLANG_HISPARSE_PAGED_DCP, "get", return_value=True
            ):
                self.assertEqual(
                    hipage_shard.current_shard_view(),
                    HiPageShardView(count=4, rank=2),
                )
            with patch.object(
                hipage_shard.envs.SGLANG_HISPARSE_PAGED_DCP, "get", return_value=False
            ):
                self.assertFalse(hipage_shard.current_shard_view().split)
            parallel.attn_dcp_size = 1
            with patch.object(
                hipage_shard.envs.SGLANG_HISPARSE_PAGED_DCP, "get", return_value=True
            ):
                self.assertFalse(hipage_shard.current_shard_view().split)


class TestPagedDcpDecodeStep(CustomTestCase):
    def test_a_row_opens_with_shard_zeros_position_on_every_shard(self):
        for rank in (0, 3):
            shard = HiPageShardView(count=N, rank=rank)
            allocator = _allocator(shard)
            req_to_token = torch.full((2, 8 * SPAN), -1, dtype=torch.int32)
            lens = [SPAN, 9]  # request 0 ends on a page, request 1 inside row 2
            last = []
            for rid, num_tokens in enumerate(lens):
                slots = _extend(allocator, 0, num_tokens, -1)
                req_to_token[rid, :num_tokens] = slots.to(torch.int32)
                last.append(int(slots[-1]))
            coordinator = object.__new__(HiPageCoordinator)
            coordinator.shard = shard
            coordinator.device = "cpu"
            coordinator.page_size = P
            coordinator.token_to_kv_pool_allocator = allocator
            coordinator.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token)
            coordinator._hs_lean = [0, 0]
            coordinator._resident_steps = 0
            coordinator.reclaim_device = MagicMock(return_value=False)
            coordinator._gpu_rows = lambda rows: torch.tensor(rows, dtype=torch.int64)
            mapping = allocator.full_to_hisparse_device_index_mapping
            mapped = int((mapping[:-1] > 0).sum())
            free = allocator.hisparse_attn_allocator.available_size()
            # Step 1: request 0's new position SPAN is shard 0's and opens a page;
            # request 1's new position 9 lies in a row that exists.
            seq = torch.tensor([lens[0] + 1, lens[1] + 1])
            out = allocator.alloc_decode(seq, seq, torch.tensor(last))
            req_to_token[torch.arange(2), seq - 1] = out.to(torch.int32)
            coordinator._hs_split_decode(seq, out, torch.arange(2), seq)
            self.assertEqual(int((mapping[:-1] > 0).sum()), mapped + 1)
            self.assertEqual(
                allocator.hisparse_attn_allocator.available_size(), free - P
            )
            new_row = int(mapping[int(out[0]) // N])
            self.assertEqual(new_row % P, 0)
            # Every position of both requests names a mapped row of this shard.
            for rid in range(2):
                slots = req_to_token[rid, : int(seq[rid])].to(torch.int64)
                self.assertTrue(bool((mapping[slots // N] > 0).all()))
            coordinator.reclaim_device.assert_not_called()


def _ledger(*, logical_pages=64, device_pages=16, host_pages=24):
    logical = SimpleNamespace(available_size=lambda: logical.free_pages * SPAN)
    logical.free_pages = logical_pages
    device = SimpleNamespace(available_size=lambda: device_pages * P)
    host = SimpleNamespace(available_size=lambda: host_pages * P)
    allocator = SimpleNamespace(
        hisparse_page_size=P,
        page_size=SPAN,
        logical_attn_allocator=logical,
        hisparse_attn_allocator=device,
    )
    coordinator = SimpleNamespace(
        token_to_kv_pool_allocator=allocator,
        mem_pool_host=host,
        _resident={},
        paging=SimpleNamespace(sealable_end=lambda req: req.sealable_rows),
    )
    return HiPageLedger(coordinator), coordinator, logical


def _request(num_tokens: int, sealable_rows: int = 0):
    return SimpleNamespace(
        kv=SimpleNamespace(kv_allocated_len=num_tokens), sealable_rows=sealable_rows
    )


class TestPagedDcpLedger(CustomTestCase):
    def test_the_empty_pool_offers_its_device_frames(self):
        ledger, _, _ = _ledger()
        self.assertEqual(ledger.available_pages(), 16)
        self.assertEqual(ledger.available_tokens(), 16 * SPAN)
        self.assertFalse(ledger.holds_request_tokens())

    def test_pinned_pages_limit_until_they_become_movable(self):
        ledger, coordinator, logical = _ledger()
        logical.free_pages -= 12  # a prefilling request of 12 pages: all pinned
        self.assertEqual(ledger.counts(), (12, 0))
        self.assertEqual(ledger.available_pages(), 4)
        # Resident, 11 whole pages below its writing position: they may go to host.
        coordinator._resident[5] = _request(12 * SPAN, sealable_rows=11 * P)
        self.assertEqual(ledger.counts(), (12, 11))
        self.assertEqual(ledger.available_pages(), 15)

    def test_every_page_needs_a_place(self):
        ledger, coordinator, logical = _ledger(
            logical_pages=64, device_pages=16, host_pages=24
        )
        logical.free_pages -= 36
        coordinator._resident[1] = _request(36 * SPAN, sealable_rows=35 * P)
        # 36 live of 40 places: 4 more pages, although only one is pinned.
        self.assertEqual(ledger.available_pages(), 4)

    def test_the_logical_ids_limit(self):
        ledger, coordinator, logical = _ledger(
            logical_pages=20, device_pages=16, host_pages=24
        )
        logical.free_pages -= 18
        coordinator._resident[1] = _request(18 * SPAN, sealable_rows=18 * P)
        self.assertEqual(ledger.available_pages(), 2)

    def test_digests_agree_only_on_equal_ledgers_and_equal_answers(self):
        a, _, logical_a = _ledger()
        b, _, logical_b = _ledger()
        self.assertEqual(a.digest(), b.digest())
        a.available_tokens()  # how often a scheduler asks does not matter
        self.assertEqual(a.digest(), b.digest())
        logical_b.free_pages -= 1
        self.assertNotEqual(a.digest(), b.digest())
        c, _, _ = _ledger(host_pages=25)
        self.assertNotEqual(a.digest(), c.digest())

    def test_the_audit_raises_on_every_rank_when_one_differs(self):
        coordinator = object.__new__(HiPageCoordinator)
        coordinator.ledger, _, _ = _ledger()
        coordinator._audit_every = 2
        coordinator._audit_steps = 0
        coordinator._group_min_max = lambda value: (value, value)
        for _ in range(4):
            coordinator._lockstep_tick()
        coordinator._group_min_max = lambda value: (value - 1, value)
        coordinator._lockstep_tick()  # not an audit step
        with self.assertRaisesRegex(RuntimeError, "no longer agree"):
            coordinator._lockstep_tick()

    def test_one_rank_reduces_to_itself(self):
        coordinator = object.__new__(HiPageCoordinator)
        coordinator.tp_world_size = 1
        self.assertEqual(coordinator._group_min_max(12345), (12345, 12345))


class TestSplitRefusals(CustomTestCase):
    def test_what_the_split_does_not_cover_is_refused(self):
        disagg = SimpleNamespace(disaggregation_mode="null")
        with patch("sglang.srt.runtime_context.get_disagg", return_value=disagg):
            hc.check_split_paged_supported(resident_only=True, num_draft_tokens=0)
            with self.assertRaisesRegex(ValueError, "RESIDENT_ONLY"):
                hc.check_split_paged_supported(resident_only=False, num_draft_tokens=0)
            with self.assertRaisesRegex(ValueError, "speculative"):
                hc.check_split_paged_supported(resident_only=True, num_draft_tokens=7)
            with envs.SGLANG_HISPARSE_PAGED_ROWCACHE_ROWS.override(4096):
                with self.assertRaisesRegex(ValueError, "ROWCACHE"):
                    hc.check_split_paged_supported(
                        resident_only=True, num_draft_tokens=0
                    )
            disagg.disaggregation_mode = "decode"
            with self.assertRaisesRegex(ValueError, "PD"):
                hc.check_split_paged_supported(resident_only=True, num_draft_tokens=0)

    def test_dflash_runs_on_a_pd_decode_only(self):
        def check(algo, mode):
            with (
                patch(
                    "sglang.srt.runtime_context.get_spec",
                    return_value=SimpleNamespace(speculative_algorithm=algo),
                ),
                patch(
                    "sglang.srt.runtime_context.get_disagg",
                    return_value=SimpleNamespace(disaggregation_mode=mode),
                ),
            ):
                hc.check_paged_dflash_supported()

        check(None, "null")
        check("EAGLE", "null")
        check("DFLASH", "decode")
        for mode in ("null", "prefill"):
            with self.assertRaisesRegex(ValueError, "PD decode"):
                check("DFLASH", mode)

    def test_stock_hisparse_refuses_a_split_context(self):
        validate_hisparse_dcp(SimpleNamespace(dcp_size=1))
        with envs.SGLANG_HISPARSE_PAGED.override(False):
            with self.assertRaisesRegex(ValueError, "SGLANG_HISPARSE_PAGED_DCP"):
                validate_hisparse_dcp(SimpleNamespace(dcp_size=8))
        with envs.SGLANG_HISPARSE_PAGED.override(True):
            with envs.SGLANG_HISPARSE_PAGED_DCP.override(False):
                with self.assertRaises(ValueError):
                    validate_hisparse_dcp(SimpleNamespace(dcp_size=8))
            with envs.SGLANG_HISPARSE_PAGED_DCP.override(True):
                validate_hisparse_dcp(SimpleNamespace(dcp_size=8))


if __name__ == "__main__":
    unittest.main()
