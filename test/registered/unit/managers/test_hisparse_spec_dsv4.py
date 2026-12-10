"""HiSparse speculative decoding (EAGLE / MTP) on DeepSeek-V4's ratio-4 pool.

A ratio-4 row closes at every fourth token, so a verify round of N tokens binds,
keeps and drops rows, not tokens. These cases run the speculative swap manager's
verify preparation and accept commit on CPU against stand-ins for the device pool
(a tag per slot), the host pool (a tag per host row) and the compressor's writes,
round after round, and check where every row ends up.
"""

import contextlib
import os
import random
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.arg_groups import hisparse_hook
from sglang.srt.managers import hisparse_coordinator as hc
from sglang.srt.managers.hipage_coordinator import (
    HiPageCoordinator,
    HiPageSpecSwapManager,
)
from sglang.srt.managers.hisparse_coordinator import (
    HiSparseCoordinator,
    HiSparseSpecSwapManager,
)
from sglang.srt.mem_cache.allocator.hipage import HiPageDSV4TokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.hisparse import (
    DeepSeekV4HiSparseTokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.pool_host.hisparse import HiSparseHostPoolMixin
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

R = 4  # tokens per ratio-4 row
C4_PAGE = 64  # rows per ratio-4 page (the extra page's width too)
DBS = 8  # hot buffer rows: requests outgrow it within a few rounds
PADDED = DBS + C4_PAGE
SLOTS = 3  # request slots
WIDTH = 2048  # req_to_token row width (tokens)
LAYERS = 2


class _DevicePool:
    """One tag per device slot; a copy moves the tag (the kernel skips -1)."""

    def __init__(self, num_slots):
        self.data = torch.zeros(num_slots, dtype=torch.int64)

    def transfer_values_on_device(self, dst_indices, src_indices):
        keep = (dst_indices >= 0) & (src_indices >= 0)
        self.data[dst_indices[keep]] = self.data[src_indices[keep]].clone()


class _HostPool(HiSparseHostPoolMixin):
    """Host rows by whole pages, one tag per row; a backup skips -1 entries."""

    page_size = C4_PAGE

    def __init__(self, device_pool):
        self.device_pool = device_pool
        self.next = 0
        self.data = {}
        self.page_copies = 0

    def alloc(self, n):
        out = torch.arange(self.next, self.next + n, dtype=torch.int64)
        self.next += n
        return out

    def backup_tokens_from_device_all_layer(self, host_indices, device_indices):
        for h, d in zip(host_indices.tolist(), device_indices.tolist()):
            if h >= 0 and d >= 0:
                self.data[h] = int(self.device_pool.data[d])

    def backup_from_device_all_layer(self, *args, **kwargs):
        self.page_copies += 1  # the page path: never taken for ratio-4 rows


class _NoStreams:
    @staticmethod
    def stream(_):
        return contextlib.nullcontext()

    @staticmethod
    def current_stream():
        return mock.MagicMock()


def _tag(rid, row, rnd, step):
    return 1 + rid * 10**8 + row * 10**4 + rnd * 10 + step


class _SpecCase(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        patcher = mock.patch.object(hc, "device_module", _NoStreams)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _coordinator(self, *, top_k=512, cls=HiSparseCoordinator):
        c = object.__new__(cls)
        c.is_dsv4_hisparse = True
        c.compress_ratio = R
        c.device_buffer_size = DBS
        c.padded_buffer_size = PADDED
        c.page_size = C4_PAGE
        c.top_k = top_k
        c.device = "cpu"
        c.mem_pool_device = _DevicePool(C4_PAGE + SLOTS * PADDED)
        c.mem_pool_device.layer_num = LAYERS
        c.mem_pool_host = _HostPool(c.mem_pool_device)
        # Request rid's buffer: one run of slots past the sink page.
        c.req_to_device_buffer = C4_PAGE + (
            torch.arange(SLOTS)[:, None] * PADDED + torch.arange(PADDED)
        )
        c.req_device_buffer_tokens = torch.full(
            (LAYERS, SLOTS, PADDED), -1, dtype=torch.int32
        )
        c.req_device_buffer_tokens[:, :, :DBS] = torch.arange(DBS, dtype=torch.int32)
        c.req_device_buffer_token_locs = c.req_to_device_buffer.to(torch.int32)[
            None
        ].repeat(LAYERS, 1, 1)
        c.req_to_host_pool = torch.full((SLOTS, WIDTH // R + C4_PAGE), -1)
        c.req_to_host_pool_allocated_len = torch.zeros(SLOTS, dtype=torch.int64)
        # Token p of request rid at logical location (rid + 1) * WIDTH + p: pages of
        # 256 tokens are aligned, so a row's location is any of its tokens' // 4.
        c.req_to_token_pool = SimpleNamespace(
            req_to_token=(
                (torch.arange(SLOTS)[:, None] + 1) * WIDTH + torch.arange(WIDTH)
            ).to(torch.int32)
        )
        logical_rows = (SLOTS + 1) * WIDTH // R
        c.token_to_kv_pool_allocator = SimpleNamespace(
            full_to_hisparse_device_index_mapping=torch.cat(
                [
                    torch.zeros(logical_rows + C4_PAGE, dtype=torch.int64),
                    torch.tensor([-1]),
                ]
            )
        )
        c.hs_spec_res = False
        c.hs_exclusive = False
        c._hs_verify_sel = None
        c.decode_backup_stream = mock.MagicMock()
        c.decode_producer_stream = None
        c._backup_done_event = mock.MagicMock()
        c._has_pending_backup = False
        c._skip_first_backup = [False] * SLOTS
        return c

    def _manager(self, coordinator, num_draft_tokens, cls=HiSparseSpecSwapManager):
        spec = cls(coordinator, num_draft_tokens=num_draft_tokens)
        coordinator.spec_swap = spec
        return spec


class _Request:
    """A request's committed tokens and, per committed row, its last written tag."""

    def __init__(self, c, rid, prefill_len, n):
        self.c, self.rid, self.n = c, rid, n
        self.s = prefill_len
        self.rows = {}
        rows = prefill_len // R
        host = c.mem_pool_host.alloc_paged_token_slots(
            c.req_to_host_pool, c.req_to_host_pool_allocated_len, rid, 0, rows
        )
        dev = c.mem_pool_device.data
        for p in range(rows):  # staging copied every prefill row to host
            self.rows[p] = _tag(rid, p, 0, 9)
            c.mem_pool_host.data[int(host[p])] = self.rows[p]
            if p < DBS:
                dev[c.req_to_device_buffer[rid, p]] = self.rows[p]
        if rows > DBS:  # the allocator put the newest prefill row in column dbs
            dev[c.req_to_device_buffer[rid, DBS]] = self.rows[rows - 1]
            c.req_device_buffer_tokens[:, rid, DBS] = rows - 1

    @property
    def kv(self):
        # Speculative decoding reserves logical slots ahead of the committed ones.
        return SimpleNamespace(
            req_pool_idx=self.rid, kv_allocated_len=self.s + 2 * self.n
        )

    def verify_locs(self):
        return self.c.req_to_token_pool.req_to_token[
            self.rid, self.s : self.s + self.n
        ].to(torch.int64)


def _batch(reqs):
    return SimpleNamespace(
        reqs=reqs,
        req_pool_indices=torch.tensor([q.rid for q in reqs], dtype=torch.int64),
        seq_lens=torch.tensor([q.s for q in reqs], dtype=torch.int64),
        out_cache_loc=torch.cat([q.verify_locs() for q in reqs]),
        forward_mode=SimpleNamespace(is_idle=lambda: False),
    )


class TestDSV4SpecVerifyRows(_SpecCase):
    def test_prepare_binds_only_the_rows_a_round_closes(self):
        """Step j closes row (s + j + 1) // 4 - 1 when s + j + 1 is a multiple of
        four: its write location (token loc // 4) maps to extra column dbs + 1 + j.
        Every other extra column is marked empty, the sink entry stays 0 and the
        map's trailing -1 is never written. Host rows are reserved for the rows the
        allocated tokens complete, not one per token."""
        for n in (3, 4):
            for s in range(1, 9):
                with self.subTest(n=n, s=s):
                    c = self._coordinator()
                    spec = self._manager(c, n)
                    req = _Request(c, 1, s, n)
                    req.c.req_device_buffer_tokens[:, 1, DBS + 1 :] = 7  # stale
                    batch = _batch([req])
                    spec.prepare_verify(batch)
                    mapping = c.token_to_kv_pool_allocator.full_to_hisparse_device_index_mapping
                    locs = req.verify_locs()
                    for j in range(n):
                        col = DBS + 1 + j
                        tokens = c.req_device_buffer_tokens[:, 1, col].tolist()
                        if (s + j + 1) % R == 0:
                            self.assertEqual(tokens, [(s + j + 1) // R - 1] * LAYERS)
                            self.assertEqual(
                                int(mapping[locs[j] // R]),
                                int(c.req_to_device_buffer[1, col]),
                            )
                        else:
                            self.assertEqual(tokens, [-1] * LAYERS)
                    # Columns past the round are left alone; the kernel's token
                    # bound (rows < the step's compressed length) never reaches 7.
                    self.assertEqual(int(mapping[0]), 0)
                    self.assertEqual(int(mapping[-1]), -1)
                    rows = req.kv.kv_allocated_len // R
                    self.assertEqual(
                        int(c.req_to_host_pool_allocated_len[1]),
                        -(-rows // C4_PAGE) * C4_PAGE,
                    )

    def test_host_rows_are_reserved_per_row(self):
        c = self._coordinator()
        spec = self._manager(c, 4)
        req = _Request(c, 0, 4, 4)
        req.s = 992  # kv_allocated_len 1000: 250 rows, 4 host pages (not 16)
        spec.prepare_verify(_batch([req]))
        self.assertEqual(int(c.req_to_host_pool_allocated_len[0]), 4 * C4_PAGE)

    def _run_rounds(self, *, n, prefill_lens, rounds, seed, hipage=False):
        if hipage:  # HiPage's manager with no request resident: the stock path
            c = self._coordinator(cls=HiPageCoordinator)
            spec = self._manager(c, n, cls=HiPageSpecSwapManager)
        else:
            c = self._coordinator()
            spec = self._manager(c, n)
        reqs = [_Request(c, rid, s0, n) for rid, s0 in enumerate(prefill_lens)]
        rng = random.Random(seed)
        mapping = c.token_to_kv_pool_allocator.full_to_hisparse_device_index_mapping
        dev, host = c.mem_pool_device.data, c.mem_pool_host.data
        rejected = set()
        closed_rounds = 0
        for rnd in range(1, rounds + 1):
            batch = _batch(reqs)
            spec.prepare_verify(batch)
            # The verify forward: the compressor writes each closed row through the map.
            written = {}
            for q in reqs:
                locs = q.verify_locs()
                for j in range(n):
                    if (q.s + j + 1) % R == 0:
                        row = (q.s + j + 1) // R - 1
                        slot = int(mapping[locs[j] // R])
                        self.assertGreater(slot, 0)
                        dev[slot] = _tag(q.rid, row, rnd, j)
                        written[(q.rid, j)] = (row, int(locs[j] // R))
            accept_lens = [rng.randint(1, n) for _ in reqs]
            accept_indices = torch.full((len(reqs), n), -1, dtype=torch.int64)
            for b, a in enumerate(accept_lens):
                accept_indices[b, :a] = b * n + torch.arange(a)
            spec.commit_accept_tokens(batch, accept_indices)

            for b, (q, a) in enumerate(zip(reqs, accept_lens)):
                kept_locs = {}
                for j in range(n):
                    if (q.rid, j) not in written:
                        continue
                    row, row_loc = written[(q.rid, j)]
                    if j < a:
                        q.rows[row] = _tag(q.rid, row, rnd, j)
                        kept_locs[row_loc] = row
                        closed_rounds += 1
                    else:
                        rejected.add(_tag(q.rid, row, rnd, j))
                q.s += a
                committed = q.s // R
                for p in range(committed):  # every committed row is on host
                    h = int(c.req_to_host_pool[q.rid, p])
                    self.assertEqual(host[h], q.rows[p], (q.rid, p))
                for p in range(min(committed, DBS)):  # short rows in their column
                    self.assertEqual(
                        int(dev[c.req_to_device_buffer[q.rid, p]]), q.rows[p]
                    )
                    self.assertEqual(
                        c.req_device_buffer_tokens[:, q.rid, p].tolist(), [p] * LAYERS
                    )
                if committed > DBS:  # the newest row in column dbs
                    self.assertEqual(
                        c.req_device_buffer_tokens[:, q.rid, DBS].tolist(),
                        [committed - 1] * LAYERS,
                    )
                    self.assertEqual(
                        int(dev[c.req_to_device_buffer[q.rid, DBS]]),
                        q.rows[committed - 1],
                    )
                    self.assertEqual(
                        c.req_device_buffer_token_locs[:, q.rid, DBS].tolist(),
                        [int(c.req_to_device_buffer[q.rid, DBS])] * LAYERS,
                    )
                # This round's rows: mapped where kept on device, else cleared.
                for j in range(n):
                    if (q.rid, j) not in written:
                        continue
                    row, row_loc = written[(q.rid, j)]
                    hot = row < DBS or row == committed - 1
                    expected = (
                        int(c.req_to_device_buffer[q.rid, min(row, DBS)])
                        if row_loc in kept_locs and hot
                        else 0
                    )
                    self.assertEqual(int(mapping[row_loc]), expected, (q.rid, row))
            # A rejected row never reaches host or a hot column.
            self.assertFalse(rejected & set(host.values()))
            for q in reqs:
                hot_tags = set(dev[c.req_to_device_buffer[q.rid, : DBS + 1]].tolist())
                self.assertFalse(rejected & hot_tags)
            self.assertEqual(int(mapping[0]), 0)
            self.assertEqual(int(mapping[-1]), -1)
        self.assertEqual(c.mem_pool_host.page_copies, 0)
        return closed_rounds

    def test_rounds_keep_accepted_rows_and_drop_rejected_ones(self):
        """Many rounds of random accept lengths, short requests outgrowing the hot
        buffer: every committed row is on host with its last write, a short
        request's rows stay in their columns, a long one's newest row is in
        column dbs, and no rejected row is ever kept. 1-1-2 and 2-1-3 rounds
        often close no row; 7-1-8 rounds close two."""
        for n in (2, 3, 4, 8):
            for hipage in (False, True):
                with self.subTest(n=n, hipage=hipage):
                    closed = self._run_rounds(
                        n=n,
                        prefill_lens=[1, 21, 37],
                        rounds=40,
                        seed=n,
                        hipage=hipage,
                    )
                    self.assertGreater(closed, 0)


class TestDSV4SpecPagedVerify(_SpecCase):
    """HiPage paged residency with MTP: a resident request's verify writes go
    through the map straight into its own mirrored device rows
    (_hs_spec_res_prepare), so prepare and commit leave it alone; the buffered
    requests of a mixed batch take the extra-page binding and the row commit."""

    MIRROR = C4_PAGE + SLOTS * PADDED  # resident rows: past every hot buffer

    def _slot(self, rid, row):
        return self.MIRROR + rid * (WIDTH // R) + row

    def _paged(self, n, resident_rids):
        c = self._coordinator(cls=HiPageCoordinator)
        c.mem_pool_device.data = torch.zeros(self._slot(SLOTS, 0), dtype=torch.int64)
        c.hs_spec_res = True
        c._gpu_rows = lambda rows: torch.tensor(rows, dtype=torch.int64)
        mapping = c.token_to_kv_pool_allocator.full_to_hisparse_device_index_mapping

        def spec_res_prepare(batch):
            rows = []
            for i, q in enumerate(batch.reqs):
                if q.rid not in c._resident:
                    continue
                rows.append(i)
                E = q.kv.kv_allocated_len // R
                locs = c.req_to_token_pool.req_to_token[q.rid, 0 : R * E : R]
                mapping[locs.to(torch.int64) // R] = self._slot(q.rid, torch.arange(E))
            return rows

        c._hs_spec_res_prepare = spec_res_prepare
        spec = self._manager(c, n, cls=HiPageSpecSwapManager)
        c._resident = {}
        reqs = []
        for rid, s0 in ((0, 70), (1, 37)):
            if rid in resident_rids:
                q = _Request.__new__(_Request)
                q.c, q.rid, q.n, q.s, q.rows = c, rid, n, s0, {}
                for p in range(s0 // R):  # prefill rows in their mirrored slots
                    q.rows[p] = _tag(rid, p, 0, 9)
                    c.mem_pool_device.data[self._slot(rid, p)] = q.rows[p]
                c._resident[rid] = q
            else:
                q = _Request(c, rid, s0, n)
            reqs.append(q)
        return c, spec, reqs

    def _round(self, c, spec, reqs, rnd, rng):
        n = spec.num_draft_tokens
        mapping = c.token_to_kv_pool_allocator.full_to_hisparse_device_index_mapping
        batch = _batch(reqs)
        spec.prepare_verify(batch)
        written = {}
        for q in reqs:  # the compressor writes each closed row through the map
            locs = q.verify_locs()
            for j in range(n):
                if (q.s + j + 1) % R == 0:
                    row = (q.s + j + 1) // R - 1
                    slot = int(mapping[locs[j] // R])
                    self.assertGreater(slot, 0)
                    if q.rid in c._resident:
                        self.assertEqual(slot, self._slot(q.rid, row))
                    c.mem_pool_device.data[slot] = _tag(q.rid, row, rnd, j)
                    written[(q.rid, j)] = row
        accept_lens = [rng.randint(1, n) for _ in reqs]
        accept_indices = torch.full((len(reqs), n), -1, dtype=torch.int64)
        for b, a in enumerate(accept_lens):
            accept_indices[b, :a] = b * n + torch.arange(a)
        host_before = dict(c.mem_pool_host.data)
        spec.commit_accept_tokens(batch, accept_indices)
        for q, a in zip(reqs, accept_lens):
            for j in range(a):
                if (q.rid, j) in written:
                    q.rows[written[(q.rid, j)]] = _tag(
                        q.rid, written[(q.rid, j)], rnd, j
                    )
            q.s += a
        return batch, host_before

    def test_mixed_rounds_commit_only_the_buffered_rows(self):
        rng = random.Random(7)
        for n in (2, 4, 8):
            with self.subTest(n=n):
                c, spec, reqs = self._paged(n, resident_rids=(0,))
                res, buf = reqs
                mapping = (
                    c.token_to_kv_pool_allocator.full_to_hisparse_device_index_mapping
                )
                for rnd in range(1, 30):
                    _, host_before = self._round(c, spec, reqs, rnd, rng)
                    self.assertIsNone(c._hs_verify_sel)  # a mixed batch
                    # The resident request: nothing copied to host, its rows still
                    # mapped to its mirrored slots, every committed row holding its
                    # last accepted write (a rejected one is rewritten in place).
                    new_host = {
                        h: v
                        for h, v in c.mem_pool_host.data.items()
                        if host_before.get(h) != v
                    }
                    self.assertFalse(
                        [v for v in new_host.values() if (v - 1) // 10**8 == res.rid]
                    )
                    for p in range(res.s // R):
                        loc = int(c.req_to_token_pool.req_to_token[res.rid, R * p])
                        self.assertEqual(int(mapping[loc // R]), self._slot(res.rid, p))
                        self.assertEqual(
                            int(c.mem_pool_device.data[self._slot(res.rid, p)]),
                            res.rows[p],
                        )
                    # The buffered request: every committed row on host.
                    for p in range(buf.s // R):
                        h = int(c.req_to_host_pool[buf.rid, p])
                        self.assertEqual(c.mem_pool_host.data[h], buf.rows[p])
                # The extra page of the resident request was never bound.
                self.assertTrue(
                    bool(
                        (c.req_device_buffer_tokens[:, res.rid, DBS + 1 :] == -1).all()
                    )
                )

    def test_an_all_resident_round_binds_and_commits_nothing(self):
        c, spec, reqs = self._paged(4, resident_rids=(0, 1))
        mapping = c.token_to_kv_pool_allocator.full_to_hisparse_device_index_mapping
        tokens = c.req_device_buffer_tokens.clone()
        rng = random.Random(3)
        for rnd in range(1, 10):
            _, host_before = self._round(c, spec, reqs, rnd, rng)
            self.assertEqual(c._hs_verify_sel, len(reqs))  # the resident graph
            self.assertEqual(c.mem_pool_host.data, host_before)
            self.assertTrue(torch.equal(c.req_device_buffer_tokens, tokens))
            self.assertEqual(int(c.req_to_host_pool_allocated_len.sum()), 0)
            for q in reqs:
                for p in range(q.s // R):
                    loc = int(c.req_to_token_pool.req_to_token[q.rid, R * p])
                    self.assertEqual(int(mapping[loc // R]), self._slot(q.rid, p))
                    self.assertEqual(
                        int(c.mem_pool_device.data[self._slot(q.rid, p)]), q.rows[p]
                    )


class TestDSV4SpecAdmission(CustomTestCase):
    def _allocator(self, *, paged: bool, reclaimer=None):
        cls = (
            HiPageDSV4TokenToKVPoolAllocator
            if paged
            else DeepSeekV4HiSparseTokenToKVPoolAllocator
        )
        a = object.__new__(cls)
        a.compress_ratio = R
        a.hisparse_page_size = C4_PAGE
        a._reclaimer = reclaimer
        return a

    def test_scratch_is_charged_in_stock_and_paged_mode(self):
        for paged in (False, True):
            with self.subTest(paged=paged):
                a = self._allocator(paged=paged, reclaimer=object() if paged else None)
                if paged:
                    a.configure_paged_buffer(
                        device_buffer_size=128, padded_buffer_size=192
                    )
                buffer = (192 - 128) if paged else 0
                self.assertEqual(
                    a.request_slot_reserve(has_req_pool_slot=False, prefill_tokens=300),
                    buffer * R,
                )
                a.configure_spec_scratch(1024)
                self.assertEqual(
                    a.request_slot_reserve(has_req_pool_slot=False, prefill_tokens=300),
                    (1024 + buffer) * R,
                )
                self.assertEqual(
                    a.request_slot_reserve(has_req_pool_slot=True, prefill_tokens=300),
                    0,
                )
                # A resident prompt (longer than the hot buffer) is charged only
                # its scratch.
                self.assertEqual(
                    a.request_slot_reserve(
                        has_req_pool_slot=False, prefill_tokens=129 * R
                    ),
                    1024 * R,
                )
        with self.assertRaisesRegex(ValueError, "multiple"):
            self._allocator(paged=False).configure_spec_scratch(1000)

    def test_buffer_hold_takes_no_scratch(self):
        """The hot-buffer hold takes only the buffer's rows: the scratch is taken
        with the request slot (allocate_spec_scratch)."""
        dev = mock.MagicMock()
        dev.available_size.return_value = 10**6
        dev.alloc.side_effect = lambda n: torch.arange(n)
        a = self._allocator(paged=True, reclaimer=object())
        a.hisparse_attn_allocator = dev
        a.device = "cpu"
        a.configure_paged_buffer(device_buffer_size=128, padded_buffer_size=192)
        a.configure_spec_scratch(1024)
        self.assertEqual(a.alloc_buffer_extra(300).numel(), 192 - 128)


class TestDSV4SpecRefusals(_SpecCase):
    def test_manager_bounds(self):
        c = self._coordinator(top_k=512)
        spec = self._manager(c, 4)
        self.assertTrue(spec.is_dsv4)
        # In rows, sized as on DSA (here past the tiny hot buffer).
        self.assertEqual(spec.scratch_capacity, min(4 * 512, max(1024, 4 * 512 - DBS)))
        self.assertEqual(spec.top_k_device_locs.shape, (SLOTS, 4, 512))
        with self.assertRaisesRegex(ValueError, "top_k >= 512"):
            self._manager(self._coordinator(top_k=256), 4)
        dsa = self._coordinator(top_k=512)
        dsa.is_dsv4_hisparse = False
        with self.assertRaisesRegex(ValueError, "top_k >= 1024"):  # DSA unchanged
            self._manager(dsa, 4)

    def test_what_v4_spec_does_not_cover_is_refused(self):
        c = self._coordinator()
        with mock.patch.object(hc, "_is_hip", True):
            with self.assertRaisesRegex(ValueError, "other than CUDA"):
                self._manager(c, 4)
        with mock.patch(
            "sglang.srt.runtime_context.get_disagg",
            return_value=SimpleNamespace(disaggregation_mode="decode"),
        ):
            with self.assertRaisesRegex(ValueError, "PD disaggregation"):
                self._manager(c, 4)
        with mock.patch.dict(os.environ, {"SGLANG_RAGGED_VERIFY_MODE": "compact"}):
            with self.assertRaisesRegex(ValueError, "compact"):
                self._manager(c, 4)
        for algorithm in ("UNO", "DFLASH", "DSPARK"):
            with mock.patch(
                "sglang.srt.runtime_context.get_spec",
                return_value=SimpleNamespace(speculative_algorithm=algorithm),
            ):
                with self.assertRaisesRegex(ValueError, algorithm):
                    self._manager(c, 4)

    def test_startup_refusals(self):
        """The startup hook refuses what the coordinator would."""
        platform = SimpleNamespace(is_hip=False, is_xpu=False)
        args = SimpleNamespace(disaggregation_mode="null")
        with (
            mock.patch.object(
                hisparse_hook, "resolving_view", lambda server_args: server_args
            ),
            mock.patch.object(hisparse_hook, "get_platform", lambda: platform),
        ):
            for algorithm in ("EAGLE", "NEXTN"):
                hisparse_hook.validate_hisparse_v4_spec(args, algorithm)
            for algorithm in ("UNO", "DFLASH", "DSPARK", "EAGLE3"):
                # The refusal names the algorithm it was given.
                with self.assertRaisesRegex(ValueError, f"not '{algorithm}'"):
                    hisparse_hook.validate_hisparse_v4_spec(args, algorithm)
            with self.assertRaisesRegex(ValueError, "PD disaggregation"):
                hisparse_hook.validate_hisparse_v4_spec(
                    SimpleNamespace(disaggregation_mode="prefill"), "EAGLE"
                )
            with mock.patch.dict(os.environ, {"SGLANG_RAGGED_VERIFY_MODE": "compact"}):
                with self.assertRaisesRegex(ValueError, "compact"):
                    hisparse_hook.validate_hisparse_v4_spec(args, "EAGLE")
            platform.is_hip = True
            with self.assertRaisesRegex(ValueError, "CUDA"):
                hisparse_hook.validate_hisparse_v4_spec(args, "EAGLE")

    def test_validate_hisparse_runs_the_v4_checks(self):
        """validate_hisparse refuses on DeepSeek-V4, at startup, what the generic
        list accepts (UNO, DFLASH); DSA keeps the generic list."""
        from sglang.srt.configs import model_config

        platform = SimpleNamespace(is_hip=False, is_xpu=False)

        def run(algorithm, v4):
            args = SimpleNamespace(
                enable_hisparse=True,
                disable_radix_cache=True,
                speculative_algorithm=algorithm,
                speculative_eagle_topk=1,
                speculative_adaptive=False,
                disaggregation_mode="null",
            )
            with (
                mock.patch.object(hisparse_hook, "resolving_view", lambda a: a),
                mock.patch.object(
                    hisparse_hook,
                    "resolved_view",
                    lambda a: SimpleNamespace(kv_cache_dtype="auto"),
                ),
                mock.patch.object(
                    hisparse_hook,
                    "model_config_of",
                    lambda a: SimpleNamespace(hf_config=None),
                ),
                mock.patch.object(hisparse_hook, "get_platform", lambda: platform),
                mock.patch.object(
                    hisparse_hook, "validate_hisparse_feature_combos", lambda a: None
                ),
                mock.patch.object(
                    hisparse_hook, "validate_hisparse_dsa_backend", lambda *a: None
                ),
                mock.patch.object(model_config, "is_deepseek_v4", lambda c: v4),
                mock.patch.object(model_config, "is_deepseek_dsa", lambda c: not v4),
                mock.patch.object(model_config, "is_minimax_sparse", lambda c: False),
            ):
                hisparse_hook.validate_hisparse(args)

        for algorithm in ("UNO", "DFLASH"):
            self.assertIn(algorithm, hisparse_hook.HISPARSE_VALIDATED_SPEC_ALGORITHMS)
            with self.subTest(algorithm=algorithm):
                with self.assertRaisesRegex(
                    ValueError, f"DeepSeek-V4.*not '{algorithm}'"
                ):
                    run(algorithm, v4=True)
                run(algorithm, v4=False)  # DSA: validated
        run("EAGLE", v4=True)
        run(None, v4=True)


if __name__ == "__main__":
    unittest.main()
