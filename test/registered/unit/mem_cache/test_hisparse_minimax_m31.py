"""Stock HiSparse on MiniMax-M3.1's packed NVFP4 KV: pool selection, location
routing, page-row host transfers, page-granular hot-buffer index math, budget
and refusals (CPU)."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.model_overrides.minimax_m3 import validate_nvfp4_hisparse
from sglang.srt.managers.hisparse_nvfp4 import (
    HiSparseNvfp4HotPages,
    check_nvfp4_hisparse_geometry,
)
from sglang.srt.mem_cache.hisparse_memory_pool import (
    HiSparseMHAMainPool,
    HiSparseMiniMaxM3Nvfp4MainKVPool,
)
from sglang.srt.mem_cache.hisparse_nvfp4_pages import (
    decode_write_positions,
    device_page_table,
    host_page_rows,
    sanitize_topk_blocks,
    scatter_selected_pages,
    token_slots_to_pages,
)
from sglang.srt.mem_cache.memory_pool import MiniMaxSparseKVPool
from sglang.srt.mem_cache.minimax_m3_nvfp4_pool import (
    MiniMaxM3Nvfp4KVPool,
    MiniMaxM3Nvfp4MainKVPool,
    msa_v1_cell_bytes,
)
from sglang.srt.mem_cache.pool_host.minimax_m3_nvfp4 import (
    HiSparseMiniMaxM3Nvfp4MainKVPoolHost,
)
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

P = 128
ROW = 18432  # one head: K 8192 + K scale 1024 + V 8192 + V scale 1024
INDEX_ROW = 9216


def make_pool(size=4 * P, layers=2, ratio=4, hisparse=True):
    ids = list(range(layers))
    return MiniMaxM3Nvfp4KVPool(
        size=size,
        page_size=P,
        dtype=torch.float8_e4m3fn,
        head_num=1,
        head_dim=128,
        idx_head_dim=128,
        dense_layer_ids=[],
        sparse_layer_ids=ids,
        disable_value_sparse_layer_ids=ids,
        device="cpu",
        start_layer=0,
        end_layer=layers,
        enable_hisparse=hisparse,
        host_to_device_ratio=ratio,
    )


def make_host(pool, ratio=4):
    main = pool.main_pool
    return HiSparseMiniMaxM3Nvfp4MainKVPoolHost(
        main.get_device_pool_infos()[0].buffer_info,
        ratio,
        P,
        device_capacity_tokens=main.size,
        start_layer=main.start_layer,
        end_layer=main.end_layer,
        pin_memory=False,
    )


def fake_quantize(x, global_scale):
    """Byte-exact stand-in for the SM100 quantizer: payload byte = value, block
    scale byte = value + 1, so each stored byte names the token it came from."""
    del global_scale
    v = x[..., :1].to(torch.int64).to(torch.uint8)
    return (
        v.expand(*x.shape[:-1], 64).contiguous(),
        (v + 1).expand(*x.shape[:-1], 8).contiguous(),
        None,
    )


def fill_tokens(pool, layer, device_slots, values):
    """Write token rows whose K bytes are `values` and V bytes `values + 100`."""
    n = len(device_slots)
    k = torch.tensor(values, dtype=torch.uint8)[:, None, None].expand(n, 1, 64)
    pool.main_pool.set_quantized_kv_buffer(
        layer,
        torch.tensor(device_slots),
        k.contiguous(),
        (k + 100).contiguous(),
        k[..., :8].contiguous(),
        (k[..., :8] + 100).contiguous(),
    )


class TestPoolSelection(CustomTestCase):
    def test_hisparse_keeps_the_packed_nvfp4_layout(self):
        pool = make_pool()
        self.assertIsInstance(pool.main_pool, HiSparseMiniMaxM3Nvfp4MainKVPool)
        self.assertIsInstance(pool.main_pool, MiniMaxM3Nvfp4MainKVPool)
        self.assertEqual(pool.main_pool.row_bytes, ROW)
        # Device main pool: the device tokens; index K: the logical pool.
        self.assertEqual(pool.main_pool.num_pages, 4 + 1)
        self.assertEqual(pool.index_k_pool.num_pages, 16 + 1)
        # One write location cannot serve device main K/V and logical index K.
        self.assertFalse(pool.use_nvfp4_fused_quantize_store)

    def test_without_hisparse_the_pool_is_unchanged(self):
        pool = make_pool(hisparse=False)
        self.assertIs(type(pool.main_pool), MiniMaxM3Nvfp4MainKVPool)
        self.assertEqual(pool.index_k_pool.num_pages, pool.main_pool.num_pages)

    def test_a_layout_without_a_hisparse_device_pool_is_refused(self):
        # Before: HiSparse silently replaced the NVFP4 main pool with bf16 MHA.
        with self.assertRaisesRegex(ValueError, "no device pool"):
            MiniMaxSparseKVPool(
                size=4 * P,
                page_size=P,
                dtype=torch.float8_e4m3fn,
                head_num=1,
                head_dim=128,
                idx_head_dim=128,
                dense_layer_ids=[],
                sparse_layer_ids=[0],
                disable_value_sparse_layer_ids=[0],
                device="cpu",
                start_layer=0,
                end_layer=1,
                main_pool_cls=MiniMaxM3Nvfp4MainKVPool,
                enable_hisparse=True,
            )

    def test_bf16_m3_still_gets_the_mha_hisparse_pool(self):
        pool = MiniMaxSparseKVPool(
            size=4 * P,
            page_size=P,
            dtype=torch.bfloat16,
            head_num=1,
            head_dim=128,
            idx_head_dim=128,
            dense_layer_ids=[],
            sparse_layer_ids=[0],
            disable_value_sparse_layer_ids=[],
            device="cpu",
            start_layer=0,
            end_layer=1,
            enable_hisparse=True,
        )
        self.assertIsInstance(pool.main_pool, HiSparseMHAMainPool)


class TestLocationRouting(CustomTestCase):
    def test_main_kv_goes_to_device_slots_and_index_k_to_logical_slots(self):
        pool = make_pool()
        mapping = torch.zeros(16 * P + P + 1, dtype=torch.int64)
        logical = torch.tensor([9 * P + 5, 9 * P + 6])
        device = torch.tensor([2 * P + 5, 2 * P + 6])
        mapping[logical] = device
        pool.register_mapping(mapping)
        layer = SimpleNamespace(layer_id=1)
        k = torch.tensor([7.0, 8.0])[:, None, None].expand(2, 1, 128)
        with patch(
            "sglang.srt.layers.quantization.kvfp4_tensor.NVFP4KVQuantizeUtil.quantize",
            side_effect=fake_quantize,
        ):
            pool.set_fused_kv_index_buffer(
                layer, logical, k, k + 1, k + 2, None, 1.0, 1.0, 1.0
            )
        kb, vb, ks, _ = pool.main_pool.get_quantized_rows(1, device)
        self.assertEqual(kb[:, 0, 0].tolist(), [7, 8])
        self.assertEqual(vb[:, 0, 0].tolist(), [8, 9])
        self.assertEqual(ks.view(torch.uint8)[:, 0, 0].tolist(), [8, 9])
        # Nothing landed at the logical slots of the (smaller) device pool.
        self.assertEqual(pool.main_pool.k_buffer[1].sum().item(), 7 * 64 + 8 * 64)
        idx, _ = pool.index_k_pool.get_quantized_rows(1, logical)
        self.assertEqual(idx[:, 0].tolist(), [9, 10])

    def test_prefill_attention_reads_device_pages(self):
        mapping = torch.zeros(8 * P + P + 1, dtype=torch.int64)
        # Request 1 owns logical pages 3, 6 on device pages 1, 4 (in-page offset kept).
        for logical, dev in ((3, 1), (6, 4)):
            mapping[logical * P : (logical + 1) * P] = dev * P + torch.arange(P)
        req_to_token = torch.zeros(2, 3 * P, dtype=torch.int64)
        req_to_token[1, : 2 * P] = torch.cat(
            [3 * P + torch.arange(P), 6 * P + torch.arange(P)]
        )
        table = device_page_table(mapping, req_to_token, torch.tensor([1]), 2)
        self.assertEqual(table.tolist(), [[1, 4]])
        self.assertEqual(table.dtype, torch.int32)


class TestPageRowHost(CustomTestCase):
    def test_host_rows_mirror_device_rows(self):
        pool = make_pool()
        host = make_host(pool)
        self.assertEqual(tuple(host.kv_buffer.shape), (2, 17, ROW))
        self.assertEqual(host.layer_rows(1).stride(0), pool.main_pool.rows[1].stride(0))

    def test_staging_a_partial_prompt_copies_whole_page_rows(self):
        pool = make_pool()
        host = make_host(pool)
        # 200 prompt tokens: device pages 3, 1 (second page partial).
        device = torch.cat([3 * P + torch.arange(P), 1 * P + torch.arange(72)])
        for layer in (0, 1):
            fill_tokens(
                pool, layer, device.tolist(), [(t + layer) % 200 for t in range(200)]
            )
        host_slots = torch.cat([5 * P + torch.arange(P), 2 * P + torch.arange(72)])
        host.backup_from_device_all_layer(pool.main_pool, host_slots, device, "kernel")
        for layer in (0, 1):
            self.assertTrue(
                torch.equal(host.kv_buffer[layer, 5], pool.main_pool.rows[layer][3])
            )
            self.assertTrue(
                torch.equal(host.kv_buffer[layer, 2], pool.main_pool.rows[layer][1])
            )
        # Byte layout inside a page row: K payload, K scale, V payload, V scale.
        row = host.kv_buffer[1, 2]
        t = 10  # token 138 = row 10 of the second page
        value = (138 + 1) % 200
        self.assertEqual(row[t * 64].item(), value)
        self.assertEqual(row[8192 + t * 8].item(), value)
        self.assertEqual(row[9216 + t * 64].item(), (value + 100) % 256)
        self.assertEqual(row[17408 + t * 8].item(), (value + 100) % 256)

    def test_load_restores_a_page_on_another_device_page(self):
        pool = make_pool()
        host = make_host(pool)
        fill_tokens(pool, 0, (2 * P + torch.arange(P)).tolist(), [9] * P)
        host.backup_pages_all_layer(torch.tensor([7]), torch.tensor([2]))
        host.load_pages_all_layer(torch.tensor([7]), torch.tensor([4]))
        self.assertTrue(
            torch.equal(pool.main_pool.rows[0][4], pool.main_pool.rows[0][2])
        )

    def test_misaligned_token_lists_are_refused(self):
        with self.assertRaisesRegex(ValueError, "page-aligned"):
            token_slots_to_pages(torch.arange(5, 5 + P))
        with self.assertRaisesRegex(ValueError, "page-aligned"):
            token_slots_to_pages(torch.tensor([0, 2]))
        self.assertEqual(
            token_slots_to_pages(
                torch.cat([4 * P + torch.arange(P), torch.arange(3)])
            ).tolist(),
            [4, 0],
        )


def emulate_swap_in(**kw):
    """Reference of the swap-in kernel's contract (load_cache_to_device_buffer_mla)
    with blocks as tokens and page rows as items: short requests read the in-order
    hot slots, the newest block is the reserved slot, hits keep their slot, misses
    take least-recently-used free slots and copy one row from host."""
    top_k, res, host_locs = (
        kw["top_k_tokens"],
        kw["device_buffer_tokens"],
        kw["host_cache_locs"],
    )
    locs, out, lru = kw["device_buffer_locs"], kw["top_k_device_locs"], kw["lru_slots"]
    host, dev, hot = kw["host_cache"], kw["device_buffer"], kw["hot_buffer_size"]
    assert kw["item_size_bytes"] == dev.stride(0) and kw["page_size"] == 1
    for b, r in enumerate(kw["req_pool_indices"].tolist()):
        nb = int(kw["seq_lens"][b])
        blocks = top_k[b].tolist()
        if nb <= hot:
            # Token semantics: only the first min(nb, top-k) lanes are answered.
            out[b] = torch.tensor(
                [
                    int(locs[r, x]) if 0 <= x < nb and i < nb else -1
                    for i, x in enumerate(blocks)
                ]
            )
            continue
        held = {int(res[r, s]): s for s in range(hot) if int(res[r, s]) >= 0}
        wanted = set(x for x in blocks if x != nb - 1)
        order = [int(s) for s in lru[r]]
        free = [s for s in order if int(res[r, s]) not in wanted]
        slot_of = {}
        for x in sorted(wanted):
            if x in held:
                slot_of[x] = held[x]
            else:
                s = free.pop(0)
                res[r, s] = x
                dev[int(locs[r, s])] = host[int(host_locs[r, x])]
                slot_of[x] = s
        used = set(slot_of.values())
        lru[r] = torch.tensor(
            [s for s in order if s not in used] + [s for s in order if s in used],
            dtype=lru.dtype,
        )
        out[b] = torch.tensor(
            [
                int(locs[r, hot]) if x == nb - 1 else int(locs[r, slot_of[x]])
                for x in blocks
            ]
        )


class TestHotPages(CustomTestCase):
    def test_geometry_checks(self):
        ok = dict(
            device_buffer_size=16 * P, page_size=P, head_num=1, num_draft_tokens=0
        )
        self.assertEqual(check_nvfp4_hisparse_geometry(**ok), 16)
        for bad, msg in (
            (dict(device_buffer_size=15 * P), ">= 2048"),
            (dict(device_buffer_size=16 * P + 1), "multiple of 128"),
            (dict(head_num=2), "one KV head"),
            (dict(num_draft_tokens=8), "speculative"),
            (dict(page_size=64), "page-size 128"),
        ):
            with self.assertRaisesRegex(ValueError, msg):
                check_nvfp4_hisparse_geometry(**(ok | bad))

    def test_decode_writes_in_order_then_into_the_reserved_page(self):
        dbs = 16 * P
        pos = torch.tensor([1, dbs, dbs + 1, dbs + P, dbs + 5 * P + 7])
        self.assertEqual(
            decode_write_positions(pos, dbs).tolist(),
            [0, dbs - 1, dbs, dbs + P - 1, dbs + 6],
        )

    def test_completed_pages_are_backed_up_from_their_hot_slot(self):
        hp = HiSparseNvfp4HotPages(
            layer_num=1,
            max_num_reqs=4,
            host_table_width=64 * P,
            device_buffer_size=16 * P,
            device="cpu",
        )
        seq = [P + 1, 2 * P, 17 * P + 1, 30 * P + 1, 5 * P + 1]
        plan = hp.plan_page_backups(
            seq, [0, 1, 2, 3, 0], [False, False, False, False, True]
        )
        # short request: block 0 from hot slot 0; long: reserved slot 16; skipped first step.
        self.assertEqual(plan, [(0, 0, 0), (2, 16, 16), (3, 29, 16)])
        self.assertEqual(hp.partial_block(16 * P + 3), 16)
        self.assertIsNone(hp.partial_block(17 * P))
        self.assertIsNone(hp.partial_block(5 * P + 3))

    def test_page_table_columns_point_at_swapped_in_pages(self):
        flat = torch.full((2 * 8 + 1,), 99, dtype=torch.int32)
        topk = torch.tensor([[3, -1, 5], [0, 7, -1]])
        pages = torch.tensor([[11, 0, 12], [13, 14, 0]], dtype=torch.int32)
        safe, valid = sanitize_topk_blocks(topk, torch.tensor([6 * P, 8 * P]))
        self.assertEqual(safe.tolist(), [[3, 5, 5], [0, 7, 7]])
        scatter_selected_pages(flat, safe, pages, valid, 8)
        table = flat[:-1].view(2, 8)
        self.assertEqual(table[0, 3].item(), 11)
        self.assertEqual(table[0, 5].item(), 12)
        self.assertEqual(table[1, 0].item(), 13)
        self.assertEqual(table[1, 7].item(), 14)
        self.assertEqual(int((table != 99).sum()), 4)

    def test_host_page_table_follows_the_token_table(self):
        rows = torch.full((2, 3 * P), -1, dtype=torch.int64)
        rows[0, : 2 * P] = torch.cat([9 * P + torch.arange(P), 2 * P + torch.arange(P)])
        self.assertEqual(host_page_rows(rows).tolist(), [[9, 2, -1], [-1, -1, -1]])

    def test_long_decode_reads_the_selected_blocks_bytes(self):
        """A 2,500-token prompt staged to host, decoded past a page boundary: every
        selected block's device page holds that block's bytes."""
        hot, dbs = 16, 16 * P
        pool = make_pool(size=40 * P, layers=1, ratio=4)
        host = make_host(pool)
        hp = HiSparseNvfp4HotPages(
            layer_num=1,
            max_num_reqs=2,
            host_table_width=160 * P,
            device_buffer_size=dbs,
            device="cpu",
        )
        r, n = 1, 2500  # 20 blocks, last partial (block 19, 68 tokens)
        prompt_pages = list(range(2, 22))
        dev = torch.cat([p * P + torch.arange(P) for p in prompt_pages])[:n]
        fill_tokens(pool, 0, dev.tolist(), [t // P + 1 for t in range(n)])
        req_to_host = torch.full((2, 160 * P), -1, dtype=torch.int64)
        req_to_host[r, : 20 * P] = torch.cat(
            [(40 + b) * P + torch.arange(P) for b in range(20)]
        )
        host.backup_from_device_all_layer(
            pool.main_pool, req_to_host[r, :n], dev, "kernel"
        )
        # The hot buffer keeps the prompt's first 17 device pages (16 + reserved).
        buffer_row = dev[: dbs + P].clone()
        hp.bind(r, buffer_row, dbs + P)
        hp.reset(r, resident_blocks=True)
        self.assertEqual(hp.hot_pages[0, r].tolist(), prompt_pages[:17])
        block = hp.partial_block(n)
        host.load_pages_all_layer(
            req_to_host[r, block * P : block * P + 1] // P,
            buffer_row[dbs : dbs + 1] // P,
        )
        # Decode up to block 20's first token: block 19 completes in the reserved page.
        seq = 20 * P + 1
        ((_, done, slot),) = hp.plan_page_backups([seq], [r], [False])
        self.assertEqual((done, slot), (19, hot))
        host.backup_pages_all_layer(
            req_to_host[r, done * P : done * P + 1] // P,
            buffer_row[slot * P : slot * P + 1] // P,
        )
        hp.refresh_host_pages(req_to_host, torch.tensor([r]))
        selected = torch.tensor([[0, 19, 17, 5, 18, 20] + [-1] * 10], dtype=torch.int32)
        blocks, pages, valid = hp.swap_in(
            swap_in_fn=emulate_swap_in,
            top_k_blocks=selected,
            req_pool_indices=torch.tensor([r]),
            seq_lens=torch.tensor([seq]),
            host_layer=0,
            host_rows=host.layer_rows(0),
            device_rows=pool.main_pool.rows[0],
            num_real_reqs=torch.tensor([1]),
            block_size=256,
        )
        rows = pool.main_pool.rows[0]
        for i, b in enumerate(selected[0].tolist()):
            if b < 0:
                self.assertFalse(bool(valid[0, i]))
                continue
            page = int(pages[0, i])
            if b == 20:  # the newest block is the reserved page
                self.assertEqual(page, prompt_pages[16])
                continue
            self.assertEqual(rows[page, 0].item(), b + 1, f"block {b}")
            self.assertEqual(rows[page, 9216].item(), (b + 101) % 256)

    def test_short_request_lanes_past_its_block_count_still_resolve(self):
        hp = HiSparseNvfp4HotPages(
            layer_num=1,
            max_num_reqs=2,
            host_table_width=32 * P,
            device_buffer_size=16 * P,
            device="cpu",
        )
        hp.bind(1, torch.cat([p * P + torch.arange(P) for p in (7, 3, 9)]), 3 * P)
        hp.reset(1, resident_blocks=True)
        selected = torch.tensor([[-1] * 10 + [2, 0, -1, 1, -1, -1]], dtype=torch.int32)
        _, pages, valid = hp.swap_in(
            swap_in_fn=emulate_swap_in,
            top_k_blocks=selected,
            req_pool_indices=torch.tensor([1]),
            seq_lens=torch.tensor([2 * P + 5]),
            host_layer=0,
            host_rows=torch.zeros(4, ROW, dtype=torch.uint8),
            device_rows=torch.zeros(12, ROW, dtype=torch.uint8),
            num_real_reqs=torch.tensor([1]),
            block_size=256,
        )
        got = {int(b): int(p) for b, p, v in zip(selected[0], pages[0], valid[0]) if v}
        self.assertEqual(got, {2: 9, 0: 7, 1: 3})


class TestBudgetAndRefusals(CustomTestCase):
    def test_cell_bytes_match_the_allocated_pool(self):
        # M3.1-Flash at attention TP4: 60 layers, one KV head.
        self.assertEqual(msa_v1_cell_bytes(60, 1, 128, 128), 12960)
        self.assertEqual(
            msa_v1_cell_bytes(60, 1, 128, 128, index_tokens_per_token=4),
            60 * (144 + 72 * 4),
        )
        size, ratio = 8 * P, 4
        pool = make_pool(size=size, layers=3, ratio=ratio)
        allocated = sum(pool.get_kv_size_bytes())
        budget = msa_v1_cell_bytes(3, 1, 128, 128, index_tokens_per_token=ratio) * size
        # Only each sub-pool's one padding page per layer is outside the budget.
        self.assertEqual(allocated - budget, 3 * (ROW + INDEX_ROW))

    def test_unsupported_combinations_are_refused(self):
        base = dict(
            enable_hisparse=True,
            speculative_algorithm=None,
            disaggregation_mode="null",
            enable_nvidia_megakernel=False,
        )
        with override_platform(is_hip=False):
            validate_nvfp4_hisparse(SimpleNamespace(**base))
            validate_nvfp4_hisparse(
                SimpleNamespace(
                    **(
                        base
                        | dict(enable_hisparse=False, speculative_algorithm="DSPARK")
                    )
                )
            )
            for bad, msg in (
                (dict(speculative_algorithm="DSPARK"), "speculative"),
                (dict(speculative_algorithm="DFLASH"), "speculative"),
                (dict(disaggregation_mode="decode"), "disaggregation"),
                (dict(enable_nvidia_megakernel=True), "megakernel"),
            ):
                with self.assertRaisesRegex(ValueError, msg):
                    validate_nvfp4_hisparse(SimpleNamespace(**(base | bad)))
        with override_platform(is_hip=True):
            with self.assertRaisesRegex(ValueError, "ROCm"):
                validate_nvfp4_hisparse(SimpleNamespace(**base))


if __name__ == "__main__":
    unittest.main()
