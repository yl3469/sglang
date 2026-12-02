"""DSA HiSparse (GLM-5.x, DeepSeek-V3.2) with some attention layers kept resident in
device memory (SGLANG_HISPARSE_RESIDENT_LAYERS): layer selection, the pool's
per-layer buffers and address translation, the decode page table of a resident
layer, and the coordinator's prefetch groups and preload."""

import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.managers.hisparse_coordinator import (
    HiSparseCoordinator,
    _build_prefetch_groups,
)
from sglang.srt.mem_cache.hisparse_memory_pool import (
    HiSparseDSATokenToKVPool,
    hisparse_resident_page_table,
)
from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool
from sglang.srt.mem_cache.sparsity.factory import (
    check_hisparse_resident_layers_supported,
    dsa_hisparse_resident_layers,
    hisparse_resident_layers,
)
from sglang.srt.runtime_context import get_context, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ENV = "SGLANG_HISPARSE_RESIDENT_LAYERS"
PAGE = 64
SIZE = 4 * PAGE  # device pool tokens
RATIO = 2  # logical pool = 8 pages
LAYERS = 4
KV_DIM = 576  # kv_lora_rank 512 + rope 64


def _pool(resident=frozenset(), start_layer=None, end_layer=None):
    return HiSparseDSATokenToKVPool(
        size=SIZE,
        page_size=PAGE,
        kv_lora_rank=512,
        dtype=torch.bfloat16,
        qk_rope_head_dim=64,
        layer_num=LAYERS,
        device="cpu",
        index_head_dim=128,
        enable_memory_saver=False,
        kv_cache_dim=KV_DIM,
        start_layer=start_layer,
        end_layer=end_layer,
        host_to_device_ratio=RATIO,
        resident_layer_ids=resident,
    )


def _bare_pool(resident, mapping):
    """A pool with only what the translation doors read (no buffers)."""
    pool = object.__new__(HiSparseDSATokenToKVPool)
    pool.hs_resident_layer_ids = frozenset(resident)
    pool._hs_resident_local = frozenset(resident)
    pool.start_layer = 0
    pool.page_size = PAGE
    pool.size = SIZE
    pool._hs_logical_size = SIZE * RATIO
    pool.register_mapping(mapping)
    return pool


class _ContextCase(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        override = get_context().override_server_args(page_size=PAGE)
        override.install()
        self.addCleanup(override.restore)


class TestLayerSelection(_ContextCase):
    def test_count_and_list_over_the_stage_attention_layers(self):
        with mock.patch.dict(os.environ, {ENV: "2"}):
            self.assertEqual(sorted(dsa_hisparse_resident_layers(0, 8)), [2, 6])
            # A later pipeline stage picks among its own layers.
            self.assertEqual(sorted(dsa_hisparse_resident_layers(8, 16)), [10, 14])
        with mock.patch.dict(os.environ, {ENV: "9,12"}):
            self.assertEqual(sorted(dsa_hisparse_resident_layers(8, 16)), [9, 12])
        with mock.patch.dict(os.environ, {ENV: ""}):
            self.assertEqual(dsa_hisparse_resident_layers(0, 8), frozenset())

    def test_errors_name_the_candidate_kind(self):
        with mock.patch.dict(os.environ, {ENV: "3,"}):
            with self.assertRaisesRegex(ValueError, "not attention layers"):
                dsa_hisparse_resident_layers(8, 16)
        with mock.patch.dict(os.environ, {ENV: "8"}):
            with self.assertRaisesRegex(ValueError, "one attention layer offloaded"):
                dsa_hisparse_resident_layers(0, 8)
        # DeepSeek-V4 keeps its wording.
        with mock.patch.dict(os.environ, {ENV: "1,"}):
            with self.assertRaisesRegex(ValueError, "not ratio-4 layers"):
                hisparse_resident_layers([2, 4])

    def test_unsupported_deployments_are_rejected(self):
        check_hisparse_resident_layers_supported()  # same-server prefill and decode
        cases = [
            (dict(disaggregation_mode="prefill"), "PD disaggregation"),
            (
                dict(
                    disaggregation_mode="decode",
                    disaggregation_transfer_backend="mooncake",
                ),
                "PD disaggregation",
            ),
            (dict(enable_hierarchical_cache=True), "hierarchical-cache"),
        ]
        for fields, message in cases:
            with self.subTest(**fields):
                override = get_context().override_server_args(**fields)
                override.install()
                try:
                    with self.assertRaisesRegex(ValueError, message):
                        check_hisparse_resident_layers_supported()
                finally:
                    override.restore()
        # A decode server with the fake transfer backend receives no KV.
        override = get_context().override_server_args(
            disaggregation_mode="decode", disaggregation_transfer_backend="fake"
        )
        override.install()
        self.addCleanup(override.restore)
        check_hisparse_resident_layers_supported()


class TestResidentPool(_ContextCase):
    def test_resident_layer_holds_the_logical_pool(self):
        pool = _pool(resident=frozenset({1}))
        rows = [buf.shape[0] for buf in pool.kv_buffer]
        logical = SIZE * RATIO
        self.assertEqual(rows, [SIZE + PAGE, logical + PAGE, SIZE + PAGE, SIZE + PAGE])
        self.assertEqual(pool.index_buf_size, logical)
        self.assertTrue(pool.is_resident_layer(1))
        self.assertFalse(pool.is_resident_layer(0))
        # Slot-to-slot copies (accepted draft tokens) cover the offloaded layers only.
        ptrs, strides = pool._hs_offloaded_copy_tables()
        torch.testing.assert_close(ptrs, pool.data_ptrs[[0, 2, 3]])
        self.assertEqual(strides.numel(), 3)

    def test_default_pool_is_unchanged(self):
        pool = _pool()
        self.assertEqual({buf.shape[0] for buf in pool.kv_buffer}, {SIZE + PAGE})
        ptrs, _ = pool._hs_offloaded_copy_tables()
        torch.testing.assert_close(ptrs, pool.data_ptrs)

    def test_resident_ids_are_model_layer_ids(self):
        # The second pipeline stage: model layers 4..7 are pool layers 0..3.
        pool = _pool(resident=frozenset({6}), start_layer=4, end_layer=8)
        self.assertEqual(pool.kv_buffer[2].shape[0], SIZE * RATIO + PAGE)
        self.assertEqual(pool.kv_buffer[0].shape[0], SIZE + PAGE)
        self.assertTrue(pool.is_resident_layer(6))
        self.assertFalse(pool.is_resident_layer(2))

    def test_paged_residency_is_rejected(self):
        with mock.patch.dict(os.environ, {"SGLANG_HISPARSE_PAGED": "1"}):
            with self.assertRaisesRegex(ValueError, "SGLANG_HISPARSE_PAGED"):
                _pool(resident=frozenset({1}))

    def test_resident_layer_skips_the_hisparse_translation(self):
        mapping = torch.arange(SIZE * RATIO + PAGE, dtype=torch.int64) % SIZE + 1000
        pool = _bare_pool({1}, mapping)
        loc = torch.tensor([5, 300, 450], dtype=torch.int64)
        k_nope, k_rope = torch.zeros(3, 1, 512), torch.zeros(3, 1, 64)
        pool.kv_buffer = [object(), "resident-buffer"]

        def layer(i):
            return SimpleNamespace(layer_id=i)

        written = []
        with mock.patch.object(
            HiSparseDSATokenToKVPool,
            "_write_mla_kv_buffer",
            lambda self, buf, loc, *a: written.append((buf, loc)),
        ):
            pool.set_mla_kv_buffer(layer(1), loc, k_nope, k_rope)
        self.assertEqual(written[0][0], "resident-buffer")
        torch.testing.assert_close(written[0][1], loc)

        with mock.patch.object(MLATokenToKVPool, "set_mla_kv_buffer") as parent_set:
            pool.set_mla_kv_buffer(layer(0), loc, k_nope, k_rope)
            torch.testing.assert_close(parent_set.call_args.args[1], mapping[loc])

        with mock.patch.object(MLATokenToKVPool, "get_mla_kv_buffer") as parent_get:
            pool.get_mla_kv_buffer(layer(1), loc)
            torch.testing.assert_close(parent_get.call_args.args[1], loc)
            pool.get_mla_kv_buffer(layer(0), loc)
            torch.testing.assert_close(parent_get.call_args.args[1], mapping[loc])
            # The router passes the layer to address as an override.
            pool.get_mla_kv_buffer(layer(0), loc, layer_id_override=1)
            torch.testing.assert_close(parent_get.call_args.args[1], loc)

        with mock.patch.object(MLATokenToKVPool, "set_kv_buffer") as parent_set_kv:
            pool.set_kv_buffer(layer(1), loc, k_nope, None)
            torch.testing.assert_close(parent_set_kv.call_args.args[1], loc)
            pool.set_kv_buffer(layer(0), loc, k_nope, None)
            torch.testing.assert_close(parent_set_kv.call_args.args[1], mapping[loc])


class TestResidentPageTable(CustomTestCase):
    def setUp(self):
        # req_to_token[r, p] = 100 * r + p: a position's logical loc.
        self.req_to_token = (
            torch.arange(4)[:, None] * 100 + torch.arange(16)[None, :]
        ).to(torch.int32)

    def test_decode_rows_map_positions_and_keep_padding(self):
        req_pool_indices = torch.tensor([2, 0])
        topk = torch.tensor([[3, 0, -1], [7, -1, -1]], dtype=torch.int32)
        out = hisparse_resident_page_table(self.req_to_token, req_pool_indices, topk)
        self.assertEqual(out.dtype, torch.int32)
        torch.testing.assert_close(
            out, torch.tensor([[203, 200, -1], [7, -1, -1]], dtype=torch.int32)
        )

    def test_verify_rows_repeat_each_request_per_draft_step(self):
        req_pool_indices = torch.tensor([1, 3])
        topk = torch.tensor([[0, 4], [1, 5], [2, -1], [9, 10], [11, -1], [12, 13]])
        out = hisparse_resident_page_table(
            self.req_to_token, req_pool_indices, topk, num_steps=3
        )
        torch.testing.assert_close(
            out,
            torch.tensor(
                [[100, 104], [101, 105], [102, -1], [309, 310], [311, -1], [312, 313]],
                dtype=torch.int32,
            ),
        )

    def test_rows_past_the_requests_are_padding(self):
        # Eager DP attention pads top-k past the batch.
        out = hisparse_resident_page_table(
            self.req_to_token, torch.tensor([1]), torch.tensor([[2, 3], [4, 5]])
        )
        torch.testing.assert_close(
            out, torch.tensor([[102, 103], [-1, -1]], dtype=torch.int32)
        )


class TestCoordinator(CustomTestCase):
    def test_prefetch_groups_without_resident_layers(self):
        flags = [False, True, True, False, True, True]
        groups, slot = _build_prefetch_groups(flags)
        self.assertEqual(groups, {0: [1, 2], 3: [4, 5]})
        self.assertEqual(slot, [0, 0, 1, 0, 0, 1])
        with self.assertRaises(AssertionError):
            _build_prefetch_groups([True, False])

    def test_resident_skip_layer_leaves_its_group(self):
        flags = [False, True, True, False, True, True]
        groups, slot = _build_prefetch_groups(flags, frozenset({1, 5}))
        self.assertEqual(groups, {0: [2], 3: [4]})
        self.assertEqual((slot[2], slot[4]), (0, 0))

    def test_resident_anchor_hands_its_group_to_the_next_offloaded_layer(self):
        flags = [False, True, True, True, False, True]
        groups, slot = _build_prefetch_groups(flags, frozenset({0}))
        # Layer 1 swaps in for itself and anchors 2 and 3.
        self.assertEqual(groups, {1: [2, 3], 4: [5]})
        self.assertEqual(slot[2:4], [0, 1])
        # A whole group resident: the next compute layer starts afresh.
        groups, _ = _build_prefetch_groups(flags, frozenset({0, 1, 2, 3}))
        self.assertEqual(groups, {4: [5]})
        # A lone skip layer after a resident anchor is an anchor with no group.
        groups, _ = _build_prefetch_groups(flags, frozenset({0, 2, 3}))
        self.assertEqual(groups, {4: [5]})

    def test_preload_skips_resident_layers(self):
        coordinator = object.__new__(HiSparseCoordinator)
        coordinator.is_m3_hisparse = False
        coordinator.is_dsv4_hisparse = False
        coordinator._resident_pool_layers = frozenset({1, 2})
        coordinator.mem_pool_device = SimpleNamespace(layer_num=LAYERS)
        coordinator.mem_pool_host = mock.Mock()
        coordinator.req_to_host_pool = torch.zeros(2, 8, dtype=torch.int64)
        coordinator.req_to_device_buffer = torch.zeros(2, 8, dtype=torch.int64)
        req = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=1, kv_allocated_len=4))
        coordinator._preload_to_device_buffer(req)
        loaded = [
            call.args[3]
            for call in coordinator.mem_pool_host.load_to_device_per_layer.call_args_list
        ]
        self.assertEqual(loaded, [0, 3])


if __name__ == "__main__":
    unittest.main()
