"""DeepSeek-V4 HiSparse with some ratio-4 layers kept resident in device memory
(SGLANG_HISPARSE_RESIDENT_LAYERS): pool split, layer routing and layer selection."""

import os
import unittest
from unittest import mock

import torch

from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
    DeepSeekV4TokenToKVPool,
    HiSparseC4DevicePool,
)
from sglang.srt.mem_cache.sparsity.factory import hisparse_resident_layers
from sglang.srt.runtime_context import get_context, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

RATIOS = [0, 4, 128, 4, 128, 4]  # ratio-4 layers: 1, 3, 5
ENV = "SGLANG_HISPARSE_RESIDENT_LAYERS"


def _pool(page_size=256, full_size=256 * 16):
    return DeepSeekV4TokenToKVPool(
        max_num_reqs=4,
        swa_size=full_size,
        c4_size=full_size // 8,  # HiSparse hot pool: half of the logical C4 space
        c128_size=full_size // 128,  # sizes the C4 logical index space
        c4_state_pool_size=16,
        c128_state_pool_size=16,
        page_size=page_size,
        swa_page_size=page_size,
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


class TestHiSparseResidentLayers(CustomTestCase):
    def setUp(self):
        # The pool reads its config from the bags.
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        override = get_context().override_server_args(page_size=256)
        override.install()
        self.addCleanup(override.restore)

    def test_layer_selection(self):
        c4 = list(range(2, 43, 2))  # DeepSeek-V4-Flash: 21 ratio-4 layers
        with mock.patch.dict(os.environ, {ENV: "5"}):
            self.assertEqual(sorted(hisparse_resident_layers(c4)), [6, 14, 22, 30, 38])
        with mock.patch.dict(os.environ, {ENV: "6,14"}):
            self.assertEqual(sorted(hisparse_resident_layers(c4)), [6, 14])
        with mock.patch.dict(os.environ, {ENV: ""}):
            self.assertEqual(hisparse_resident_layers(c4), frozenset())
        for bad in ("21", "3,5", "-1"):
            with mock.patch.dict(os.environ, {ENV: bad}):
                with self.assertRaises(ValueError):
                    hisparse_resident_layers(c4)

    def test_default_keeps_every_c4_layer_in_the_hisparse_pool(self):
        with mock.patch.dict(os.environ, {ENV: ""}):
            pool = _pool()
        self.assertIsNone(pool.c4_resident_kv_pool)
        self.assertEqual(pool.c4_kv_pool.layer_num, 3)
        for layer in (1, 3, 5):
            self.assertIs(pool.layer_mapping[layer].compress_kv_pool, pool.c4_kv_pool)

    def test_resident_layer_gets_a_full_size_pool_of_its_own(self):
        with mock.patch.dict(os.environ, {ENV: "3,"}):
            pool = _pool()
        self.assertEqual(pool.c4_resident_layer_ids, frozenset({3}))
        hot, resident = pool.c4_kv_pool, pool.c4_resident_kv_pool
        self.assertIsInstance(hot, HiSparseC4DevicePool)
        self.assertNotIsInstance(resident, HiSparseC4DevicePool)
        self.assertEqual((hot.layer_num, resident.layer_num), (2, 1))
        # The resident pool spans the logical C4 index space; the hot pool is smaller.
        self.assertEqual(resident.size, pool.c4_logical_size)
        self.assertLess(hot.size, resident.size)
        self.assertEqual(resident.page_size, hot.page_size)

        items = {layer: pool.layer_mapping[layer] for layer in (1, 3, 5)}
        self.assertIs(items[3].compress_kv_pool, resident)
        self.assertEqual(items[3].compress_layer_id, 0)
        self.assertIs(items[1].compress_kv_pool, hot)
        self.assertIs(items[5].compress_kv_pool, hot)
        self.assertEqual(
            (items[1].compress_layer_id, items[5].compress_layer_id), (0, 1)
        )
        # Reads of a resident layer reach its own buffer, not a hot-pool layer.
        self.assertEqual(
            pool.get_extra_key_buffer(3).data_ptr(),
            resident.get_key_buffer(0).data_ptr(),
        )
        self.assertEqual(
            pool.get_extra_key_buffer(5).data_ptr(), hot.get_key_buffer(1).data_ptr()
        )
        self.assertNotEqual(
            pool.get_extra_key_buffer(3).data_ptr(),
            pool.get_extra_key_buffer(1).data_ptr(),
        )
        self.assertEqual(
            pool.get_extra_key_page_size(3), pool.get_extra_key_page_size(1)
        )

    def test_resident_layer_has_index_keys_of_its_own(self):
        # Resident layer 3 and offloaded layer 1 both have compress_layer_id 0; their
        # index keys live in the one ratio-4 indexer pool and must not overlap.
        with mock.patch.dict(os.environ, {ENV: "3,"}):
            pool = _pool()
        self.assertEqual(pool.index_pools[4].layer_num, 3)
        self.assertEqual([pool.index_layer_id(l) for l in (1, 3, 5)], [0, 2, 1])
        # The top-k capture keeps the model's ratio-4 layer order.
        self.assertEqual(
            [pool.indexer_capture_layer_id(l) for l in (1, 3, 5)], [0, 1, 2]
        )
        ptrs = {l: pool.get_index_k_with_scale_buffer(l).data_ptr() for l in (1, 3, 5)}
        self.assertEqual(len(set(ptrs.values())), 3)

        with mock.patch.dict(os.environ, {ENV: ""}):
            pool = _pool()
        self.assertEqual(
            [pool.index_layer_id(l) for l in (1, 3, 5)],
            [pool.layer_mapping[l].compress_layer_id for l in (1, 3, 5)],
        )
        self.assertEqual(
            [pool.indexer_capture_layer_id(l) for l in (1, 3, 5)],
            [pool.layer_mapping[l].compress_layer_id for l in (1, 3, 5)],
        )

    def test_count_spreads_over_the_stage_layers(self):
        with mock.patch.dict(os.environ, {ENV: "1"}):
            pool = _pool()
        self.assertEqual(pool.c4_resident_layer_ids, frozenset({3}))

    def test_the_pool_configurator_prices_resident_layers_on_the_device(self):
        from sglang.srt.model_executor.pool_configurator import DSV4PoolConfigurator

        cfg = object.__new__(DSV4PoolConfigurator)
        cfg.c4_shrink_factor = 2
        cfg.stage_owner_layers = {4: [1, 3, 5]}
        cfg._get_paged_kv_bytes_per_token = lambda ratio: 584.0
        cfg.indexer_bytes_per_token = 128.0
        with mock.patch.dict(os.environ, {ENV: ""}):
            offloaded = cfg._compressed_bytes_per_full_token(4)
        self.assertAlmostEqual(offloaded, 584.0 / 8 + 32.0)
        # One of three layers holds the whole history: (2 / 2 + 1) / 3 of 584 / 4.
        with mock.patch.dict(os.environ, {ENV: "1"}):
            mixed = cfg._compressed_bytes_per_full_token(4)
        self.assertAlmostEqual(mixed, 2 / 3 * 584.0 / 4 + 32.0)
        # Without HiSparse the pool holds everything already.
        cfg.c4_shrink_factor = 1
        with mock.patch.dict(os.environ, {ENV: "1"}):
            self.assertAlmostEqual(
                cfg._compressed_bytes_per_full_token(4), 584.0 / 4 + 32.0
            )

    def test_resident_layers_are_logged_for_the_sizing_tools(self):
        # choose_resident_layers.py reads this line from a server log.
        import re

        with (
            mock.patch.dict(os.environ, {ENV: "3,"}),
            self.assertLogs(
                "sglang.srt.mem_cache.deepseek_v4_memory_pool", "INFO"
            ) as logs,
        ):
            _pool()
        found = [
            re.findall(
                r"ratio-4 layers \[([0-9, ]+)\] stay resident in device memory; "
                r"([0-9]+) offload",
                line,
            )
            for line in logs.output
        ]
        self.assertIn([("3", "2")], found)

    def test_unsupported_servers_are_refused(self):
        from types import SimpleNamespace

        def disagg(mode, backend="mooncake"):
            return mock.patch(
                "sglang.srt.runtime_context.get_disagg",
                lambda: SimpleNamespace(
                    disaggregation_mode=mode, disaggregation_transfer_backend=backend
                ),
            )

        with mock.patch.dict(os.environ, {ENV: "3,"}):
            for mode, backend in (("decode", "mooncake"), ("prefill", "fake")):
                with (
                    self.subTest(mode=mode, backend=backend),
                    disagg(mode, backend),
                    self.assertRaisesRegex(ValueError, "PD disaggregation"),
                ):
                    _pool()
            # A decode-only emulation runs the decode path only.
            with disagg("decode", "fake"):
                self.assertEqual(_pool().c4_resident_layer_ids, frozenset({3}))


if __name__ == "__main__":
    unittest.main()
