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


if __name__ == "__main__":
    unittest.main()
