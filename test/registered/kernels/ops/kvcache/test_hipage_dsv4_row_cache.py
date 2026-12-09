"""HiPage's row-cache copy of DeepSeek-V4 ratio-4 rows against a byte reference.

A V4 ratio-4 row is not contiguous in its page: its 576 value bytes sit at
slot * 576 and its 8 scale bytes at 64 * 576 + slot * 8. A copy that moved the
wrong bytes would hand attention another row's scales."""

import unittest

import numpy as np
import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")

PAGE = 64
PAGE_BYTES = 37440  # 64 slots of 584 B padded to 576 B units
VALUE_BYTES = 576
SCALE_BYTES = 8
NUM_PAGES = 12


def _reference(buf: torch.Tensor, src: list, dst: list) -> torch.Tensor:
    out = buf.clone()
    pages = out.view(NUM_PAGES, PAGE_BYTES)
    for s, d in zip(src, dst):
        sp, so = divmod(s, PAGE)
        dp, do = divmod(d, PAGE)
        v = slice(so * VALUE_BYTES, (so + 1) * VALUE_BYTES)
        pages[dp, do * VALUE_BYTES : (do + 1) * VALUE_BYTES] = buf.view(
            NUM_PAGES, PAGE_BYTES
        )[sp, v]
        sc = PAGE * VALUE_BYTES
        pages[dp, sc + do * SCALE_BYTES : sc + (do + 1) * SCALE_BYTES] = buf.view(
            NUM_PAGES, PAGE_BYTES
        )[sp, sc + so * SCALE_BYTES : sc + (so + 1) * SCALE_BYTES]
    return out


class TestHiPageDSV4RowCacheCopy(CustomTestCase):
    def test_a_row_moves_its_value_and_its_scale_only(self):
        from sglang.kernels.ops.kvcache import hipage_paging as kernels

        gen = torch.Generator().manual_seed(0)
        layers = [
            torch.randint(0, 256, (NUM_PAGES * PAGE_BYTES,), generator=gen)
            .to(torch.uint8)
            .cuda()
            for _ in range(2)
        ]
        ptrs = torch.from_numpy(
            np.array([[layer.data_ptr() for layer in layers]], dtype=np.uint64)
        ).cuda()
        # Rows from several pages to slots of others, the first and last slot of a page included.
        src = [0, 63, 64 + 5, 3 * PAGE + 17, 7 * PAGE + 63, 2 * PAGE + 40]
        dst = [
            9 * PAGE,
            9 * PAGE + 63,
            10 * PAGE + 1,
            11 * PAGE + 2,
            10 * PAGE,
            8 * PAGE,
        ]
        cap = 256
        src_t = torch.zeros(cap, dtype=torch.int32, device="cuda")
        dst_t = torch.zeros(cap, dtype=torch.int32, device="cuda")
        src_t[: len(src)] = torch.tensor(src, dtype=torch.int32)
        dst_t[: len(dst)] = torch.tensor(dst, dtype=torch.int32)
        total = torch.tensor([len(src)], dtype=torch.int32, device="cuda")
        want = [_reference(layer, src, dst) for layer in layers]
        val_w = VALUE_BYTES // 8
        for nb in (1, 4):
            for layer in range(2):
                kernels.row_cache_copy_dsv4[(nb,)](
                    ptrs,
                    layer,
                    src_t,
                    dst_t,
                    total,
                    NB=nb,
                    RPI=64,
                    PAGE=PAGE,
                    PAGE_W=PAGE_BYTES // 8,
                    VAL_W=val_w,
                    SCALE_OFF_W=PAGE * VALUE_BYTES // 8,
                    TILE=1 << (val_w - 1).bit_length(),
                    num_warps=8,
                )
            torch.cuda.synchronize()
            for layer in range(2):
                self.assertTrue(torch.equal(layers[layer], want[layer]))


if __name__ == "__main__":
    unittest.main()
