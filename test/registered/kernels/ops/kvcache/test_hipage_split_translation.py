"""HiPage split context: the widened-slot translation against a torch reference.

Slot s of a context split over N GPUs is row s // N of shard s % N; the pool maps its
logical rows to physical rows and keeps the shard, so the owner rule of every reader
and writer applies to the translated slot unchanged."""

import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _reference(mapping: torch.Tensor, slots: torch.Tensor, n: int) -> torch.Tensor:
    slots = slots.to(torch.int64)
    clamped = slots.clamp(min=0)
    placed = mapping[clamped // n] * n + clamped % n
    return torch.where(slots >= 0, placed, slots)


class TestHiPageSplitTranslation(CustomTestCase):
    def test_matches_the_reference(self):
        from sglang.kernels.ops.kvcache.hipage_resident import (
            translate_split_locations,
        )

        generator = torch.Generator().manual_seed(0)
        num_rows = 5000
        mapping = torch.randperm(num_rows, generator=generator) + 64
        mapping = torch.cat([mapping, torch.tensor([-1])]).cuda()
        for n in (1, 2, 4, 8):
            for dtype in (torch.int32, torch.int64):
                with self.subTest(shards=n, dtype=dtype):
                    slots = torch.randint(
                        0, num_rows * n, (777,), generator=generator, dtype=dtype
                    )
                    slots[::50] = -1  # padding
                    slots = slots.cuda()
                    out = translate_split_locations(mapping, slots, shard_count=n)
                    self.assertEqual(out.dtype, torch.int64)
                    torch.testing.assert_close(out, _reference(mapping, slots, n))
                    # The shard survives the translation.
                    real = slots >= 0
                    self.assertTrue(bool((out[real] % n == slots[real] % n).all()))

    def test_a_strided_view_and_no_rows(self):
        from sglang.kernels.ops.kvcache.hipage_resident import (
            translate_split_locations,
        )

        mapping = torch.cat([torch.arange(100) * 3 + 7, torch.tensor([-1])]).cuda()
        table = torch.arange(400, dtype=torch.int32, device="cuda").view(100, 4)
        column = table[:, 1]
        torch.testing.assert_close(
            translate_split_locations(mapping, column, shard_count=4),
            _reference(mapping, column, 4),
        )
        empty = torch.empty(0, dtype=torch.int64, device="cuda")
        self.assertEqual(
            translate_split_locations(mapping, empty, shard_count=4).numel(), 0
        )


if __name__ == "__main__":
    unittest.main()
