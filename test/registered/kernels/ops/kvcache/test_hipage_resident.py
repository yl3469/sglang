"""Slot tables of HiSparse resident requests against gather references."""

import os
import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

NUM_REQUEST_SLOTS = 6
MAX_CONTEXT_LEN = 700
NUM_TOP_K = 300


def _request_tables():
    """Request slots 1 and 4 are resident; every request's positions map to distinct rows."""
    generator = torch.Generator().manual_seed(0)
    num_logical = NUM_REQUEST_SLOTS * MAX_CONTEXT_LEN
    req_to_token = torch.randperm(num_logical, generator=generator, dtype=torch.int32)
    req_to_token = req_to_token.view(NUM_REQUEST_SLOTS, MAX_CONTEXT_LEN).cuda()
    mapping = torch.randperm(num_logical, generator=generator) + 1000
    resident = torch.tensor([0, 1, 0, 0, 1, 0], dtype=torch.int8, device="cuda")
    return req_to_token, mapping.cuda(), resident


class TestHiSparseResidentRows(CustomTestCase):
    def test_only_resident_queries_are_rewritten(self):
        """Buffered rows hold the swap-in kernel's output and padded rows its -1 fill;
        a translation that touched them would hand attention another request's rows."""
        from sglang.kernels.ops.kvcache.hipage_resident import translate_resident_rows

        req_to_token, mapping, resident = _request_tables()
        req_pool_indices = torch.tensor([4, 0, 1, 2, 4], device="cuda")
        for num_steps in (1, 3):
            with self.subTest(num_steps=num_steps):
                num_reqs = req_pool_indices.numel()
                shape = (
                    (num_reqs, NUM_TOP_K)
                    if num_steps == 1
                    else (num_reqs, num_steps, NUM_TOP_K)
                )
                top_k = torch.randint(-2, MAX_CONTEXT_LEN, shape, dtype=torch.int32)
                top_k = top_k.cuda()
                # Each step of a request sees a different length, as in a verify batch.
                seq_lens = torch.randint(
                    1, MAX_CONTEXT_LEN, (num_reqs * num_steps,), dtype=torch.int32
                ).cuda()
                output = torch.full(shape, -7, dtype=torch.int32, device="cuda")
                # The last batch row is CUDA-graph padding although its slot is resident.
                num_real_reqs = torch.tensor(
                    [num_reqs - 1], dtype=torch.int32, device="cuda"
                )

                translate_resident_rows(
                    top_k=top_k,
                    req_pool_indices=req_pool_indices,
                    seq_lens=seq_lens,
                    resident=resident,
                    req_to_token=req_to_token,
                    mapping=mapping,
                    num_real_reqs=num_real_reqs,
                    output=output,
                )

                positions = top_k.view(num_reqs, num_steps, NUM_TOP_K).long()
                lengths = seq_lens.view(num_reqs, num_steps, 1).long()
                selected = (positions >= 0) & (positions < lengths)
                logical = req_to_token[
                    req_pool_indices.view(-1, 1, 1), positions.clamp(min=0)
                ].long()
                rewritten = (
                    resident[req_pool_indices].bool()
                    & (torch.arange(num_reqs, device="cuda") < num_reqs - 1)
                ).view(-1, 1, 1)
                expected = torch.where(
                    rewritten,
                    torch.where(selected, mapping[logical], -1),
                    -7,
                ).to(torch.int32)
                torch.testing.assert_close(
                    output.view(num_reqs, num_steps, NUM_TOP_K),
                    expected,
                    rtol=0,
                    atol=0,
                )

    def test_masked_lengths_follow_the_request_of_each_query(self):
        """Under speculative decoding one request owns num_steps consecutive queries; a
        mask indexed per query instead would leave resident queries with their length and
        the swap-in kernel would evict into a hot buffer the request does not have."""
        from sglang.kernels.ops.kvcache.hipage_resident import mask_resident_seq_lens

        _, _, resident = _request_tables()
        for num_reqs in (1, 5, 130):
            req_pool_indices = torch.randint(0, NUM_REQUEST_SLOTS, (num_reqs,)).cuda()
            for num_steps in (1, 3):
                for dtype in (torch.int32, torch.int64):
                    with self.subTest(
                        num_reqs=num_reqs, num_steps=num_steps, dtype=dtype
                    ):
                        seq_lens = torch.randint(
                            1, 1000, (num_reqs * num_steps,), dtype=dtype
                        ).cuda()
                        original = seq_lens.clone()

                        masked = mask_resident_seq_lens(
                            seq_lens=seq_lens,
                            req_pool_indices=req_pool_indices,
                            resident=resident,
                        )

                        is_resident = resident[req_pool_indices].bool()
                        expected = torch.where(
                            is_resident.repeat_interleave(num_steps), 0, original
                        )
                        torch.testing.assert_close(masked, expected, rtol=0, atol=0)
                        torch.testing.assert_close(seq_lens, original, rtol=0, atol=0)

    def test_page_table_covers_the_last_partial_page(self):
        """The top-k kernel reads the page of every position below the length, the
        partly filled last page included; entries past it may stay uninitialized."""
        from sglang.kernels.ops.kvcache.hipage_resident import resident_page_table

        page_size = 64
        num_pages = 1100
        generator = torch.Generator().manual_seed(1)
        page_table = torch.randperm(4 * num_pages, generator=generator).view(4, -1)
        page_table = page_table.to(torch.int32).cuda()
        # Every logical page is mirrored by one whole page of rows.
        row_pages = torch.randperm(4 * num_pages, generator=generator).cuda() + 3
        mapping = (
            row_pages.view(-1, 1) * page_size + torch.arange(page_size, device="cuda")
        ).view(-1)
        for dtype in (torch.int32, torch.int64):
            with self.subTest(dtype=dtype):
                seq_lens = torch.tensor(
                    [1, page_size, page_size + 1, num_pages * page_size - 5],
                    dtype=dtype,
                    device="cuda",
                )

                actual = resident_page_table(
                    page_table=page_table,
                    mapping=mapping,
                    seq_lens=seq_lens,
                    page_size=page_size,
                )

                for row, length in enumerate(seq_lens.tolist()):
                    used = -(-length // page_size)
                    torch.testing.assert_close(
                        actual[row, :used].long(),
                        row_pages[page_table[row, :used].long()],
                        rtol=0,
                        atol=0,
                    )


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


@unittest.skipUnless(
    torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1",
    "needs CUDA or TRITON_INTERPRET=1",
)
class TestHiPageResidentBlocks(CustomTestCase):
    """MiniMax-M3 selects blocks: a resident request's slot table must hold, entry by
    entry, the rows of every position of the selected block, as the block swap-in
    kernel lays out a buffered request's table and as the sparse decode kernel reads
    it (entry j at columns [j * block, (j + 1) * block))."""

    def _reference(
        self,
        top_k,
        req_pool_indices,
        seq_lens,
        resident,
        r2t,
        mapping,
        n_real,
        block,
        fill,
    ):
        num_reqs, num_top_k = top_k.shape
        expected = fill.clone()
        for row in range(min(n_real, num_reqs)):
            rid = int(req_pool_indices[row])
            if not int(resident[rid]):
                continue
            for j in range(num_top_k):
                b = int(top_k[row, j])
                for off in range(block):
                    pos = b * block + off
                    col = j * block + off
                    if b >= 0 and pos < int(seq_lens[row]):
                        expected[row, col] = int(mapping[int(r2t[rid, pos])])
                    else:
                        expected[row, col] = -1
        return expected

    def test_selected_blocks_become_their_rows(self):
        from sglang.kernels.ops.kvcache.hipage_resident import (
            translate_resident_blocks,
        )

        dev = _device()
        generator = torch.Generator().manual_seed(2)
        for block, num_top_k, dtype in ((8, 5, torch.int32), (128, 3, torch.int64)):
            with self.subTest(block=block, dtype=dtype):
                context = 6 * block
                slots = 4
                r2t = torch.randperm(slots * context, generator=generator)
                r2t = r2t.to(torch.int32).view(slots, context)
                # device rows, and host rows past host_row0 (read in place)
                mapping = torch.randperm(slots * context, generator=generator) + 10**6
                resident = torch.tensor([0, 1, 0, 1], dtype=torch.int8)
                # slot 3 twice: a buffered row (slot 0) and CUDA-graph padding (last)
                req_pool_indices = torch.tensor([3, 0, 1, 3])
                # a partial last block, a block past the length, padding entries
                seq_lens = torch.tensor([3 * block + 5, 2 * block, 6 * block, block])
                top_k = torch.tensor(
                    [
                        [3, 0, -1, 4, 1],
                        [0, 1, -1, -1, -1],
                        [5, 2, 0, 1, -1],
                        [0, 1, 2, 3, 4],
                    ]
                )[:, :num_top_k].to(dtype)
                width = num_top_k * block + 7  # the swap-in table is wider
                fill = torch.full((4, width), -7, dtype=torch.int32)
                n_real = 3

                for fill_padding in (False, True):
                    output = fill.clone().to(dev)
                    translate_resident_blocks(
                        top_k_blocks=top_k.to(dev),
                        req_pool_indices=req_pool_indices.to(dev),
                        seq_lens=seq_lens.to(dev),
                        resident=resident.to(dev),
                        req_to_token=r2t.to(dev),
                        mapping=mapping.to(dev),
                        num_real_reqs=torch.tensor([n_real], dtype=torch.int32).to(dev),
                        output=output,
                        sparse_block_size=block,
                        fill_padding=fill_padding,
                    )

                    expected = self._reference(
                        top_k,
                        req_pool_indices,
                        seq_lens,
                        resident,
                        r2t,
                        mapping,
                        n_real,
                        block,
                        fill,
                    )
                    if fill_padding:
                        # the all-resident graph: padding rows select nothing
                        expected[n_real:, : num_top_k * block] = -1
                    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
                    # the buffered row keeps the swap-in kernel's output, and so does
                    # the padded row unless asked otherwise
                    self.assertTrue(bool((output.cpu()[1] == -7).all()))
                    self.assertEqual(
                        bool((output.cpu()[3, : num_top_k * block] == -7).all()),
                        not fill_padding,
                    )


@unittest.skipUnless(
    torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1",
    "needs CUDA or TRITON_INTERPRET=1",
)
class TestHiPageResidentBlockRows(CustomTestCase):
    """MiniMax-M3.1 reads a selected block as its whole page: a resident request's
    block resolves to the row of its first token (the page is row // 128), -1 for an
    entry it does not select and -2 in every row that is not a resident request's."""

    def test_selected_blocks_become_their_first_rows(self):
        from sglang.kernels.ops.kvcache.hipage_resident import (
            translate_resident_block_rows,
        )

        dev = _device()
        page = 128
        generator = torch.Generator().manual_seed(3)
        slots, context = 4, 8 * page
        r2t = torch.randperm(slots * context, generator=generator)
        r2t = r2t.to(torch.int32).view(slots, context)
        mapping = torch.randperm(slots * context, generator=generator) + 10**6
        resident = torch.tensor([0, 1, 0, 1], dtype=torch.int8)
        # resident, buffered, resident, CUDA-graph padding (a resident slot)
        req_pool_indices = torch.tensor([1, 0, 3, 3])
        seq_lens = torch.tensor([3 * page + 5, 2 * page, 6 * page, 8 * page])
        top_k = torch.tensor(
            [
                [3, 0, -1, 4] + [-1] * 12,
                [0, 1] + [-1] * 14,
                [5, 2, 0, 6] + [-1] * 12,
                list(range(16)),
            ]
        )
        for dtype in (torch.int32, torch.int64):
            with self.subTest(dtype=dtype):
                out = translate_resident_block_rows(
                    top_k_blocks=top_k.to(dtype).to(dev),
                    req_pool_indices=req_pool_indices.to(dev),
                    seq_lens=seq_lens.to(dev),
                    resident=resident.to(dev),
                    req_to_token=r2t.to(dev),
                    mapping=mapping.to(dev),
                    num_real_reqs=torch.tensor([3], dtype=torch.int32).to(dev),
                    page_size=page,
                ).cpu()
                expected = torch.full((4, 16), -2, dtype=torch.int32)
                for row in (0, 2):
                    rid = int(req_pool_indices[row])
                    for lane, block in enumerate(top_k[row].tolist()):
                        ok = block >= 0 and block * page < int(seq_lens[row])
                        expected[row, lane] = (
                            int(mapping[int(r2t[rid, block * page])]) if ok else -1
                        )
                torch.testing.assert_close(out, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
