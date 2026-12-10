# SPDX-License-Identifier: Apache-2.0
"""Page-granular HiSparse bookkeeping for MiniMax-M3.1's packed NVFP4 KV.

The M3.1 main pool stores one row per (layer, 128-token page) holding
``[K, K scale, V, V scale]`` for every KV head of the page, so one token's bytes
are four (per head) runs scattered across the row. The MSA-v1 decode kernel reads
the 16 selected blocks of a request through a page table. HiSparse on this layout
therefore moves whole pages: a 128-token block is the swap unit, a device page is
the hot-buffer slot, and attention reads a per-layer page table whose selected
columns hold device pages.

A request's hot buffer is the ``device_buffer_size // 128`` pages ``P`` of its
first prompt tokens plus one reserved page:

- a short request (``ceil(seq_len / 128) <= P``) keeps block ``b`` in hot page
  ``b`` and writes token ``pos`` to buffer column ``pos``;
- a long request writes token ``pos >= device_buffer_size`` into the reserved
  page at row ``pos % 128``; that page always holds the newest block, which the
  swap-in kernel binds to its newest slot;
- a block is copied to host, as a whole page row of every layer, when its last
  token is written, so every block that can leave the device is on host.
"""

from __future__ import annotations

import torch

MSA_PAGE = 128


def num_blocks(seq_lens: torch.Tensor, page_size: int = MSA_PAGE) -> torch.Tensor:
    """Blocks a request spans, counting its partial last block."""
    return torch.div(seq_lens + page_size - 1, page_size, rounding_mode="floor")


def token_slots_to_pages(
    slots: torch.Tensor, page_size: int = MSA_PAGE, *, capacity: int | None = None
) -> torch.Tensor:
    """The pages of a page-aligned token-slot list (a partial last page allowed).

    Slot ``i`` must be ``page(i // page_size) * page_size + i % page_size``: the
    paged allocators hand a request's slots out this way, so a whole page row is a
    copy of exactly those tokens and the rows past a partial page's end are unused.
    """
    slots = slots.reshape(-1).to(torch.int64)
    if slots.numel() == 0:
        return slots
    pages = torch.div(slots[::page_size], page_size, rounding_mode="floor")
    expected = (
        pages.repeat_interleave(page_size) * page_size
        + torch.arange(page_size, device=slots.device).repeat(pages.numel())
    )[: slots.numel()]
    valid = (slots == expected).all() & (slots >= 0).all()
    if capacity is not None:
        valid = valid & (slots < capacity).all()
    message = "HiSparse NVFP4 transfers need page-aligned, ordered token slots."
    if slots.is_cuda:
        torch._assert_async(valid, message)
    elif not bool(valid):
        raise ValueError(message)
    return pages


def decode_write_positions(
    seq_lens: torch.Tensor, device_buffer_size: int, page_size: int = MSA_PAGE
) -> torch.Tensor:
    """Hot-buffer column of each request's newest token (``seq_len - 1``)."""
    pos = seq_lens.to(torch.int64) - 1
    return torch.where(
        pos < device_buffer_size,
        pos,
        device_buffer_size + torch.remainder(pos, page_size),
    )


def completed_block(seq_len: int, page_size: int = MSA_PAGE) -> int | None:
    """The block the previous decode token completed, if it completed one."""
    pos = int(seq_len) - 1
    if pos > 0 and pos % page_size == 0:
        return pos // page_size - 1
    return None


def hot_slot_of_block(block: int, num_hot_pages: int) -> int:
    """Hot page holding a block while it is being written: its own page for the
    first ``num_hot_pages`` blocks, the reserved page for later ones."""
    return min(int(block), num_hot_pages)


def sanitize_topk_blocks(
    topk: torch.Tensor, seq_lens: torch.Tensor, page_size: int = MSA_PAGE
) -> tuple[torch.Tensor, torch.Tensor]:
    """Swap-in-safe block ids and their validity.

    The swap-in kernel looks up every lane in the request's host table, so a lane
    the selector left empty (``< 0``) or past the request becomes the newest block,
    which the kernel binds to the reserved page without reading host memory.
    """
    newest = (num_blocks(seq_lens.to(torch.int64), page_size) - 1).clamp_min(0)
    valid = (topk >= 0) & (topk <= newest[:, None])
    safe = torch.where(valid, topk.to(torch.int64), newest[:, None])
    return safe.to(torch.int32), valid


def scatter_selected_pages(
    page_table_flat: torch.Tensor,
    topk: torch.Tensor,
    device_pages: torch.Tensor,
    valid: torch.Tensor,
    max_pages: int,
) -> None:
    """Write each selected block's device page into its page-table column.

    ``page_table_flat`` holds ``batch * max_pages`` entries followed by one sink
    entry, which every invalid lane writes, so no lane can clobber a selected
    column. Columns that are not selected keep stale values; the sparse kernels
    read only selected columns.
    """
    batch = topk.shape[0]
    sink = page_table_flat.numel() - 1
    if sink != batch * max_pages:
        raise ValueError(
            f"page table holds {page_table_flat.numel()} entries, expected "
            f"{batch} x {max_pages} + 1."
        )
    rows = torch.arange(batch, device=topk.device, dtype=torch.int64)[:, None]
    index = torch.where(valid, rows * max_pages + topk.to(torch.int64), sink)
    page_table_flat.scatter_(
        0,
        index.reshape(-1),
        torch.where(valid, device_pages, 0).reshape(-1).to(page_table_flat.dtype),
    )


def device_page_table(
    mapping: torch.Tensor,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    max_pages: int,
    page_size: int = MSA_PAGE,
) -> torch.Tensor:
    """The device pages of each request's logical pages, read through the
    logical-to-device token map (prefill, before the request is staged)."""
    columns = torch.arange(
        max_pages, device=req_to_token.device, dtype=torch.long
    ).mul_(page_size)
    logical = req_to_token[req_pool_indices.long()][:, columns].to(torch.int64)
    device = mapping[logical]
    return torch.div(device, page_size, rounding_mode="floor").to(torch.int32)


def host_page_rows(
    req_to_host_pool_rows: torch.Tensor, page_size: int = MSA_PAGE
) -> torch.Tensor:
    """Host page of every block of the given ``req_to_host_pool`` rows (-1 where
    the block has no host page)."""
    return torch.div(
        req_to_host_pool_rows[:, ::page_size], page_size, rounding_mode="floor"
    )
