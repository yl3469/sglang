# SPDX-License-Identifier: Apache-2.0
"""Stock HiSparse state for MiniMax-M3.1's packed NVFP4 main K/V.

The coordinator keeps its token-granular tables (request hot-buffer slots, host
slots, the logical-to-device map); this class adds the page view the MSA-v1
kernels need (layout and invariants in ``hisparse_nvfp4_pages``):

- ``hot_pages[layer, req, j]``: device page of hot slot ``j``; slot ``P`` is the
  reserved page that holds the newest block of a long request;
- ``hot_blocks[layer, req, j]``: the block a hot slot holds (-1: none);
- ``lru[layer, req, :P]``: the swap-in kernel's replacement order;
- ``host_pages[req, b]``: host page of block ``b`` (-1: none), refreshed for the
  batch's requests before each decode forward.

Swap-in reuses the generic MLA swap-in kernel with blocks as its tokens and one
page row as its item: a selected block resolves to a device page, a miss copies
one ``row_bytes`` row from the host pool.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import torch

from sglang.srt.mem_cache.hisparse_nvfp4_pages import (
    MSA_PAGE,
    completed_block,
    decode_write_positions,
    host_page_rows,
    hot_slot_of_block,
    num_blocks,
    sanitize_topk_blocks,
)

logger = logging.getLogger(__name__)

# MSA-v1 selects this many blocks per request, layer and KV head.
MSA_TOPK_BLOCKS = 16


def check_nvfp4_hisparse_geometry(
    *, device_buffer_size: int, page_size: int, head_num: int, num_draft_tokens: int
) -> int:
    """Validate the hot-buffer geometry; return its page count ``P``."""
    if page_size != MSA_PAGE:
        raise ValueError(
            f"MiniMax M3.1 HiSparse needs --page-size {MSA_PAGE}, got {page_size}."
        )
    if head_num != 1:
        raise ValueError(
            "MiniMax M3.1 HiSparse needs one KV head per attention TP rank (a page "
            "row then holds one head and each block has one selection), got "
            f"{head_num}. Use an attention TP size of 4."
        )
    if num_draft_tokens:
        raise ValueError(
            "MiniMax M3.1 HiSparse does not support speculative decoding yet: its "
            "hot buffer is page granular and holds only one newest page."
        )
    if device_buffer_size % page_size:
        raise ValueError(
            "MiniMax M3.1 HiSparse needs device_buffer_size to be a multiple of "
            f"{page_size}, got {device_buffer_size}."
        )
    hot_pages = device_buffer_size // page_size
    if hot_pages < MSA_TOPK_BLOCKS:
        raise ValueError(
            "MiniMax M3.1 HiSparse needs device_buffer_size >= "
            f"{MSA_TOPK_BLOCKS * page_size} ({MSA_TOPK_BLOCKS} selected blocks), "
            f"got {device_buffer_size}."
        )
    if hot_pages > 32767:
        raise ValueError("MiniMax M3.1 HiSparse hot pages must fit int16 LRU slots")
    return hot_pages


class HiSparseNvfp4HotPages:
    """Page-granular hot buffers of MiniMax-M3.1 HiSparse (one per request)."""

    def __init__(
        self,
        *,
        layer_num: int,
        max_num_reqs: int,
        host_table_width: int,
        device_buffer_size: int,
        device,
        page_size: int = MSA_PAGE,
    ):
        self.page_size = page_size
        self.device_buffer_size = device_buffer_size
        self.num_hot = device_buffer_size // page_size
        self.layer_num = layer_num
        self.device = device
        width = self.num_hot + 1
        self.hot_pages = torch.zeros(
            (layer_num, max_num_reqs, width), dtype=torch.int32, device=device
        )
        self.hot_blocks = torch.full(
            (layer_num, max_num_reqs, width), -1, dtype=torch.int32, device=device
        )
        self._lru_init = torch.arange(self.num_hot, dtype=torch.int16, device=device)
        self.lru = (
            self._lru_init.view(1, 1, -1)
            .repeat(layer_num, max_num_reqs, 1)
            .contiguous()
        )
        self._block_arange = torch.arange(
            self.num_hot, dtype=torch.int32, device=device
        )
        self.host_pages = torch.full(
            (max_num_reqs, -(-host_table_width // page_size)),
            -1,
            dtype=torch.int64,
            device=device,
        )
        self.selected_pages = torch.full(
            (max_num_reqs, MSA_TOPK_BLOCKS), -1, dtype=torch.int32, device=device
        )

    # ---- per-request state ------------------------------------------------------

    def bind(self, req_idx: int, buffer_row: torch.Tensor, capacity: int) -> None:
        """Hot slots ``[0, capacity / page)`` are the buffer row's pages in order."""
        if capacity % self.page_size:
            raise ValueError("HiSparse NVFP4 hot buffers grow by whole pages")
        pages = torch.div(
            buffer_row[: capacity : self.page_size].to(torch.int64),
            self.page_size,
            rounding_mode="floor",
        ).to(torch.int32)
        self.hot_pages[:, req_idx, : pages.numel()] = pages

    def reset(self, req_idx: int, *, resident_blocks: bool) -> None:
        """Hot slot ``j`` holds block ``j`` (prefill-filled buffer) or nothing."""
        if resident_blocks:
            self.hot_blocks[:, req_idx, : self.num_hot] = self._block_arange
        else:
            self.hot_blocks[:, req_idx, : self.num_hot] = -1
        self.hot_blocks[:, req_idx, self.num_hot] = -1
        self.lru[:, req_idx].copy_(self._lru_init)

    def release(self, req_idx: int) -> None:
        self.hot_pages[:, req_idx] = 0
        self.hot_blocks[:, req_idx] = -1
        self.lru[:, req_idx].copy_(self._lru_init)
        self.host_pages[req_idx] = -1

    def refresh_host_pages(
        self, req_to_host_pool: torch.Tensor, req_pool_indices: torch.Tensor
    ) -> None:
        """Copy the batch's host pages out of the token-granular host table."""
        rows = req_pool_indices.long()
        self.host_pages[rows] = host_page_rows(req_to_host_pool[rows], self.page_size)

    # ---- decode bookkeeping -----------------------------------------------------

    def write_positions(self, seq_lens: torch.Tensor) -> torch.Tensor:
        return decode_write_positions(seq_lens, self.device_buffer_size, self.page_size)

    def is_long(self, token_len: int) -> bool:
        return token_len > self.device_buffer_size

    def partial_block(self, prefill_len: int) -> Optional[int]:
        """The prompt's last block if partial and outside the first ``P`` blocks:
        the reserved page must hold it before decode writes into it."""
        if not self.is_long(prefill_len) or prefill_len % self.page_size == 0:
            return None
        return prefill_len // self.page_size

    def plan_page_backups(
        self, seq_lens_cpu, req_pool_indices_cpu, skip
    ) -> List[Tuple[int, int, int]]:
        """``(batch row, block, hot slot)`` of each page the previous token completed."""
        out = []
        for i in range(len(seq_lens_cpu)):
            if skip[i]:
                continue
            block = completed_block(int(seq_lens_cpu[i]), self.page_size)
            if block is not None:
                out.append((i, block, hot_slot_of_block(block, self.num_hot)))
        return out

    # ---- swap-in ----------------------------------------------------------------

    def swap_in(
        self,
        *,
        swap_in_fn,
        top_k_blocks: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        host_layer: int,
        host_rows: torch.Tensor,
        device_rows: torch.Tensor,
        num_real_reqs: torch.Tensor,
        block_size: int,
        skip_io: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Make one layer's selected blocks resident; return ``(blocks, device
        pages, valid)``, each ``[batch, 16]``."""
        if top_k_blocks.ndim != 2 or top_k_blocks.shape[1] != MSA_TOPK_BLOCKS:
            raise ValueError(
                f"MSA-v1 selects [batch, {MSA_TOPK_BLOCKS}] blocks, got "
                f"{tuple(top_k_blocks.shape)}."
            )
        if host_rows.stride(0) != device_rows.stride(0):
            raise ValueError("host and device page rows must have the same width")
        batch = top_k_blocks.shape[0]
        safe, valid = sanitize_topk_blocks(top_k_blocks, seq_lens, self.page_size)
        out = self.selected_pages[:batch]
        swap_in_fn(
            top_k_tokens=safe,
            device_buffer_tokens=self.hot_blocks[host_layer],
            host_cache_locs=self.host_pages,
            device_buffer_locs=self.hot_pages[host_layer],
            host_cache=host_rows,
            device_buffer=device_rows,
            top_k_device_locs=out,
            req_pool_indices=req_pool_indices,
            seq_lens=num_blocks(seq_lens, self.page_size),
            lru_slots=self.lru[host_layer],
            item_size_bytes=device_rows.stride(0) * device_rows.element_size(),
            num_top_k=MSA_TOPK_BLOCKS,
            hot_buffer_size=self.num_hot,
            page_size=1,
            block_size=block_size,
            num_real_reqs=num_real_reqs,
            skip_io=skip_io,
        )
        # The kernel's short-request path answers only the first min(blocks, 16)
        # lanes (a token top-k lists a short request's positions in order); the
        # selector may put a valid block in any lane, and a short request keeps
        # block b in hot slot b, so read those lanes' pages from the hot slots.
        rows = req_pool_indices.long()[:, None]
        in_order = self.hot_pages[host_layer][rows, safe.long().clamp(max=self.num_hot)]
        out = torch.where(valid & (out < 0), in_order, out)
        return top_k_blocks, out, valid
