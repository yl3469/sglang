"""Slot tables for HiSparse requests whose KV stays in the device pool (resident requests)."""

import torch
import triton
import triton.language as tl


@triton.jit
def _mask_resident_seq_lens(
    seq_lens,
    req_pool_indices,
    resident,
    output,
    count,
    NUM_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    query = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = query < count
    rid = tl.load(req_pool_indices + query // NUM_STEPS, valid, other=0).to(tl.int64)
    is_resident = tl.load(resident + rid, valid, other=0) != 0
    length = tl.load(seq_lens + query, valid, other=0)
    tl.store(output + query, tl.where(is_resident, 0, length), valid)


def mask_resident_seq_lens(
    *,
    seq_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    resident: torch.Tensor,
) -> torch.Tensor:
    """Return `seq_lens` with the queries of resident requests set to length zero.

    The HiSparse swap-in kernels select nothing for a zero-length query and leave its
    request's hot-buffer state alone, which is what a request without a hot buffer needs.

    Tensor layout:
      seq_lens: int32/int64 [num_reqs * num_steps], contiguous. num_steps is 1 in plain
        decode and the number of verified tokens under speculative decoding.
      req_pool_indices: int64 [num_reqs], contiguous. Request slot of each batch row.
      resident: int8 [num_request_slots], contiguous. Nonzero marks a resident request.
    """
    num_reqs = req_pool_indices.shape[0]
    output = torch.empty_like(seq_lens)
    count = seq_lens.numel()
    if count == 0:
        return output
    assert seq_lens.ndim == 1 and seq_lens.is_contiguous()
    assert count % num_reqs == 0
    assert req_pool_indices.dtype == torch.int64 and req_pool_indices.is_contiguous()
    assert resident.dtype == torch.int8 and resident.is_contiguous()
    _mask_resident_seq_lens[(triton.cdiv(count, 128),)](
        seq_lens,
        req_pool_indices,
        resident,
        output,
        count,
        NUM_STEPS=count // num_reqs,
        BLOCK=128,
    )
    return output


@triton.jit
def _translate_resident_rows(
    top_k,
    top_k_stride,
    req_pool_indices,
    seq_lens,
    resident,
    req_to_token,
    req_to_token_stride,
    mapping,
    num_real_reqs,
    output,
    output_stride,
    num_top_k,
    NUM_STEPS: tl.constexpr,
    RATIO: tl.constexpr,
    BLOCK: tl.constexpr,
):
    query = tl.program_id(0)
    req = query // NUM_STEPS
    if req >= tl.load(num_real_reqs):
        return
    rid = tl.load(req_pool_indices + req).to(tl.int64)
    if tl.load(resident + rid) == 0:
        return
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_row = column < num_top_k
    position = tl.load(top_k + query * top_k_stride + column, in_row, other=-1).to(
        tl.int64
    )
    selected = in_row & (position >= 0) & (position < tl.load(seq_lens + query))
    # A position is a row of RATIO tokens: every token of it maps to the row's logical
    # slot (token loc // RATIO); the first token's is read.
    logical = tl.load(
        req_to_token + rid * req_to_token_stride + position * RATIO, selected, other=0
    ).to(tl.int64)
    if RATIO > 1:
        logical = logical // RATIO
    slot = tl.load(mapping + logical, selected, other=-1)
    tl.store(
        output + query * output_stride + column,
        tl.where(selected, slot, -1).to(tl.int32),
        in_row,
    )


def translate_resident_rows(
    *,
    top_k: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    resident: torch.Tensor,
    req_to_token: torch.Tensor,
    mapping: torch.Tensor,
    num_real_reqs: torch.Tensor,
    output: torch.Tensor,
    compress_ratio: int = 1,
) -> None:
    """Write the rows attention reads for resident requests' selected positions.

    Tensor layout:
      top_k: int32 [num_reqs, num_top_k] or [num_reqs, num_steps, num_top_k]; each query's
        positions are contiguous. Negative entries are padding.
      req_pool_indices: int64 [num_reqs], contiguous. Request slot of each batch row.
      seq_lens: int32/int64 [num_reqs * num_steps], contiguous. A position at or past its
        query's length is not selected.
      resident: int8 [num_request_slots], contiguous. Nonzero marks a resident request.
      req_to_token: int32 [num_request_slots, max_context_len], rows contiguous. Logical
        slot of each position.
      mapping: int64 [num_logical_slots], contiguous. mapping[logical_slot] = the row of
        the layer's KV buffer that holds the slot.
      num_real_reqs: int32 [1]. Batch rows at or past it are CUDA-graph padding.
      output: int32, the shape of top_k. Queries of resident requests get
        mapping[req_to_token[request, position]], and -1 where nothing is selected; every
        other query is left as it is.
      compress_ratio: tokens per row (DeepSeek-V4 ratio-4 layers: 4). Positions and
        seq_lens are then in rows, and position p reads
        mapping[req_to_token[request, p * compress_ratio] // compress_ratio].
    """
    num_reqs = req_pool_indices.shape[0]
    if num_reqs == 0:
        return
    num_steps = 1 if top_k.ndim == 2 else top_k.shape[1]
    num_top_k = top_k.shape[-1]
    assert top_k.dtype == torch.int32 and output.dtype == torch.int32
    assert top_k.shape == output.shape and top_k.shape[0] == num_reqs
    assert top_k.stride(-1) == 1 and output.stride(-1) == 1
    if top_k.ndim == 3:
        # Queries are addressed as one flat [num_reqs * num_steps] axis.
        assert top_k.stride(0) == num_steps * top_k.stride(1)
        assert output.stride(0) == num_steps * output.stride(1)
    assert req_pool_indices.dtype == torch.int64 and req_pool_indices.is_contiguous()
    assert seq_lens.numel() == num_reqs * num_steps and seq_lens.is_contiguous()
    assert resident.dtype == torch.int8 and resident.is_contiguous()
    assert req_to_token.dtype == torch.int32 and req_to_token.stride(1) == 1
    assert mapping.dtype == torch.int64 and mapping.is_contiguous()
    assert num_real_reqs.dtype == torch.int32
    block = 256
    _translate_resident_rows[(num_reqs * num_steps, triton.cdiv(num_top_k, block))](
        top_k,
        top_k.stride(-2),
        req_pool_indices,
        seq_lens,
        resident,
        req_to_token,
        req_to_token.stride(0),
        mapping,
        num_real_reqs,
        output,
        output.stride(-2),
        num_top_k,
        NUM_STEPS=num_steps,
        RATIO=compress_ratio,
        BLOCK=block,
    )


@triton.jit
def _resident_page_table(
    page_table,
    page_table_stride,
    mapping,
    seq_lens,
    output,
    output_stride,
    num_pages,
    PAGE_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    page = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    length = tl.load(seq_lens + row).to(tl.int64)
    used = (page < (length + PAGE_SIZE - 1) // PAGE_SIZE) & (page < num_pages)
    logical_page = tl.load(page_table + row * page_table_stride + page, used, other=0)
    logical_page = tl.maximum(logical_page.to(tl.int64), 0)
    slot = tl.load(mapping + logical_page * PAGE_SIZE, used, other=0)
    tl.store(
        output + row * output_stride + page, (slot // PAGE_SIZE).to(tl.int32), used
    )


def resident_page_table(
    *,
    page_table: torch.Tensor,
    mapping: torch.Tensor,
    seq_lens: torch.Tensor,
    page_size: int,
) -> torch.Tensor:
    """Map a batch's logical page table to the pages attention reads.

    A resident request's logical pages are mirrored page for page, so the row of position
    p is output[row, p // page_size] * page_size + p % page_size.

    Tensor layout:
      page_table: int32 [>= num_rows, num_pages], rows contiguous. Logical page of each
        page of each batch row; negative entries are padding.
      mapping: int64 [num_logical_slots], contiguous. mapping[logical_slot] = the row of
        the layer's KV buffer that holds the slot.
      seq_lens: int32/int64 [num_rows].
      output: int32 [num_rows, num_pages]. Entries past a row's last page are left
        uninitialized: the top-k kernel reads output[row, p // page_size] for p < length.
    """
    num_rows = seq_lens.shape[0]
    num_pages = page_table.shape[1]
    output = torch.empty(
        (num_rows, num_pages), dtype=torch.int32, device=page_table.device
    )
    if num_rows == 0 or num_pages == 0:
        return output
    assert page_table.dtype == torch.int32 and page_table.stride(1) == 1
    assert page_table.shape[0] >= num_rows
    assert mapping.dtype == torch.int64 and mapping.is_contiguous()
    block = 1024
    _resident_page_table[(num_rows, triton.cdiv(num_pages, block))](
        page_table,
        page_table.stride(0),
        mapping,
        seq_lens,
        output,
        output.stride(0),
        num_pages,
        PAGE_SIZE=page_size,
        BLOCK=block,
    )
    return output


@triton.jit
def _translate_resident_blocks(
    top_k_blocks,
    top_k_stride,
    req_pool_indices,
    seq_lens,
    resident,
    req_to_token,
    req_to_token_stride,
    mapping,
    num_real_reqs,
    output,
    output_stride,
    SPARSE_BLOCK: tl.constexpr,
    BLOCK: tl.constexpr,
    FILL_PADDING: tl.constexpr,
):
    req = tl.program_id(0)
    entry = tl.program_id(1)
    offset = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    in_block = offset < SPARSE_BLOCK
    if req >= tl.load(num_real_reqs):
        if FILL_PADDING:
            tl.store(
                output + req * output_stride + entry * SPARSE_BLOCK + offset,
                tl.full([BLOCK], -1, tl.int32),
                in_block,
            )
        return
    rid = tl.load(req_pool_indices + req).to(tl.int64)
    if tl.load(resident + rid) == 0:
        return
    block = tl.load(top_k_blocks + req * top_k_stride + entry).to(tl.int64)
    length = tl.load(seq_lens + req).to(tl.int64)
    position = block * SPARSE_BLOCK + offset
    selected = in_block & (block >= 0) & (position < length)
    logical = tl.load(
        req_to_token + rid * req_to_token_stride + position, selected, other=0
    ).to(tl.int64)
    slot = tl.load(mapping + logical, selected, other=-1)
    tl.store(
        output + req * output_stride + entry * SPARSE_BLOCK + offset,
        tl.where(selected, slot, -1).to(tl.int32),
        in_block,
    )


def translate_resident_blocks(
    *,
    top_k_blocks: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    resident: torch.Tensor,
    req_to_token: torch.Tensor,
    mapping: torch.Tensor,
    num_real_reqs: torch.Tensor,
    output: torch.Tensor,
    sparse_block_size: int,
    fill_padding: bool = False,
) -> None:
    """Write the rows attention reads for resident requests' selected blocks (MiniMax-M3).

    A block-selecting sparse attention picks blocks of `sparse_block_size` positions;
    entry j of a request's selection covers columns [j * sparse_block_size,
    (j + 1) * sparse_block_size) of its output row, position by position, as the
    HiSparse block swap-in kernel lays out its slot table.

    Tensor layout:
      top_k_blocks: int32/int64 [num_reqs, num_top_k], rows contiguous. Selected block
        ids; negative entries are padding.
      req_pool_indices: int64 [num_reqs], contiguous. Request slot of each batch row.
      seq_lens: int32/int64 [num_reqs], contiguous. A position at or past its request's
        length is not selected.
      resident: int8 [num_request_slots], contiguous. Nonzero marks a resident request.
      req_to_token: int32 [num_request_slots, max_context_len], rows contiguous. Logical
        slot of each position.
      mapping: int64 [num_logical_slots], contiguous. mapping[logical_slot] = the row of
        the layer's K and V buffers that holds the slot (device or host row).
      num_real_reqs: int32 [1]. Batch rows at or past it are CUDA-graph padding.
      output: int32 [num_reqs, >= num_top_k * sparse_block_size], rows contiguous. Rows
        of resident requests get mapping[req_to_token[request, position]] for their
        selected positions and -1 elsewhere in the first num_top_k * sparse_block_size
        columns; every other row is left as it is.
      fill_padding: also write -1 to those columns of the CUDA-graph padding rows (the
        all-resident decode graph, where no swap-in kernel writes them).
    """
    num_reqs = req_pool_indices.shape[0]
    if num_reqs == 0:
        return
    num_top_k = top_k_blocks.shape[1]
    assert top_k_blocks.ndim == 2 and top_k_blocks.shape[0] == num_reqs
    assert top_k_blocks.dtype in (torch.int32, torch.int64)
    assert top_k_blocks.stride(1) == 1
    assert output.dtype == torch.int32 and output.ndim == 2 and output.stride(1) == 1
    assert output.shape[0] == num_reqs
    assert output.shape[1] >= num_top_k * sparse_block_size
    assert req_pool_indices.dtype == torch.int64 and req_pool_indices.is_contiguous()
    assert seq_lens.numel() == num_reqs and seq_lens.is_contiguous()
    assert resident.dtype == torch.int8 and resident.is_contiguous()
    assert req_to_token.dtype == torch.int32 and req_to_token.stride(1) == 1
    assert mapping.dtype == torch.int64 and mapping.is_contiguous()
    assert num_real_reqs.dtype == torch.int32
    assert sparse_block_size > 0
    if num_top_k == 0:
        return
    block = min(triton.next_power_of_2(sparse_block_size), 1024)
    _translate_resident_blocks[
        (num_reqs, num_top_k, triton.cdiv(sparse_block_size, block))
    ](
        top_k_blocks,
        top_k_blocks.stride(0),
        req_pool_indices,
        seq_lens,
        resident,
        req_to_token,
        req_to_token.stride(0),
        mapping,
        num_real_reqs,
        output,
        output.stride(0),
        SPARSE_BLOCK=sparse_block_size,
        BLOCK=block,
        FILL_PADDING=fill_padding,
    )


@triton.jit
def _translate_resident_block_rows(
    top_k_blocks,
    top_k_stride,
    req_pool_indices,
    seq_lens,
    resident,
    req_to_token,
    req_to_token_stride,
    mapping,
    num_real_reqs,
    output,
    output_stride,
    num_top_k,
    PAGE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    in_row = lane < num_top_k
    rid = tl.load(req_pool_indices + req).to(tl.int64)
    is_resident = (req < tl.load(num_real_reqs)) & (tl.load(resident + rid) != 0)
    block = tl.load(top_k_blocks + req * top_k_stride + lane, in_row, other=-1).to(
        tl.int64
    )
    length = tl.load(seq_lens + req).to(tl.int64)
    selected = is_resident & in_row & (block >= 0) & (block * PAGE < length)
    logical = tl.load(
        req_to_token + rid * req_to_token_stride + block * PAGE, selected, other=0
    ).to(tl.int64)
    slot = tl.load(mapping + logical, selected, other=-1)
    row = tl.where(selected, slot, tl.where(is_resident, -1, -2))
    tl.store(output + req * output_stride + lane, row.to(tl.int32), in_row)


def translate_resident_block_rows(
    *,
    top_k_blocks: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    resident: torch.Tensor,
    req_to_token: torch.Tensor,
    mapping: torch.Tensor,
    num_real_reqs: torch.Tensor,
    page_size: int,
) -> torch.Tensor:
    """The first row of every block resident requests select, for a pool whose
    attention reads selected blocks as whole pages (MiniMax-M3.1's packed NVFP4
    pages): a block is one page, so its first row names the page (row // page_size,
    a device page or a host page read in place).

    Tensor layout:
      top_k_blocks: int32/int64 [num_reqs, num_top_k], rows contiguous. Selected block
        ids; negative entries are padding.
      req_pool_indices: int64 [num_reqs], contiguous.
      seq_lens: int32/int64 [num_reqs], contiguous. A block starting at or past its
        request's length is not selected.
      resident: int8 [num_request_slots], contiguous. Nonzero marks a resident request.
      req_to_token: int32 [num_request_slots, max_context_len], rows contiguous.
      mapping: int64 [num_logical_slots], contiguous. mapping[logical_slot] = the row
        that holds the slot (device or host row).
      num_real_reqs: int32 [1]. Batch rows at or past it are CUDA-graph padding.

    Returns int32 [num_reqs, num_top_k]: mapping[req_to_token[request, block * page_size]]
    for the selected blocks of resident requests, -1 for their other entries, and -2 in
    every row that is not a resident request's (buffered or padding), so a caller can
    tell the rows apart after redirecting the table (negative entries pass unchanged).
    """
    num_reqs = req_pool_indices.shape[0]
    num_top_k = top_k_blocks.shape[1] if top_k_blocks.ndim == 2 else 0
    output = torch.empty(
        (num_reqs, num_top_k), dtype=torch.int32, device=top_k_blocks.device
    )
    if num_reqs == 0 or num_top_k == 0:
        return output
    assert top_k_blocks.ndim == 2 and top_k_blocks.shape[0] == num_reqs
    assert top_k_blocks.dtype in (torch.int32, torch.int64)
    assert top_k_blocks.stride(1) == 1
    assert req_pool_indices.dtype == torch.int64 and req_pool_indices.is_contiguous()
    assert seq_lens.numel() == num_reqs and seq_lens.is_contiguous()
    assert resident.dtype == torch.int8 and resident.is_contiguous()
    assert req_to_token.dtype == torch.int32 and req_to_token.stride(1) == 1
    assert mapping.dtype == torch.int64 and mapping.is_contiguous()
    assert num_real_reqs.dtype == torch.int32
    _translate_resident_block_rows[(num_reqs,)](
        top_k_blocks,
        top_k_blocks.stride(0),
        req_pool_indices,
        seq_lens,
        resident,
        req_to_token,
        req_to_token.stride(0),
        mapping,
        num_real_reqs,
        output,
        output.stride(0),
        num_top_k,
        PAGE=page_size,
        BLOCK=triton.next_power_of_2(num_top_k),
    )
    return output
