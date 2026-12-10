from __future__ import annotations

import logging
import math
from typing import List, Optional, Tuple, Union

import torch

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.srt.environ import envs
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
    HiSparseC4DevicePool,
    _num_dsv4_physical_kv_pages,
)
from sglang.srt.mem_cache.hipage_layout import (
    DSV4_SCALE_BYTES,
    DSV4_VALUE_BYTES,
    HiPageRowGeometry,
)
from sglang.srt.mem_cache.hisparse_memory_pool import (
    HiSparseDSATokenToKVPool,
    HiSparseMHAMainPool,
    HiSparseMiniMaxM3Nvfp4MainKVPool,
)
from sglang.srt.mem_cache.index_key_cache import IndexKeyCache
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    unwrap_write_loc,
)
from sglang.srt.utils import ceil_div, is_hip, is_npu, is_xpu

# mapping on device memory, host memory and memory allocator


logger = logging.getLogger(__name__)


class _MappedIndexKeyCache(IndexKeyCache):
    """Index keys in a mapped address range, one region per indexer layer; pages
    are backed as logical pages come into use."""

    def __init__(self, pool: DSATokenToKVPool, index_buf_size: int, key_range):
        self._key_range = key_range
        self._num_regions_used = 0
        super().__init__(pool, index_buf_size)

    def _allocate_buffer(self, shape: tuple[int, int]) -> torch.Tensor:
        num_pages, page_bytes = shape
        if num_pages == 0:
            return super()._allocate_buffer(shape)
        key_range = self._key_range
        # The ranges were sized from these two numbers before the pool was built.
        el = self.pool._hs_el
        assert shape == (el["ik_pages"], el["ik_page_bytes"]), (shape, el)
        view = key_range.view(self._num_regions_used, num_pages * page_bytes)
        self._num_regions_used += 1
        view = view.view(num_pages, page_bytes)
        view[: key_range.mapped // page_bytes].zero_()
        return view


class HiPageDSATokenToKVPool(HiSparseDSATokenToKVPool):
    """The HiSparse device pool on mapped address ranges."""

    # (class defaults for pools built without __init__: no mapped ranges)
    _hs_el = None
    _hs_va = None

    def __init__(
        self,
        size: int,
        page_size: int,
        kv_lora_rank: int,
        dtype: torch.dtype,
        qk_rope_head_dim: int,
        layer_num: int,
        device: str,
        index_head_dim: int,
        enable_memory_saver: bool,
        kv_cache_dim: int,
        start_layer: Optional[int] = None,
        end_layer: Optional[int] = None,
        index_kpool: int = 1,
        index_kpool_compress: bool = False,
        tail_extra_slots: int = 0,
        max_running_requests: Optional[int] = None,
        skip_topk_layers: Optional[list[bool]] = None,
        host_to_device_ratio: int = 2,
        kv_scale_ue8m0: bool = False,
        fp8_cast_on_write: bool = False,
        use_fp4_indexer: bool = False,
    ):
        # The parent constructors create the buffers: paged residency maps them
        # into address ranges whose sizes follow from the index-key reservation.
        self._hs_el = None
        self._hs_ratio = host_to_device_ratio
        self._hs_va = None
        # Whether a PD prefill can write the pool's device rows and index keys.
        self.hs_peer_writable = False
        # The host pool's tokens over the device pool's: the logical ratio unless
        # exclusive placement names a smaller host pool.
        self._hs_host_ratio = host_to_device_ratio
        # SGLANG_HISPARSE_PAGED_WLOC_ONCE: [the forward's loc tensor, its version, the map, its
        # version, capture state, last layer id, the translated slots]; [translations, reuses].
        self._hs_wloc_once = bool(envs.SGLANG_HISPARSE_PAGED_WLOC_ONCE.get())
        self._hs_wloc_memo = None
        self._hs_wloc_stats = [0, 0]
        if envs.SGLANG_HISPARSE_PAGED.get():
            index_buf_size = int(size * host_to_device_ratio) // page_size * page_size
            host_tokens = (
                envs.SGLANG_HISPARSE_PAGED_HOST_TOKENS.get()
                if envs.SGLANG_HISPARSE_PAGED_EXCLUSIVE.get()
                else 0
            )
            if host_tokens:
                if (
                    host_tokens < 0
                    or host_tokens % page_size
                    or host_tokens > index_buf_size
                ):
                    raise ValueError(
                        "SGLANG_HISPARSE_PAGED_HOST_TOKENS must be a multiple of the "
                        f"page size ({page_size}) and at most the logical pool "
                        f"({index_buf_size} tokens), got {host_tokens}."
                    )
                # + 0.5: int(size * ratio) gives host_tokens exactly.
                self._hs_host_ratio = (host_tokens + 0.5) / size
            skips = skip_topk_layers if skip_topk_layers is not None else []
            self._hs_el = dict(
                size=size,
                # IndexKeyCache's page count for index_buf_size.
                ik_pages=(index_buf_size + page_size + 1) // page_size,
                n_ik=layer_num - sum(skips),
                ik_page_bytes=page_size
                // index_kpool
                * self.index_bytes_per_token_for(index_head_dim, use_fp4_indexer),
                headroom=envs.SGLANG_HISPARSE_PAGED_INDEX_K_HEADROOM_PAGES.get(),
            )
        super().__init__(
            size=size,
            page_size=page_size,
            kv_lora_rank=kv_lora_rank,
            dtype=dtype,
            qk_rope_head_dim=qk_rope_head_dim,
            layer_num=layer_num,
            device=device,
            index_head_dim=index_head_dim,
            enable_memory_saver=enable_memory_saver,
            kv_cache_dim=kv_cache_dim,
            start_layer=start_layer,
            end_layer=end_layer,
            index_kpool=index_kpool,
            index_kpool_compress=index_kpool_compress,
            tail_extra_slots=tail_extra_slots,
            max_running_requests=max_running_requests,
            skip_topk_layers=skip_topk_layers,
            host_to_device_ratio=host_to_device_ratio,
            kv_scale_ue8m0=kv_scale_ue8m0,
            fp8_cast_on_write=fp8_cast_on_write,
            use_fp4_indexer=use_fp4_indexer,
        )

    @staticmethod
    def _index_buf_size(size: int, page_size: int, host_to_device_ratio) -> int:
        # page-aligned integer for a fractional ratio (= the allocator's logical size)
        return int(size * host_to_device_ratio) // page_size * page_size

    # ---- elastic range ------------------------------------------------------------------------------------------------
    def _create_buffers(self):
        el = self._hs_el
        if el is None:
            return super()._create_buffers()
        from sglang.srt.mem_cache.hipage_elastic import ElasticFamily

        row = self.kv_cache_dim * torch._utils._element_size(self.store_dtype)
        E = el["n_ik"] * el["ik_pages"] * el["ik_page_bytes"]
        band_max = E // (self.layer_num * row) // self.page_size * self.page_size
        self.hs_peer_writable = self._nvlink_transfer_pool()
        if self.hs_peer_writable:
            # The transport imports one allocation per registered range, once:
            # no rows that are mapped and unmapped at run time.
            band_max = 0
        rows_max = self.size + band_max + self.page_size
        # The host pool's rows follow in the same range: MLATokenToKVPoolHost.size
        # for device_capacity_tokens=self.size (pool_host/base.py).
        host_rows = (
            int(self.size * self._hs_host_ratio) // self.page_size + 1
        ) * self.page_size
        fam = ElasticFamily(
            self.device,
            self.layer_num,
            rows_max * row,
            (self.size + self.page_size) * row,
            "kv",
            host_rows=host_rows,
            item=row,
            page=self.page_size,
            peer_writable=self.hs_peer_writable,
        )
        self._hs_va = fam
        el.update(
            row=row,
            E=E,
            band_max=band_max,
            k_min=self.size,
            k_max=self.size + band_max,
            kv=fam,
            # Ranges mapped once at start: no band, every index key backed.
            pinned=self.hs_peer_writable,
        )
        self.kv_buffer = [
            fam.view(l, rows_max * row)
            .view(self.store_dtype)
            .view(rows_max, 1, self.kv_cache_dim)
            for l in range(self.layer_num)
        ]
        for b in self.kv_buffer:  # the static pool's torch.zeros
            b[: self.size + self.page_size].zero_()
        logger.info(
            "HiSparse elastic: device pool %d slots static + band up to %d slots (%.1f GiB of index-K reservation "
            "to lend), %d layers x %d B rows",
            self.size,
            band_max,
            E / 2**30,
            self.layer_num,
            row,
        )

    def _create_index_key_cache(self):
        el = self._hs_el
        if el is None:
            return super()._create_index_key_cache()
        from sglang.srt.mem_cache.hipage_elastic import ElasticFamily

        pages, page_bytes = el["ik_pages"], el["ik_page_bytes"]
        ik_layers = [i for i in range(self.layer_num) if not self.skip_topk_layers[i]]
        fam = ElasticFamily(
            self.device,
            len(ik_layers),
            pages * page_bytes,
            pages * page_bytes if el["pinned"] else 0,
            "ik",
            peer_writable=el["pinned"],
        )
        # Graph capture writes dummy keys into the first pages.
        fam.grow_to((el["headroom"] + 2) * page_bytes)
        el.update(ik=fam, ik_layers=ik_layers)
        return _MappedIndexKeyCache(self, self.index_buf_size, fam)

    def _nvlink_transfer_pool(self) -> bool:
        """Whether this worker's pools are NVLink transfer targets (a PD worker
        started with SGLANG_MOONCAKE_CUSTOM_MEM_POOL=NVLINK)."""
        if not self.enable_custom_mem_pool:
            return False
        from sglang.srt.disaggregation.mooncake.utils import (
            check_mooncake_custom_mem_pool_enabled,
        )

        _, pool_type = check_mooncake_custom_mem_pool_enabled()
        return pool_type == "NVLINK"

    # ---- paged residency: the host pool and attention's index space in the KV family's range ---------------------------
    def hs_host_region(
        self, host_rows: int, dtype: torch.dtype, dim: int
    ) -> torch.Tensor:
        """The host pool's buffer (layer_first [layers, host_rows, 1, dim]); one slab per layer, so not contiguous."""
        assert self._hs_va is not None and host_rows == self._hs_va.host_rows, (
            host_rows,
            self._hs_va.host_rows,
        )
        return (
            self._hs_va.host_region()
            .view(dtype)
            .view(self.layer_num, host_rows, 1, dim)
        )

    def hs_paged_geometry(self) -> HiPageRowGeometry:
        """Paging's view of the rows: one token per row of bytes_per_token bytes."""
        return HiPageRowGeometry(
            page_rows=self.page_size,
            row_stride=int(self.bytes_per_token),
            compress_ratio=1,
            row_copy="linear",
        )

    def hs_layer_ptrs(self) -> list:
        """Per pool layer, the base address of its rows."""
        return [[int(p)] for p in self.data_ptrs.cpu().numpy()]

    def hs_paged_warmup(self) -> None:
        """Load every variant of the device-to-device copy kernel while device memory
        has room (num_locs_upper is a constexpr: one variant per power of two up to
        256); a variant first needed with the pool full fails to load. Identity
        copies of the padding slot 0, which no request owns."""
        for n in (1, 2, 3, 5, 9, 16, 17, 32, 33, 48, 65, 80, 129, 144):
            z = torch.zeros(n, dtype=torch.int64, device=self.device)
            self.transfer_values_on_device(z, z)

    def get_key_buffer(self, layer_id: int):
        if self._hs_va is None:
            return super().get_key_buffer(layer_id)
        view = self._hs_va.unified_view(layer_id - self.start_layer).view(
            self.store_dtype
        )
        view = view.view(-1, 1, self.kv_cache_dim)
        return view.view(self.dtype) if self.store_dtype != self.dtype else view

    def hs_write_slots(self, loc: torch.Tensor, layer_id: int) -> torch.Tensor:
        """The device slots a layer writes a forward's new rows to.

        Off (default): translated at every layer. SGLANG_HISPARSE_PAGED_WLOC_ONCE: translated by the
        first layer that writes in a forward and reused by the layers after it. A forward is the same
        `loc` tensor object (a forward's `out_cache_loc`), unchanged in place, with the map unchanged in
        place, the same capture state, and layer ids that only grow; anything else translates again.
        The map's entries for a forward's write locations are set before its launch and do not change
        while it runs, so the reused table is the one every layer would compute."""
        if not (
            getattr(self, "_hs_wloc_once", False) and loc.is_cuda and loc.ndim == 1
        ):
            return self.translate_loc_to_hisparse_device(loc)
        mapping = self.full_to_hisparse_device_index_mapping
        capturing = torch.cuda.is_current_stream_capturing()
        memo = self._hs_wloc_memo
        if (
            memo is not None
            and memo[0] is loc
            and memo[1] == loc._version
            and memo[2] is mapping
            and memo[3] == mapping._version
            and memo[4] == capturing
            and layer_id > memo[5]
        ):
            memo[5] = layer_id
            self._hs_wloc_stats[1] += 1
            return memo[6]
        out = self.translate_loc_to_hisparse_device(loc)
        self._hs_wloc_memo = [
            loc,
            loc._version,
            mapping,
            mapping._version,
            capturing,
            layer_id,
            out,
        ]
        self._hs_wloc_stats[0] += 1
        return out

    def set_mla_kv_buffer(
        self,
        layer: RadixAttention,
        loc_info,
        cache_k_nope: torch.Tensor,
        cache_k_rope: torch.Tensor,
        layer_id_override: Optional[int] = None,
    ):
        loc, _, _ = unwrap_write_loc(loc_info)
        loc = self.hs_write_slots(
            loc, layer_id_override if layer_id_override is not None else layer.layer_id
        )
        # Past the parent's own write, which would translate the slots again.
        super(HiSparseDSATokenToKVPool, self).set_mla_kv_buffer(
            layer,
            loc,
            cache_k_nope,
            cache_k_rope,
            layer_id_override=layer_id_override,
        )


class HiPageC4DevicePool(HiSparseC4DevicePool):
    """The DeepSeek-V4 ratio-4 HiSparse pool with every layer's device pages and
    `hs_host_rows` host rows in one mapped address range, so a map entry at or
    above host_row0 names a host row that attention reads in place.

    A V4 page is 64 slots padded to 37440 B = 64 x 585 B, so with rows of 585 B
    the host rows start on a page boundary and the attention view [pages, 37440]
    (get_key_buffer) reaches host page (h0 + s) / 64 at host slot s. No band: the
    index keys live in DeepSeekV4IndexerPool, so there is nothing to lend, and the
    device pages are mapped once."""

    # (class defaults for pools built without __init__: no mapped range)
    _hs_el = None
    _hs_va = None

    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        layer_num: int,
        device: str,
        enable_memory_saver: bool,
        start_layer: int | None = None,
        end_layer: int | None = None,
        kv_layout: Union[str, KVLayout] = KVLayout.V4,
        global_page_size: int | None = None,
        *,
        hs_host_rows: int,
    ):
        # The parent constructors create the buffers, so these come first.
        self._hs_va = None
        self._hs_el = None
        self._hs_host_rows = int(hs_host_rows)
        super().__init__(
            size,
            page_size,
            dtype,
            qk_nope_head_dim,
            qk_rope_head_dim,
            layer_num,
            device,
            enable_memory_saver,
            start_layer,
            end_layer,
            kv_layout=kv_layout,
            global_page_size=global_page_size,
        )

    def _create_buffers(self):
        # Before any mapping: what the range cannot hold or serve.
        if self.kv_layout is not KVLayout.V4:
            raise ValueError(
                "SGLANG_HISPARSE_PAGED on DeepSeek-V4 needs the V4 KV layout of the "
                f"ratio-4 cache, got {self.kv_layout}."
            )
        if self.memory_saver_adapter.enabled:
            raise ValueError(
                "SGLANG_HISPARSE_PAGED on DeepSeek-V4 is not supported with the "
                "memory saver."
            )
        if self.custom_mem_pool is not None:
            raise ValueError(
                "SGLANG_HISPARSE_PAGED on DeepSeek-V4 is not supported with a custom "
                "memory pool (PD NVLink transfers)."
            )
        if is_hip() or is_npu() or is_xpu():
            raise ValueError(
                "SGLANG_HISPARSE_PAGED on DeepSeek-V4 needs CUDA virtual memory "
                "management and host memory the GPU reads in place (GB200 / GB300)."
            )
        from sglang.srt.mem_cache.hipage_elastic import ElasticFamily
        from sglang.srt.mem_cache.pool_host.base import host_memory_preflight

        # What the parent's create_buffer sets besides allocating.
        self.kv_cache_total_dim = self.get_bytes_per_token()
        self.bytes_per_page_padded = self.kv_layout.page_bytes(self.page_size)
        assert self.store_dtype == torch.uint8
        page_bytes = self.bytes_per_page_padded
        P = self.page_size
        # A row's stride in address arithmetic: a padded page is P rows of it.
        item = page_bytes // P
        assert item * P == page_bytes, (page_bytes, P)
        num_pages = _num_dsv4_physical_kv_pages(
            self.size, self.page_size, self.global_page_size
        )
        host_rows = ceil_div(self._hs_host_rows, P) * P
        allocation_bytes, available_bytes = host_memory_preflight(
            [host_rows * item] * self.layer_num, device=self.device
        )
        if allocation_bytes > available_bytes:
            raise ValueError(
                "Not enough host memory for the HiSparse ratio-4 host rows: "
                f"{allocation_bytes / 1e9:.2f} GB requested, "
                f"{available_bytes / 1e9:.2f} GB free."
            )
        fam = ElasticFamily(
            self.device,
            self.layer_num,
            num_pages * page_bytes,
            num_pages * page_bytes,  # mapped once: no band
            "c4",
            host_rows=host_rows,
            item=item,
            page=P,
        )
        self._hs_va = fam
        self.kv_buffer = [
            fam.view(layer, num_pages * page_bytes)
            .view(torch.uint8)
            .view(num_pages, page_bytes)
            for layer in range(self.layer_num)
        ]
        for buf in self.kv_buffer:  # the static pool's torch.zeros
            buf.zero_()
        # The range's limits, as the paging allocator reads them: no band lent from
        # index keys, rows mapped once.
        self._hs_el = dict(
            size=self.size,
            row=item,
            E=0,
            band_max=0,
            k_min=self.size,
            k_max=self.size,
            kv=fam,
            ik=None,
            pinned=True,
            dev_max_page=self.size // P,
        )
        logger.info(
            "HiPage DeepSeek-V4: %d ratio-4 layers x (%d device pages + %d host "
            "pages of %d B); host row 0 at index %d",
            self.layer_num,
            num_pages,
            host_rows // P,
            page_bytes,
            fam.host_row0(0),
        )

    def get_key_buffer(self, layer_id: int):
        """The layer's pages as attention reads them: the device pages, then the
        range's gap, then its host pages (page h0 / P on), so a slot at or above
        host_row0 is a host row read in place. Writers and prefill gathers get it
        too; they only touch device slots."""
        view = (
            self._hs_va.unified_view(layer_id - self.start_layer)
            .view(torch.uint8)
            .view(-1, self.bytes_per_page_padded)
        )
        # as the parent's: the store dtype viewed as the KV dtype
        return view.view(self.dtype) if self.store_dtype != self.dtype else view

    def hs_paged_geometry(self) -> HiPageRowGeometry:
        """Paging's view: a row is one compressed entry (4 tokens) in a page of 64
        padded to bytes_per_page_padded, i.e. row_stride = page bytes / 64."""
        # The row cache's split copy: a slot's value run, then all slots' scales.
        assert self.kv_layout.row_addressing(self.page_size) == (
            DSV4_VALUE_BYTES,
            self.page_size * DSV4_VALUE_BYTES,
            DSV4_SCALE_BYTES,
        ), self.kv_layout
        return HiPageRowGeometry(
            page_rows=self.page_size,
            row_stride=self.bytes_per_page_padded // self.page_size,
            compress_ratio=self.compress_ratio,
            row_copy="dsv4_split",
            rowcache_needs_prefetch=False,
        )

    def hs_layer_ptrs(self) -> list:
        """Per pool layer, the base address of its pages."""
        return [[int(buf.data_ptr())] for buf in self.kv_buffer]

    def hs_host_region(self) -> List[torch.Tensor]:
        """The host pages of the range, per layer [host pages, page bytes] (not
        contiguous across layers)."""
        fam = self._hs_va
        region = fam.host_region()
        return [
            region[layer].view(
                fam.host_rows // self.page_size, self.bytes_per_page_padded
            )
            for layer in range(self.layer_num)
        ]

    def hs_paged_warmup(self) -> None:
        """Load the resident-row kernels paging launches on this pool while device
        memory has room (a Triton kernel first loaded with the pool full fails to
        load): compressed row translation, the length mask, the resident page table."""
        from sglang.kernels.ops.kvcache.hipage_resident import (
            mask_resident_seq_lens,
            resident_page_table,
            translate_resident_rows,
        )

        dev = self.device
        mapping = torch.zeros(self.page_size, dtype=torch.int64, device=dev)
        one = torch.zeros(1, dtype=torch.int64, device=dev)
        resident = torch.zeros(1, dtype=torch.int8, device=dev)
        top_k = torch.full((1, 1), -1, dtype=torch.int32, device=dev)
        req_to_token = torch.zeros((1, 4), dtype=torch.int32, device=dev)
        lens = mask_resident_seq_lens(
            seq_lens=one, req_pool_indices=one, resident=resident
        )
        translate_resident_rows(
            top_k=top_k,
            req_pool_indices=one,
            seq_lens=lens,
            resident=resident,
            req_to_token=req_to_token,
            mapping=mapping,
            num_real_reqs=torch.zeros(1, dtype=torch.int32, device=dev),
            output=torch.empty_like(top_k),
            compress_ratio=self.compress_ratio,
        )
        resident_page_table(
            page_table=torch.zeros((1, 1), dtype=torch.int32, device=dev),
            mapping=mapping,
            seq_lens=one,
            page_size=self.page_size,
        )


class HiPageMHAMainPool(HiSparseMHAMainPool):
    """MiniMax-M3's HiSparse main pool with its K and V device rows and the host
    pool's rows in one mapped address range: every layer's K device rows, then
    every layer's V device rows, each region followed by its host rows (2 x
    layer_num regions with one host row index). A map entry at or above
    host_row0 then names a host row that attention reads in place, in K and in
    V; get_key_buffer / get_value_buffer return the whole region (device rows, a
    gap, host rows) for that.

    No band: the index pools (index_kv_pool, index_k_pool) stay allocated whole,
    so there is nothing to lend, and the device rows are mapped once."""

    # (class defaults for pools built without __init__: no mapped range)
    _hs_el = None
    _hs_va = None

    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        head_num: int,
        head_dim: int,
        layer_num: int,
        device: str,
        enable_memory_saver: bool,
        start_layer: Optional[int] = None,
        end_layer: Optional[int] = None,
        *,
        host_to_device_ratio: float,
    ):
        # The parent constructor creates the buffers: they are views of the
        # range, which these describe.
        self._hs_va = None
        self._hs_el = None
        self._hs_ratio = host_to_device_ratio
        super().__init__(
            size=size,
            page_size=page_size,
            dtype=dtype,
            head_num=head_num,
            head_dim=head_dim,
            layer_num=layer_num,
            device=device,
            enable_memory_saver=enable_memory_saver,
            start_layer=start_layer,
            end_layer=end_layer,
        )

    def _check_paged_supported(self) -> None:
        """Refuse, before any mapping, what the range cannot hold or serve."""
        what = None
        if self.dtype not in (
            torch.bfloat16,
            torch.float16,
            torch.float8_e4m3fn,
            torch.float8_e5m2,
        ):
            what = f"a {self.dtype} KV cache"
        elif self.is_quantized_kv_cache:
            what = f"the {self.quant_method.name} KV cache method"
        elif self.head_dim != self.v_head_dim:
            what = "K and V of different head dims"
        elif self.kv_cache_layout != "nhd":
            what = f"the {self.kv_cache_layout} KV layout"
        elif self.post_capture_active:
            what = "post-capture KV backing"
        elif self.memory_saver_adapter.enabled:
            what = "the memory saver"
        elif self.enable_custom_mem_pool:
            what = "a custom memory pool (PD NVLink transfers)"
        elif is_hip() or is_npu() or is_xpu():
            what = (
                "a platform other than CUDA (it needs CUDA virtual memory management "
                "and host memory the GPU reads in place)"
            )
        if what is not None:
            raise ValueError(
                f"SGLANG_HISPARSE_PAGED on MiniMax-M3 is not supported with {what}."
            )

    def _hs_row_bytes(self) -> int:
        """Bytes of one token of one layer's K (and V: the same head dims)."""
        return self.head_num * self.head_dim * self.store_dtype.itemsize

    def _hs_host_rows(self) -> int:
        """The host pool's tokens: HiSparseMHATokenToKVPoolHost.size for
        device_capacity_tokens=self.size (pool_host/base.py), its padding page
        included. It covers the allocator's logical pool and its padding page."""
        P = self.page_size
        return (int(self.size * self._hs_ratio) // P + 1) * P

    def _create_buffers(self):
        self._check_paged_supported()
        from sglang.srt.mem_cache.hipage_elastic import ElasticFamily
        from sglang.srt.mem_cache.pool_host.base import host_memory_preflight

        L, P = self.layer_num, self.page_size
        row = self._hs_row_bytes()
        rows = self.size + P  # the padded page (slot 0's) included, as unpaged
        host_rows = self._hs_host_rows()
        allocation_bytes, available_bytes = host_memory_preflight(
            [host_rows * row] * (2 * L), device=self.device
        )
        if allocation_bytes > available_bytes:
            raise ValueError(
                "Not enough host memory for the HiPage MiniMax-M3 host rows: "
                f"{allocation_bytes / 1e9:.2f} GB requested, "
                f"{available_bytes / 1e9:.2f} GB free."
            )
        # Regions K_0 .. K_{L-1}, V_0 .. V_{L-1}: rows of one size, so one host row
        # index (h0) for all of them, which paging requires.
        fam = ElasticFamily(
            self.device,
            2 * L,
            rows * row,
            rows * row,  # mapped once: no band
            "kv",
            host_rows=host_rows,
            item=row,
            page=P,
        )
        self._hs_va = fam

        def device_rows(region: int, dim: int) -> torch.Tensor:
            return (
                fam.view(region, rows * row)
                .view(self.store_dtype)
                .view(rows, self.head_num, dim)
            )

        self.k_buffer = [device_rows(l, self.head_dim) for l in range(L)]
        self.v_buffer = [device_rows(L + l, self.v_head_dim) for l in range(L)]
        for buf in (*self.k_buffer, *self.v_buffer):  # the static pool's torch.zeros
            buf.zero_()
        self.k_scale_buffer = None
        self.v_scale_buffer = None
        self.native_k_scale_buffer = None
        self.native_v_scale_buffer = None
        self.dq_k_buffer = None
        self.dq_v_buffer = None
        self._kv_buffer_descs = self._build_kv_buffer_descs()
        self._init_data_ptrs_and_strides()
        # The range's limits, as the paging allocator reads them: no band lent from
        # index keys (the index pools are allocated whole), rows mapped once.
        self._hs_el = dict(
            size=self.size,
            row=row,
            E=0,
            band_max=0,
            k_min=self.size,
            k_max=self.size,
            kv=fam,
            ik=None,
            pinned=True,
            dev_max_page=self.size // P,
        )
        logger.info(
            "HiPage MiniMax-M3: %d layers x K and V (%d device rows + %d host rows of "
            "%d B); host row 0 at index %d",
            L,
            rows,
            host_rows,
            row,
            fam.host_row0(0),
        )

    def _hs_unified_view(self, region: int, dim: int) -> torch.Tensor:
        view = (
            self._hs_va.unified_view(region)
            .view(self.store_dtype)
            .view(-1, self.head_num, dim)
        )
        return view.view(self.dtype) if self.store_dtype != self.dtype else view

    def _get_key_buffer(self, layer_id: int):
        """The layer's whole K region: device rows, the range's gap, then its host
        rows from host_row0 on. Required: the sparse decode kernel reads a slot
        modulo the buffer's rows, so a view of the device rows alone would read a
        host slot as some device row. Writers, the swap-in kernel and prefill
        gathers get it too; they only touch device rows."""
        return self._hs_unified_view(layer_id - self.start_layer, self.head_dim)

    def _get_value_buffer(self, layer_id: int):
        """_get_key_buffer for the layer's V region."""
        return self._hs_unified_view(
            self.layer_num + layer_id - self.start_layer, self.v_head_dim
        )

    def hs_host_region(
        self, host_rows: int
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """The host pool's K and V buffers (layer_first): per layer [host_rows,
        head_num, head_dim] over the host rows of its K and of its V region."""
        fam = self._hs_va
        assert fam is not None and host_rows == fam.host_rows, (
            host_rows,
            fam.host_rows if fam is not None else None,
        )
        region = fam.host_region()
        L = self.layer_num

        def host_rows_of(r: int, dim: int) -> torch.Tensor:
            return region[r].view(self.store_dtype).view(host_rows, self.head_num, dim)

        return (
            [host_rows_of(l, self.head_dim) for l in range(L)],
            [host_rows_of(L + l, self.v_head_dim) for l in range(L)],
        )

    def hs_paged_geometry(self) -> HiPageRowGeometry:
        """Paging's view: one token per row of row bytes in K and in V (two
        tensors per layer that move together); pages of page_size rows."""
        return HiPageRowGeometry(
            page_rows=self.page_size,
            row_stride=self._hs_row_bytes(),
            compress_ratio=1,
            row_copy="linear",
            tensors_per_layer=2,
            rowcache_needs_prefetch=False,
        )

    def hs_layer_ptrs(self) -> list:
        """Per pool layer, the base addresses of its K and its V rows."""
        return [
            [int(k.data_ptr()), int(v.data_ptr())]
            for k, v in zip(self.k_buffer, self.v_buffer)
        ]

    def hs_paged_warmup(self) -> None:
        """Load the resident-row kernels paging launches on this pool while device
        memory has room (a Triton kernel first loaded with the pool full fails to
        load): the length mask and the block translation."""
        from sglang.kernels.ops.kvcache.hipage_resident import (
            mask_resident_seq_lens,
            translate_resident_blocks,
        )

        dev = self.device
        one = torch.zeros(1, dtype=torch.int64, device=dev)
        resident = torch.zeros(1, dtype=torch.int8, device=dev)
        lens = mask_resident_seq_lens(
            seq_lens=one, req_pool_indices=one, resident=resident
        )
        translate_resident_blocks(
            top_k_blocks=torch.full((1, 1), -1, dtype=torch.int32, device=dev),
            req_pool_indices=one,
            seq_lens=lens,
            resident=resident,
            req_to_token=torch.zeros(
                (1, self.page_size), dtype=torch.int32, device=dev
            ),
            mapping=torch.zeros(self.page_size, dtype=torch.int64, device=dev),
            num_real_reqs=torch.zeros(1, dtype=torch.int32, device=dev),
            output=torch.empty((1, self.page_size), dtype=torch.int32, device=dev),
            sparse_block_size=self.page_size,
        )


class HiPageNvfp4MainKVPool(HiSparseMiniMaxM3Nvfp4MainKVPool):
    """MiniMax-M3.1's packed NVFP4 main pool with every layer's device page rows
    and the host pool's page rows in one mapped address range, so a map entry at
    or above host_row0 names a host row whose page attention reads in place.

    A page row holds a 128-token page's K, K scale, V and V scale; with one KV
    head per rank it is 128 x 144 B, so with rows of 144 B the host rows start on
    a page boundary and the attention views [pages, ...] (k_buffer, v_buffer and
    their scales) reach host page (h0 + s) / 128 at host slot s. A token's bytes
    are four runs scattered over its page row: pages move whole, and there is no
    row copy (the row cache is refused). No band: the index K pool stays
    allocated whole, and the device page rows are mapped once."""

    # (class defaults for pools built without __init__: no mapped range)
    _hs_el = None
    _hs_va = None

    def __init__(self, *args, host_to_device_ratio: float, **kwargs):
        # The parent constructor creates the page rows: they are views of the
        # range, which these describe.
        self._hs_va = None
        self._hs_el = None
        self._hs_ratio = host_to_device_ratio
        super().__init__(*args, **kwargs)

    def _check_paged_supported(self, row_bytes: int) -> None:
        """Refuse, before any mapping, what the range cannot hold or serve."""
        what = None
        if self.head_num != 1:
            what = (
                f"{self.head_num} KV heads per rank (a page row must be one head's "
                "128 rows; use an attention TP size of 4)"
            )
        elif row_bytes % self.page_size:
            what = f"a page row of {row_bytes} B (not a whole number of rows)"
        elif self.memory_saver_adapter.enabled:
            what = "the memory saver"
        elif self.enable_custom_mem_pool:
            what = "a custom memory pool (PD NVLink transfers)"
        elif is_hip() or is_npu() or is_xpu():
            what = (
                "a platform other than CUDA (it needs CUDA virtual memory management "
                "and host memory the GPU reads in place)"
            )
        if what is not None:
            raise ValueError(
                f"SGLANG_HISPARSE_PAGED on MiniMax-M3.1 is not supported with {what}."
            )

    def _hs_host_rows(self) -> int:
        """The host pool's tokens: HostKVCache.size for device_capacity_tokens =
        self.size (pool_host/base.py), its padding page included."""
        P = self.page_size
        return (int(self.size * self._hs_ratio) // P + 1) * P

    def _allocate_page_rows(self, components, device: str):
        from sglang.srt.mem_cache.hipage_elastic import ElasticFamily
        from sglang.srt.mem_cache.minimax_m3_nvfp4_pool import page_row_layout
        from sglang.srt.mem_cache.pool_host.base import host_memory_preflight

        offsets, row_bytes = page_row_layout(components)
        self._check_paged_supported(row_bytes)
        L, P, num_pages = self.layer_num, self.page_size, self.num_pages
        item = row_bytes // P  # a row's stride in address arithmetic
        host_rows = self._hs_host_rows()
        allocation_bytes, available_bytes = host_memory_preflight(
            [host_rows * item] * L, device=device
        )
        if allocation_bytes > available_bytes:
            raise ValueError(
                "Not enough host memory for the HiPage MiniMax-M3.1 host pages: "
                f"{allocation_bytes / 1e9:.2f} GB requested, "
                f"{available_bytes / 1e9:.2f} GB free."
            )
        fam = ElasticFamily(
            device,
            L,
            num_pages * row_bytes,
            num_pages * row_bytes,  # mapped once: no band
            "kv",
            host_rows=host_rows,
            item=item,
            page=P,
        )
        self._hs_va = fam
        # The device page rows: [layers, pages, row bytes], one region per layer.
        slab = fam.layers_view(num_pages * row_bytes).view(L, num_pages, row_bytes)
        slab.zero_()  # the static pool's torch.zeros
        rows = list(slab.unbind(0))
        # What attention reads: every layer's device pages, the gap, its host pages.
        unified_pages = (fam.host_row0(0) + host_rows) // P
        unified = [
            fam.unified_view(layer).view(unified_pages, row_bytes) for layer in range(L)
        ]
        views = {
            name: [
                u[:, offset : offset + math.prod(shape)].view(unified_pages, *shape)
                for u in unified
            ]
            for (name, shape), offset in zip(components, offsets)
        }
        # The range's limits, as the paging allocator reads them: no band lent from
        # index keys, rows mapped once.
        self._hs_el = dict(
            size=self.size,
            row=item,
            E=0,
            band_max=0,
            k_min=self.size,
            k_max=self.size,
            kv=fam,
            ik=None,
            pinned=True,
            dev_max_page=self.size // P,
        )
        logger.info(
            "HiPage MiniMax-M3.1: %d layers x (%d device pages + %d host pages of %d B); "
            "host row 0 at index %d",
            L,
            num_pages,
            host_rows // P,
            row_bytes,
            fam.host_row0(0),
        )
        return slab, rows, row_bytes, views

    def hs_host_region(self) -> torch.Tensor:
        """The host pool's page rows (layer_first [layers, host pages, row bytes];
        not contiguous across layers)."""
        fam = self._hs_va
        return fam.host_region().view(
            self.layer_num, fam.host_rows // self.page_size, self.row_bytes
        )

    def hs_paged_geometry(self) -> HiPageRowGeometry:
        """Paging's view: one token per row, a page of 128 rows is one page row
        (row_stride = row bytes / 128); no row copy."""
        return HiPageRowGeometry(
            page_rows=self.page_size,
            row_stride=self.row_bytes // self.page_size,
            compress_ratio=1,
            row_copy="none",
            rowcache_needs_prefetch=False,
        )

    def hs_layer_ptrs(self) -> list:
        """Per pool layer, the base address of its page rows."""
        return [[int(row.data_ptr())] for row in self.rows]

    def hs_paged_warmup(self) -> None:
        """Load the resident-row kernels paging launches on this pool while device
        memory has room (a Triton kernel first loaded with the pool full fails to
        load): the length mask and the block translation."""
        from sglang.kernels.ops.kvcache.hipage_resident import (
            mask_resident_seq_lens,
            translate_resident_block_rows,
        )

        dev = self.device
        one = torch.zeros(1, dtype=torch.int64, device=dev)
        resident = torch.zeros(1, dtype=torch.int8, device=dev)
        for lens_dtype in (torch.int32, torch.int64):  # either may reach decode
            lens = mask_resident_seq_lens(
                seq_lens=torch.zeros(1, dtype=lens_dtype, device=dev),
                req_pool_indices=one,
                resident=resident,
            )
            translate_resident_block_rows(
                top_k_blocks=torch.full((1, 16), -1, dtype=torch.int32, device=dev),
                req_pool_indices=one,
                seq_lens=lens,
                resident=resident,
                req_to_token=torch.zeros(
                    (1, self.page_size), dtype=torch.int32, device=dev
                ),
                mapping=torch.zeros(self.page_size, dtype=torch.int64, device=dev),
                num_real_reqs=torch.zeros(1, dtype=torch.int32, device=dev),
                page_size=self.page_size,
            )
