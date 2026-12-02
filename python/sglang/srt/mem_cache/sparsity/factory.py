import json
import logging
from typing import Optional

import torch

from sglang.srt.mem_cache.sparsity.algorithms.base_algorithm import BaseSparseAlgorithm
from sglang.srt.mem_cache.sparsity.algorithms.deepseek_dsa import DeepSeekDSAAlgorithm
from sglang.srt.mem_cache.sparsity.algorithms.quest_algorithm import QuestAlgorithm
from sglang.srt.mem_cache.sparsity.backend.backend_adaptor import (
    DSABackendAdaptor,
    FlashAttentionAdaptor,
)
from sglang.srt.mem_cache.sparsity.core.sparse_coordinator import (
    SparseConfig,
    SparseCoordinator,
)
from sglang.srt.runtime_context import get_memory

logger = logging.getLogger(__name__)

_global_sparse_coordinator: Optional[SparseCoordinator] = None

_ALGORITHM_REGISTRY = {
    "quest": lambda config, device, **kw: QuestAlgorithm(config, device, **kw),
    "deepseek_dsa": lambda config, device, **kw: DeepSeekDSAAlgorithm(
        config, device, **kw
    ),
}


def _create_sparse_algorithm(
    config: SparseConfig,
    device: torch.device,
    **kwargs,
) -> BaseSparseAlgorithm:
    algorithm_name = config.algorithm.lower()
    factory = _ALGORITHM_REGISTRY.get(algorithm_name)

    if factory is None:
        raise ValueError(f"Unknown sparse algorithm: {algorithm_name}")

    return factory(config, device, **kwargs)


def _create_backend_adaptor(
    backend: str,
    device: torch.device,
    sparse_algorithm: BaseSparseAlgorithm,
    req_to_token_pool,
):
    """Create backend adaptor."""
    if isinstance(sparse_algorithm, DeepSeekDSAAlgorithm):
        return DSABackendAdaptor(device, req_to_token_pool)

    if backend in ["fa3", "flashattention"]:
        return FlashAttentionAdaptor(device)

    raise ValueError(f"Unknown attention backend: {backend}")


def _parse_sparse_config() -> SparseConfig:
    """Parse hierarchical sparse config from JSON string.

    Required fields with defaults: top_k (2048), device_buffer_size (2*top_k),
    host_to_device_ratio (2), swap_in_block_size (960).
    Optional fields (default None): algorithm, backend, min_sparse_prompt_len,
    page_size. All remaining fields go to sparse_extra_config.
    """
    extra_config_str = get_memory().hisparse_config
    if extra_config_str is not None:
        try:
            extra_config = json.loads(extra_config_str)
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse hisparse_config: {e}") from e
    else:
        extra_config = {}

    top_k = extra_config.pop("top_k", 2048)
    device_buffer_size = extra_config.pop("device_buffer_size", 2 * top_k)
    host_to_device_ratio = extra_config.pop("host_to_device_ratio", 2)
    swap_in_block_size = extra_config.pop("swap_in_block_size", 960)

    if device_buffer_size < top_k:
        raise ValueError(
            f"device_buffer_size ({device_buffer_size}) must be no smaller than top_k ({top_k})"
        )
    if not isinstance(swap_in_block_size, int) or isinstance(swap_in_block_size, bool):
        raise ValueError(
            f"swap_in_block_size must be an integer, got {swap_in_block_size!r}"
        )
    if swap_in_block_size <= 0 or swap_in_block_size > 1024:
        raise ValueError(
            f"swap_in_block_size ({swap_in_block_size}) must be in the range [1, 1024]"
        )

    algorithm = extra_config.pop("algorithm", None)
    backend = extra_config.pop("backend", None)
    min_sparse_prompt_len = extra_config.pop("min_sparse_prompt_len", None)
    page_size = extra_config.pop("page_size", None)

    return SparseConfig(
        top_k=top_k,
        device_buffer_size=device_buffer_size,
        host_to_device_ratio=host_to_device_ratio,
        swap_in_block_size=swap_in_block_size,
        algorithm=algorithm,
        backend=backend,
        page_size=page_size,
        min_sparse_prompt_len=min_sparse_prompt_len,
        sparse_extra_config=extra_config,
    )


def parse_hisparse_config() -> SparseConfig:
    """The hisparse config as resolved, with defaults where none was given."""
    return _parse_sparse_config()


def create_sparse_coordinator(
    device: torch.device,
    req_to_token_pool,
    token_to_kv_pool,
    start_layer: int,
    end_layer: int,
    **kwargs,
) -> SparseCoordinator:
    config = _parse_sparse_config()
    algorithm = _create_sparse_algorithm(config, device, **kwargs)
    backend_adaptor = _create_backend_adaptor(
        config.backend, device, algorithm, req_to_token_pool
    )

    coordinator = SparseCoordinator(
        config=config,
        algorithm=algorithm,
        backend_adaptor=backend_adaptor,
        req_to_token_pool=req_to_token_pool,
        token_to_kv_pool=token_to_kv_pool,
        start_layer=start_layer,
        end_layer=end_layer,
        device=device,
    )
    register_sparse_coordinator(coordinator)
    return coordinator


def register_sparse_coordinator(coordinator: SparseCoordinator) -> None:
    global _global_sparse_coordinator
    _global_sparse_coordinator = coordinator


def get_sparse_coordinator() -> Optional[SparseCoordinator]:
    return _global_sparse_coordinator


def hisparse_resident_layers(candidate_layer_ids, what: str = "ratio-4") -> frozenset:
    """Layers kept resident in device memory under HiSparse.

    ``SGLANG_HISPARSE_RESIDENT_LAYERS`` is a count k, spread evenly over
    ``candidate_layer_ids``, or a comma-separated list of layer ids. A resident
    layer holds its whole history in a device pool of its own and skips the host
    pool and the swap-in; the other candidates stay under HiSparse, so the device
    and host budgets add up. At least one candidate must stay offloaded.

    The candidates are DeepSeek-V4's ratio-4 layers, or every attention layer of a
    DSA model (GLM-5.x, DeepSeek-V3.2); ``what`` names them in errors.
    """
    from sglang.srt.environ import envs

    spec = (envs.SGLANG_HISPARSE_RESIDENT_LAYERS.get() or "").strip()
    candidate_layer_ids = list(candidate_layer_ids)
    if not spec or not candidate_layer_ids:
        return frozenset()
    if "," in spec:
        chosen = {int(tok) for tok in spec.split(",") if tok.strip()}
        unknown = chosen - set(candidate_layer_ids)
        if unknown:
            raise ValueError(
                f"SGLANG_HISPARSE_RESIDENT_LAYERS: {sorted(unknown)} are not {what} layers"
            )
    else:
        count = int(spec)
        if count < 0:
            raise ValueError("SGLANG_HISPARSE_RESIDENT_LAYERS must not be negative")
        count = min(count, len(candidate_layer_ids))
        chosen = {
            candidate_layer_ids[int((j + 0.5) * len(candidate_layer_ids) / count)]
            for j in range(count)
        }
    if len(chosen) >= len(candidate_layer_ids):
        raise ValueError(
            "SGLANG_HISPARSE_RESIDENT_LAYERS must leave at least one "
            f"{what} layer offloaded"
        )
    return frozenset(chosen)


def check_hisparse_resident_layers_supported() -> None:
    """Reject the paths that still assume every HiSparse layer is in the HiSparse pools.

    A prefill on the same server writes resident layers straight into their pool. The
    PD receive path and the hierarchical cache do not know about resident layers. A
    decode server with the fake transfer backend receives no KV, so it only exercises
    the decode path and is allowed.
    """
    from sglang.srt.runtime_context import get_disagg, get_memory

    disagg = get_disagg()
    if disagg.disaggregation_mode not in (None, "null") and not (
        disagg.disaggregation_mode == "decode"
        and getattr(disagg, "disaggregation_transfer_backend", None) == "fake"
    ):
        raise ValueError(
            "SGLANG_HISPARSE_RESIDENT_LAYERS is not supported with PD "
            "disaggregation yet."
        )
    if get_memory().enable_hierarchical_cache:
        raise ValueError(
            "SGLANG_HISPARSE_RESIDENT_LAYERS is not supported with "
            "--enable-hierarchical-cache yet."
        )


def dsa_hisparse_resident_layers(start_layer: int, end_layer: int) -> frozenset:
    """DSA attention layers of this pipeline stage kept resident under HiSparse."""
    return hisparse_resident_layers(range(start_layer, end_layer), what="attention")
