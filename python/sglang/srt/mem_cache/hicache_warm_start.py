# SPDX-License-Identifier: Apache-2.0
"""Create and restore static prefixes in the native HiCache L3 object layout."""

from __future__ import annotations

import hashlib
import logging
import time
from array import array
from dataclasses import dataclass
from pathlib import Path

import msgspec
import torch

from sglang.srt.mem_cache.utils import get_storage_hash_str

logger = logging.getLogger(__name__)

_MAX_CATALOG_BYTES = 32 << 20
_MAX_PREFIXES = 256
_MAX_INPUT_PAGES = 8192
_BATCH_BYTES = 64 << 20


class _CatalogInput(msgspec.Struct, forbid_unknown_fields=True):
    version: int
    model_id: str
    page_size: int
    prefixes: list[list[int]]


@dataclass
class WarmStartCatalog:
    page_size: int
    digest: str
    keys: list[str]
    # Each path contains its token IDs and the indices of its unique pages.
    paths: list[tuple[array, list[int]]]

    @classmethod
    def read(
        cls,
        path: str,
        *,
        model_id: str,
        page_size: int,
        vocab_size: int,
        context_len: int,
    ) -> WarmStartCatalog:
        with Path(path).open("rb") as stream:
            raw = stream.read(_MAX_CATALOG_BYTES + 1)
        if len(raw) > _MAX_CATALOG_BYTES:
            raise ValueError("HiCache warm-start catalog exceeds 32 MiB")
        spec = msgspec.json.decode(raw, type=_CatalogInput)
        if (spec.version, spec.model_id, spec.page_size) != (1, model_id, page_size):
            raise ValueError(
                "HiCache warm-start catalog version, model_id or page_size mismatch"
            )
        if (
            not 0 < len(spec.prefixes) <= _MAX_PREFIXES
            or sum(len(p) for p in spec.prefixes) > _MAX_INPUT_PAGES * page_size
        ):
            raise ValueError(
                "HiCache warm-start catalog exceeds its prefix or page limit"
            )

        pages = {}
        paths = []
        for ids in spec.prefixes:
            if not ids or len(ids) % page_size or len(ids) >= context_len:
                raise ValueError(
                    "A warm-start prefix must contain whole pages and leave room for a suffix"
                )
            if min(ids) < 0 or max(ids) >= vocab_size:
                raise ValueError("Warm-start token ID is outside the model vocabulary")
            tokens = array("q", ids)
            hashes = get_storage_hash_str(tokens, page_size=page_size)
            paths.append((tokens, [pages.setdefault(h, len(pages)) for h in hashes]))
        digest = hashlib.sha256(msgspec.json.encode(spec)).hexdigest()
        return cls(page_size, digest, list(pages), paths)

    @property
    def num_tokens(self) -> int:
        return len(self.keys) * self.page_size

    def ordinary_capacity(self, profiled: int, requested: int | None) -> int:
        available = profiled - self.num_tokens
        if available < self.page_size or (
            requested is not None and requested > available
        ):
            raise ValueError(
                f"HiCache warm start needs {self.num_tokens} reserved tokens in addition "
                f"to the ordinary KV quota (requested={requested}, profiled={profiled})"
            )
        return available


@dataclass
class ResidentPrefixes:
    catalog: WarmStartCatalog
    first_slot: int

    def publish(self, cache) -> None:
        from sglang.srt.mem_cache.base_prefix_cache import InsertParams
        from sglang.srt.mem_cache.radix_cache import RadixKey

        device = cache.token_to_kv_pool_allocator.device
        offsets = torch.arange(self.catalog.page_size, device=device)
        for tokens, pages in self.catalog.paths:
            starts = torch.tensor(pages, device=device) * self.catalog.page_size
            indices = (self.first_slot + starts[:, None] + offsets).flatten()
            # The path reuses identical physical slots for shared pages. Mark all
            # values as already owned to suppress duplicate frees and write-through.
            result = cache.insert(
                InsertParams(
                    key=RadixKey(tokens),
                    value=indices,
                    prev_prefix_len=len(tokens),
                    inserted_len=len(tokens),
                )
            )
            cache.tree_core.inc_full_pin(result.last_device_node)


def _transfer_catalog(cache, catalog, mode, first_slot):
    from sglang.srt.mem_cache.hicache_storage import PoolName

    controller = cache.cache_controller
    if controller is None or not cache.enable_storage:
        raise ValueError("HiCache warm start requires an attached L3 backend")
    backend = controller.storage_backend
    group = controller.mem_pool_host
    if (
        cache.disable
        or cache.supports_swa()
        or cache.supports_mamba()
        or set(group.entry_map) != {PoolName.KV}
        or cache.sidecar_pool_specs
    ):
        raise ValueError("HiCache warm start requires a single full-attention KV pool")
    page = catalog.page_size
    allocator = cache.token_to_kv_pool_allocator
    if page != allocator.page_size or (
        mode == "restore"
        and allocator.get_kvcache().size != allocator.size + catalog.num_tokens
    ):
        raise ValueError(
            "HiCache warm-start reservation does not match the physical KV pool"
        )
    page_bytes = group.anchor_entry.host_pool.get_size_per_token() * page
    batch_pages = min(
        256, max(1, _BATCH_BYTES // page_bytes), group.available_size() // page
    )
    if batch_pages < 1:
        raise RuntimeError("HiCache warm start needs one host staging page")

    # Replicated MLA shards share a key. Only the storage-designated writer
    # creates its snapshot; every reader still loads and checks its own shard.
    if mode == "snapshot" and not controller.storage_config.is_storage_writer:
        return page_bytes * len(catalog.keys)

    # Existing aliases may come from an interrupted publish. Check all stored
    # bytes after the writes, including when the backend skipped an existing key.
    digests = []
    phases = ("snapshot", "verify") if mode == "snapshot" else ("restore",)
    for phase in phases:
        for start in range(0, len(catalog.keys), batch_pages):
            keys = catalog.keys[start : start + batch_pages]
            # Ordinary page hashes are hexadecimal and cannot collide with these keys.
            aliases = [f"warm-start-v1-{key}" for key in keys]
            host = group.alloc(len(keys) * page)
            if host is None:
                raise RuntimeError("Cannot allocate HiCache warm-start staging pages")
            try:
                source = keys if phase == "snapshot" else aliases
                found = backend.read_warm_start_pages(source, host)
                if len(found) != len(keys) or not all(found):
                    raise RuntimeError(
                        f"Incomplete HiCache warm-start read at catalog page {start}"
                    )
                if phase == "restore":
                    begin = first_slot + start * page
                    device_ids = torch.arange(
                        begin, begin + len(host), device=allocator.device
                    )
                    controller.load_static_pages(host, device_ids)
                    continue

                digest = hashlib.sha256()
                for index in host[::page].tolist():
                    data = group.anchor_entry.host_pool.get_data_page(index, flat=True)
                    digest.update(data.contiguous().view(torch.uint8).numpy())
                if phase == "verify":
                    if digest.digest() != digests[start // batch_pages]:
                        raise RuntimeError(
                            f"HiCache snapshot data differs at catalog page {start}"
                        )
                    continue
                digests.append(digest.digest())
                saved = backend.write_warm_start_pages(aliases, host)
                if len(saved) != len(keys) or not all(saved):
                    raise RuntimeError(
                        f"Incomplete HiCache snapshot write at catalog page {start}"
                    )
            finally:
                group.free(host)
    return page_bytes * len(catalog.keys)


def initialize_warm_start(cache, catalog: WarmStartCatalog, mode: str) -> None:
    started = time.monotonic()
    allocator = cache.token_to_kv_pool_allocator
    # Each physical pool has a dummy first page; the allocator owns [page, first_slot).
    first_slot = allocator.size + catalog.page_size
    error = None
    resident_bytes = 0
    try:
        resident_bytes = _transfer_catalog(cache, catalog, mode, first_slot)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    # No prefix becomes visible until every shard can supply all its bytes and
    # agrees on the same ordered catalog. Transfer itself has no collectives.
    outcomes = [(catalog.digest, mode, error)]
    if cache.tp_world_size > 1:
        outcomes = [None] * cache.tp_world_size
        torch.distributed.all_gather_object(
            outcomes, (catalog.digest, mode, error), group=cache.tp_group
        )
    for digest, peer_mode, failure in outcomes:
        if failure:
            raise RuntimeError(f"HiCache warm start failed: {failure}")
        if (digest, peer_mode) != (catalog.digest, mode):
            raise RuntimeError("HiCache warm-start catalogs differ across ranks")

    if mode == "restore":
        resident = ResidentPrefixes(catalog, first_slot)
        resident.publish(cache)
        cache.resident_prefixes = resident
    cache.warm_start_info = {
        "state": "ready" if mode == "restore" else "snapshot_complete",
        "catalog_sha256": catalog.digest,
        "pages": len(catalog.keys),
        "reserved_tokens": catalog.num_tokens if mode == "restore" else 0,
        "payload_bytes": resident_bytes,
        "seconds": time.monotonic() - started,
    }
    logger.info("HiCache prefix warm start: %s", cache.warm_start_info)
