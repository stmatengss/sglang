"""Warm-start storage and radix publication with CPU tensors."""

import json
import tempfile
import unittest
from array import array
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheFile,
    HiCacheStorageConfig,
    PoolName,
)
from sglang.srt.mem_cache.hicache_warm_start import (
    ResidentPrefixes,
    WarmStartCatalog,
    initialize_warm_start,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class _StagingPage:
    page_size = 2
    logical_page_size = 2

    def __init__(self):
        self.data = torch.zeros(2, dtype=torch.int64)
        self.in_use = False
        self.entry_map = {PoolName.KV: None}
        self.anchor_entry = SimpleNamespace(host_pool=self)

    def get_size_per_token(self):
        return self.data.element_size()

    def available_size(self):
        return 0 if self.in_use else len(self.data)

    def alloc(self, size):
        assert size == self.available_size()
        self.in_use = True
        return torch.arange(size)

    def free(self, indices):
        assert self.in_use
        self.in_use = False

    def get_data_page(self, offset, flat=False):
        return self.data

    def get_dummy_flat_data_page(self):
        return torch.empty_like(self.data)

    def set_from_flat_data_page(self, offset, page):
        self.data.copy_(page)


class TestHiCacheWarmStart(CustomTestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.spec = dict(
            version=1,
            model_id="test-v1",
            page_size=2,
            prefixes=[[1, 2, 3, 4], [1, 2, 5, 6], [1, 2]],
        )

    def catalog(self, **overrides):
        path = self.root / "catalog.json"
        path.write_text(json.dumps({**self.spec, **overrides}))
        return WarmStartCatalog.read(
            str(path), model_id="test-v1", page_size=2, vocab_size=100, context_len=32
        )

    def test_capacity_and_catalog_validation(self):
        catalog = self.catalog()
        self.assertEqual(catalog.num_tokens, 6)
        self.assertEqual(catalog.ordinary_capacity(22, 16), 16)
        self.assertEqual(catalog.ordinary_capacity(32, None), 26)
        with self.assertRaises(ValueError):
            catalog.ordinary_capacity(20, 16)
        for bad in (
            {"model_id": "other"},
            {"page_size": 4},
            {"version": 2},
            {"prefixes": []},
            {"prefixes": [[1]]},
            {"prefixes": [[True, 1]]},
            {"prefixes": [[0, 100]]},
            {"prefixes": [[1, 2] * 16]},
        ):
            with (
                self.subTest(bad=bad),
                self.assertRaises((ValueError, msgspec.ValidationError)),
            ):
                self.catalog(**bad)

    def _file_cache(self, staging, device):
        config = HiCacheStorageConfig(
            tp_rank=0,
            tp_size=1,
            pp_rank=0,
            pp_size=1,
            attn_cp_rank=0,
            attn_cp_size=1,
            is_mla_model=False,
            enable_storage_metrics=False,
            is_page_first_layout=True,
            model_name="test-v1",
            extra_config={"max_size": 0, "min_free_space": 0},
        )
        with envs.SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR.override(str(self.root)):
            backend = HiCacheFile(config)
        backend.register_mem_host_pool_v2(staging, PoolName.KV)

        def copy_to_device(host_ids, device_ids):
            device[device_ids] = staging.data[host_ids]

        controller = SimpleNamespace(
            storage_backend=backend,
            mem_pool_host=staging,
            storage_config=config,
            load_static_pages=copy_to_device,
        )
        return SimpleNamespace(
            cache_controller=controller,
            enable_storage=True,
            disable=False,
            supports_swa=lambda: False,
            supports_mamba=lambda: False,
            sidecar_pool_specs=[],
            token_to_kv_pool_allocator=SimpleNamespace(
                size=16,
                device="cpu",
                page_size=2,
                get_kvcache=lambda: SimpleNamespace(size=22),
            ),
            tp_world_size=1,
            tp_group=None,
            resident_prefixes=None,
        )

    def test_snapshot_restart_and_incomplete_read(self):
        catalog = self.catalog()
        staging = _StagingPage()
        device = torch.full((24,), -1)
        writer = self._file_cache(staging, device)
        store = writer.cache_controller.storage_backend
        for i, key in enumerate(catalog.keys):
            self.assertTrue(store.set(key, torch.tensor([2 * i, 2 * i + 1])))
        initialize_warm_start(writer, catalog, "snapshot")
        self.assertEqual(writer.warm_start_info["reserved_tokens"], 0)
        # A new backend has only the published snapshot. A missing ordinary
        # object cannot turn a valid restore into a recompute.
        for key in catalog.keys:
            (self.root / (store._get_suffixed_key(key) + ".bin")).unlink()
        reader = self._file_cache(staging, device)
        with patch.object(ResidentPrefixes, "publish", autospec=True):
            initialize_warm_start(reader, catalog, "restore")
        self.assertEqual(reader.warm_start_info["reserved_tokens"], 6)
        self.assertEqual(device[:18].tolist(), [-1] * 18)
        self.assertEqual(device[18:].tolist(), list(range(6)))
        self.assertFalse(staging.in_use)

        alias = store._get_suffixed_key("warm-start-v1-" + catalog.keys[-1])
        (self.root / (alias + ".bin")).write_bytes(b"x")
        reader = self._file_cache(staging, device)
        with (
            self.assertRaisesRegex(RuntimeError, "Incomplete"),
            patch.object(ResidentPrefixes, "publish") as publish,
        ):
            initialize_warm_start(reader, catalog, "restore")
        self.assertFalse(staging.in_use)
        self.assertIsNone(reader.resident_prefixes)
        publish.assert_not_called()

    def test_snapshot_checks_existing_alias_contents(self):
        catalog = self.catalog()
        staging = _StagingPage()
        writer = self._file_cache(staging, torch.empty(24))
        store = writer.cache_controller.storage_backend
        for key in catalog.keys:
            self.assertTrue(store.set(key, torch.tensor([7, 11])))
        self.assertTrue(
            store.set("warm-start-v1-" + catalog.keys[0], torch.tensor([7, 12]))
        )
        with self.assertRaisesRegex(RuntimeError, "snapshot data differs"):
            initialize_warm_start(writer, catalog, "snapshot")
        self.assertFalse(staging.in_use)
        self.assertFalse(hasattr(writer, "warm_start_info"))

    def test_peer_failure_and_catalog_disagreement_do_not_publish(self):
        catalog = self.catalog()
        cache = self._file_cache(_StagingPage(), torch.empty(24))
        cache.tp_world_size = 2
        for peer in [
            (catalog.digest, "restore", "missing shard"),
            ("different", "restore", None),
        ]:

            def gather(events, mine, group):
                events[:] = [mine, peer]

            with (
                self.subTest(peer=peer),
                patch(
                    "sglang.srt.mem_cache.hicache_warm_start._transfer_catalog",
                    return_value=48,
                ),
                patch.object(
                    torch.distributed, "all_gather_object", side_effect=gather
                ),
                self.assertRaises(RuntimeError),
            ):
                initialize_warm_start(cache, catalog, "restore")
            self.assertIsNone(cache.resident_prefixes)

    def test_resident_prefixes_block_weight_replacement(self):
        from sglang.srt.managers.scheduler_components.weight_updater import (
            SchedulerWeightUpdaterManager,
        )

        # These requests must return before any runner or update session is touched.
        manager = object.__new__(SchedulerWeightUpdaterManager)
        cache = SimpleNamespace(resident_prefixes=ResidentPrefixes(self.catalog(), 18))
        manager.scheduler = SimpleNamespace(tree_cache=cache)
        for update in (
            manager.begin_weight_update,
            manager.update_weights_from_disk,
            manager.update_weights_from_ipc,
        ):
            with self.subTest(update=update.__name__):
                self.assertFalse(update(None).success)

    def test_pins_survive_eviction_and_flush_without_entering_free_list(self):
        from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
        from sglang.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams
        from sglang.srt.mem_cache.radix_cache import RadixKey
        from sglang.test.kits.unified_radix_cache import fixtures
        from sglang.test.kits.unified_radix_cache.config import CacheConfig
        from sglang.test.kits.unified_radix_cache.fixtures import (
            build_fixture,
            match_prefix,
        )

        with (
            patch.object(fixtures, "get_device", return_value="cpu"),
            patch.object(
                fixtures,
                "TokenToKVPoolAllocator",
                partial(PagedTokenToKVPoolAllocator, page_size=2),
            ),
        ):
            cache, allocator, _ = build_fixture(CacheConfig(page_size=2, kv_size=16))
        catalog = self.catalog()
        cache.resident_prefixes = ResidentPrefixes(catalog, first_slot=18)
        cache.resident_prefixes.publish(cache)
        for _ in range(2):
            # A real suffix occupies ordinary slots and eviction returns only that page.
            suffix = allocator.alloc(2)
            cache.insert(
                InsertParams(
                    key=RadixKey(array("q", [1, 2, 3, 4, 7, 8])),
                    value=torch.cat((torch.tensor([18, 19, 20, 21]), suffix)),
                    prev_prefix_len=4,
                )
            )
            self.assertEqual(allocator.available_size(), 14)
            self.assertEqual(cache.full_evictable_size(), 2)
            cache.evict(EvictParams(num_tokens=16))
            self.assertEqual(
                cache.path_device_indices(
                    match_prefix(cache, [1, 2, 3, 4]).last_device_node
                ).tolist(),
                [18, 19, 20, 21],
            )
            self.assertEqual(
                cache.path_device_indices(
                    match_prefix(cache, [1, 2, 5, 6]).last_device_node
                ).tolist(),
                [18, 19, 22, 23],
            )
            self.assertEqual(cache.full_evictable_size(), 0)
            self.assertEqual(cache.full_protected_size(), 0)
            self.assertEqual(allocator.available_size(), 16)
            self.assertEqual(
                sorted(allocator.get_all_free_pages().tolist()), list(range(1, 9))
            )
            cache.reset()
            allocator.clear()


if __name__ == "__main__":
    unittest.main()
