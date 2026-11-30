"""Cold-worker restart using a file L3 snapshot and an independent device quota."""

import json
import tempfile
import time
import unittest
from contextlib import contextmanager
from pathlib import Path

import requests

from sglang.srt.mem_cache.utils import get_storage_hash_str
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_SMALL_MODEL_NAME_FOR_TEST_QWEN,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_cuda_ci(est_time=150, stage="nightly", runner_config="1-gpu-small")


class TestHiCachePrefixRestart(CustomTestCase):
    page_size = 16
    quota = 4096
    model_id = "prefix-restart-test-v1"

    @contextmanager
    def server(self, root, mode=None):
        args = [
            "--enable-hierarchical-cache",
            "--hicache-storage-backend",
            "file",
            "--hicache-write-policy",
            "write_through",
            "--page-size",
            str(self.page_size),
            "--max-total-tokens",
            str(self.quota),
            "--served-model-name",
            self.model_id,
            "--enable-cache-report",
            "--hicache-ratio",
            "2",
        ]
        if mode:
            args += [
                "--hicache-warm-start-catalog",
                str(root / "prefixes.json"),
                "--hicache-warm-start-mode",
                mode,
            ]
        process = popen_launch_server(
            DEFAULT_SMALL_MODEL_NAME_FOR_TEST_QWEN,
            DEFAULT_URL_FOR_TEST,
            DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=args,
            env={"SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR": str(root)},
        )
        try:
            yield
        finally:
            terminate_and_kill_process_tree(process)

    def generate(self, ids):
        response = requests.post(
            f"{DEFAULT_URL_FOR_TEST}/generate",
            json={
                "input_ids": ids,
                "sampling_params": {"temperature": 0, "max_new_tokens": 1},
            },
            timeout=60,
        )
        response.raise_for_status()
        return response.json()

    def state(self):
        response = requests.get(f"{DEFAULT_URL_FOR_TEST}/server_info", timeout=30)
        response.raise_for_status()
        return response.json()["internal_states"][0]

    def test_restart_from_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ids = list(range(100, 164))
            catalog = dict(
                version=1,
                page_size=self.page_size,
                model_id=self.model_id,
                prefixes=[ids],
            )
            (root / "prefixes.json").write_text(json.dumps(catalog))
            prompt = ids + [101]
            hashes = get_storage_hash_str(ids, page_size=self.page_size)
            with self.server(root):
                baseline = self.generate(prompt)
                self.assertEqual(
                    self.state()["memory_usage"]["token_capacity"], self.quota
                )
                deadline = time.monotonic() + 60
                while not all(any(root.glob(f"{h}_*.bin")) for h in hashes):
                    self.assertLess(
                        time.monotonic(), deadline, "L3 write-through did not finish"
                    )
                    time.sleep(0.2)
            with self.server(root, "snapshot"):
                self.assertEqual(
                    self.state()["hicache_warm_start"]["state"], "snapshot_complete"
                )
            # Remove only this test's ordinary prefix files. Restore must read its own snapshot.
            for h in hashes:
                for path in root.glob(f"{h}_*.bin"):
                    path.unlink()
            with self.server(root, "restore"):
                state = self.state()
                self.assertEqual(state["memory_usage"]["token_capacity"], self.quota)
                self.assertEqual(
                    state["hicache_warm_start"]["reserved_tokens"], len(ids)
                )
                for _ in range(2):
                    result = self.generate(prompt)
                    meta = result["meta_info"]
                    self.assertEqual(meta["cached_tokens"], len(ids))
                    self.assertEqual(meta["cached_tokens_details"]["device"], len(ids))
                    self.assertEqual(meta["cached_tokens_details"]["storage"], 0)
                    self.assertEqual(result["output_ids"], baseline["output_ids"])
                    flushed = requests.post(
                        f"{DEFAULT_URL_FOR_TEST}/flush_cache",
                        params={"timeout": 30},
                        timeout=40,
                    )
                    flushed.raise_for_status()


if __name__ == "__main__":
    unittest.main()
