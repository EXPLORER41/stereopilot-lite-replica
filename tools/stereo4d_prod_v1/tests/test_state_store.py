from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

from state_store import ItemKey, StateStore  # noqa: E402


class StateStoreTests(unittest.TestCase):
    def key(self) -> ItemKey:
        return ItemKey(
            pipeline_release="stereo4d-prod-v1",
            release_id="r01",
            shard_id="shard-0001",
            stage="canonical_81f",
            item_id="clip-1",
            contract_hash="a" * 64,
        )

    def test_only_one_worker_claims_item(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.sqlite3"
            with StateStore(path) as first, StateStore(path) as second:
                claimed = first.claim(self.key(), "worker-a")
                blocked = second.claim(self.key(), "worker-b")
                self.assertEqual(claimed["outcome"], "claimed")
                self.assertEqual(blocked["outcome"], "blocked")
                self.assertEqual(blocked["worker_id"], "worker-a")

    def test_complete_is_idempotently_observable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.sqlite3"
            with StateStore(path) as store:
                claimed = store.claim(self.key(), "worker-a")
                store.complete(self.key(), claimed["attempt_id"], "receipt.json")
                observed = store.claim(self.key(), "worker-b")
                self.assertEqual(observed["outcome"], "already_complete")
                self.assertEqual(observed["receipt_path"], "receipt.json")

    def test_failed_item_requires_explicit_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.sqlite3"
            with StateStore(path) as store:
                claimed = store.claim(self.key(), "worker-a")
                store.fail(self.key(), claimed["attempt_id"], {"error": "injected"})
                blocked = store.claim(self.key(), "worker-b")
                retried = store.claim(self.key(), "worker-b", retry_failed=True)
                self.assertEqual(blocked["outcome"], "blocked")
                self.assertEqual(retried["outcome"], "claimed_retry")

    def test_wrong_attempt_cannot_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.sqlite3"
            with StateStore(path) as store:
                store.claim(self.key(), "worker-a")
                with self.assertRaises(RuntimeError):
                    store.complete(self.key(), "wrong-token", "receipt.json")

    def test_explicit_abandon_then_retry_recovers_interrupted_work(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.sqlite3"
            with StateStore(path) as store:
                first = store.claim(self.key(), "worker-a")
                store.abandon(
                    self.key(),
                    first["attempt_id"],
                    {"operator": "test", "reason": "verified process is absent"},
                )
                blocked = store.claim(self.key(), "worker-b")
                self.assertEqual(blocked["outcome"], "blocked")
                self.assertEqual(blocked["status"], "failed")
                retry = store.claim(self.key(), "worker-b", retry_failed=True)
                self.assertEqual(retry["outcome"], "claimed_retry")
                self.assertNotEqual(retry["attempt_id"], first["attempt_id"])

    def test_abandon_requires_exact_running_attempt_and_reason(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.sqlite3"
            with StateStore(path) as store:
                claim = store.claim(self.key(), "worker-a")
                with self.assertRaisesRegex(RuntimeError, "non-empty reason"):
                    store.abandon(self.key(), claim["attempt_id"], {})
                with self.assertRaisesRegex(RuntimeError, "claim token"):
                    store.abandon(
                        self.key(), "wrong-attempt", {"reason": "no process"}
                    )

    def test_invalid_complete_requires_new_workspace(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.sqlite3"
            with StateStore(path) as store:
                claimed = store.claim(self.key(), "worker-a")
                store.complete(self.key(), claimed["attempt_id"], "receipt.json")
                store.invalidate_complete(
                    self.key(),
                    "receipt.json",
                    {"error": "immutable receipt failed live validation"},
                )

                invalid = store.get(self.key())
                self.assertEqual(invalid["status"], "invalid")
                self.assertIn("failed live validation", invalid["error_json"])

                blocked = store.claim(self.key(), "worker-b")
                self.assertEqual(blocked["outcome"], "blocked")
                self.assertEqual(blocked["status"], "invalid")

                retry_attempt = store.claim(
                    self.key(), "worker-b", retry_failed=True
                )
                self.assertEqual(retry_attempt["outcome"], "blocked")
                self.assertEqual(retry_attempt["status"], "invalid")
                self.assertTrue(retry_attempt["requires_new_workspace"])
                self.assertEqual(
                    retry_attempt["attempt_id"], claimed["attempt_id"]
                )
                self.assertEqual(store.get(self.key())["status"], "invalid")

    def test_invalidation_rejects_mismatched_receipt_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.sqlite3"
            with StateStore(path) as store:
                claimed = store.claim(self.key(), "worker-a")
                store.complete(self.key(), claimed["attempt_id"], "receipt.json")
                with self.assertRaisesRegex(RuntimeError, "differs"):
                    store.invalidate_complete(
                        self.key(), "different-receipt.json", {"error": "injected"}
                    )
                self.assertEqual(store.get(self.key())["status"], "complete")


if __name__ == "__main__":
    unittest.main()
