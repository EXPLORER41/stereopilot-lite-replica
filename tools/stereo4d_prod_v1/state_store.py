#!/usr/bin/env python3
"""SQLite-WAL state store with atomic per-item claims.

There is deliberately no automatic lease stealing or row deletion.  A stale
running claim must be reviewed explicitly so that two workers cannot silently
process the same dataset item.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SCHEMA = """
CREATE TABLE IF NOT EXISTS item_state (
    pipeline_release TEXT NOT NULL,
    release_id TEXT NOT NULL,
    shard_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    item_id TEXT NOT NULL,
    contract_hash TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('running', 'complete', 'failed', 'invalid')),
    attempt_id TEXT NOT NULL,
    worker_id TEXT NOT NULL,
    started_unix REAL NOT NULL,
    finished_unix REAL,
    receipt_path TEXT,
    error_json TEXT,
    PRIMARY KEY (pipeline_release, release_id, shard_id, stage, item_id, contract_hash)
);
CREATE INDEX IF NOT EXISTS item_state_status_idx
ON item_state (release_id, shard_id, stage, status);
CREATE TABLE IF NOT EXISTS attempt_history (
    pipeline_release TEXT NOT NULL,
    release_id TEXT NOT NULL,
    shard_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    item_id TEXT NOT NULL,
    contract_hash TEXT NOT NULL,
    attempt_id TEXT NOT NULL PRIMARY KEY,
    worker_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('running', 'complete', 'failed', 'invalid')),
    started_unix REAL NOT NULL,
    finished_unix REAL,
    receipt_path TEXT,
    error_json TEXT
);
"""


@dataclass(frozen=True)
class ItemKey:
    pipeline_release: str
    release_id: str
    shard_id: str
    stage: str
    item_id: str
    contract_hash: str

    def values(self) -> tuple[str, str, str, str, str, str]:
        return (
            self.pipeline_release,
            self.release_id,
            self.shard_id,
            self.stage,
            self.item_id,
            self.contract_hash,
        )


class StateStore:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path, timeout=60.0, isolation_level=None)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=FULL")
        self.connection.execute("PRAGMA foreign_keys=ON")
        self.connection.executescript(SCHEMA)

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "StateStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def get(self, key: ItemKey) -> dict[str, Any] | None:
        row = self.connection.execute(
            """
            SELECT * FROM item_state
            WHERE pipeline_release=? AND release_id=? AND shard_id=?
              AND stage=? AND item_id=? AND contract_hash=?
            """,
            key.values(),
        ).fetchone()
        return dict(row) if row is not None else None

    def claim(self, key: ItemKey, worker_id: str, *, retry_failed: bool = False) -> dict[str, Any]:
        attempt_id = uuid.uuid4().hex
        now = time.time()
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            existing = self.get(key)
            if existing is None:
                self.connection.execute(
                    """
                    INSERT INTO item_state (
                        pipeline_release, release_id, shard_id, stage, item_id,
                        contract_hash, status, attempt_id, worker_id, started_unix
                    ) VALUES (?, ?, ?, ?, ?, ?, 'running', ?, ?, ?)
                    """,
                    (*key.values(), attempt_id, worker_id, now),
                )
                self.connection.execute(
                    """
                    INSERT INTO attempt_history (
                        pipeline_release, release_id, shard_id, stage, item_id,
                        contract_hash, attempt_id, worker_id, status, started_unix
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'running', ?)
                    """,
                    (*key.values(), attempt_id, worker_id, now),
                )
                outcome = {"outcome": "claimed", "attempt_id": attempt_id}
            elif existing["status"] == "complete":
                outcome = {
                    "outcome": "already_complete",
                    "attempt_id": existing["attempt_id"],
                    "receipt_path": existing["receipt_path"],
                }
            elif existing["status"] == "failed" and retry_failed:
                cursor = self.connection.execute(
                    """
                    UPDATE item_state
                    SET status='running', attempt_id=?, worker_id=?, started_unix=?,
                        finished_unix=NULL, receipt_path=NULL, error_json=NULL
                    WHERE pipeline_release=? AND release_id=? AND shard_id=?
                      AND stage=? AND item_id=? AND contract_hash=?
                      AND status='failed'
                    """,
                    (attempt_id, worker_id, now, *key.values()),
                )
                if cursor.rowcount != 1:
                    raise RuntimeError("failed item could not be claimed for retry")
                self.connection.execute(
                    """
                    INSERT INTO attempt_history (
                        pipeline_release, release_id, shard_id, stage, item_id,
                        contract_hash, attempt_id, worker_id, status, started_unix
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'running', ?)
                    """,
                    (*key.values(), attempt_id, worker_id, now),
                )
                outcome = {"outcome": "claimed_retry", "attempt_id": attempt_id}
            else:
                outcome = {
                    "outcome": "blocked",
                    "status": existing["status"],
                    "attempt_id": existing["attempt_id"],
                    "worker_id": existing["worker_id"],
                    "started_unix": existing["started_unix"],
                }
                if existing["status"] == "invalid":
                    outcome["requires_new_workspace"] = True
                    outcome["reason"] = (
                        "invalid immutable artifacts cannot be repaired in place"
                    )
            self.connection.execute("COMMIT")
            return outcome
        except Exception:
            self.connection.execute("ROLLBACK")
            raise

    def complete(self, key: ItemKey, attempt_id: str, receipt_path: str) -> None:
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            now = time.time()
            cursor = self.connection.execute(
                """
                UPDATE item_state
                SET status='complete', finished_unix=?, receipt_path=?, error_json=NULL
                WHERE pipeline_release=? AND release_id=? AND shard_id=?
                  AND stage=? AND item_id=? AND contract_hash=?
                  AND status='running' AND attempt_id=?
                """,
                (now, receipt_path, *key.values(), attempt_id),
            )
            if cursor.rowcount != 1:
                existing = self.get(key)
                if (
                    existing is not None
                    and existing["status"] == "complete"
                    and existing["attempt_id"] == attempt_id
                    and existing["receipt_path"] == receipt_path
                ):
                    self.connection.execute("COMMIT")
                    return
                raise RuntimeError("claim token does not own one running item")
            history = self.connection.execute(
                """
                UPDATE attempt_history
                SET status='complete', finished_unix=?, receipt_path=?, error_json=NULL
                WHERE attempt_id=? AND status='running'
                """,
                (now, receipt_path, attempt_id),
            )
            if history.rowcount != 1:
                raise RuntimeError("running attempt history is missing during completion")
            self.connection.execute("COMMIT")
        except Exception:
            self.connection.execute("ROLLBACK")
            raise

    def fail(self, key: ItemKey, attempt_id: str, error: dict[str, Any]) -> None:
        error_json = json.dumps(error, ensure_ascii=False, sort_keys=True)
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            cursor = self.connection.execute(
                """
                UPDATE item_state
                SET status='failed', finished_unix=?, error_json=?
                WHERE pipeline_release=? AND release_id=? AND shard_id=?
                  AND stage=? AND item_id=? AND contract_hash=?
                  AND status='running' AND attempt_id=?
                """,
                (time.time(), error_json, *key.values(), attempt_id),
            )
            if cursor.rowcount != 1:
                raise RuntimeError("claim token does not own one running item")
            history = self.connection.execute(
                """
                UPDATE attempt_history
                SET status='failed', finished_unix=?, error_json=?
                WHERE attempt_id=? AND status='running'
                """,
                (time.time(), error_json, attempt_id),
            )
            if history.rowcount != 1:
                raise RuntimeError("running attempt history is missing during failure")
            self.connection.execute("COMMIT")
        except Exception:
            self.connection.execute("ROLLBACK")
            raise

    def abandon(
        self, key: ItemKey, attempt_id: str, reason: dict[str, Any]
    ) -> None:
        """Explicitly convert one known running attempt to failed.

        There is deliberately no wall-clock lease takeover: a slow worker must
        never be mistaken for a dead worker.  An operator first verifies that
        the recorded process is gone, then supplies the exact attempt token;
        the ordinary explicit ``retry_failed`` path can subsequently claim it.
        """

        if not isinstance(reason, dict) or not reason:
            raise RuntimeError("abandonment requires a non-empty reason object")
        if "abandoned" in reason:
            raise RuntimeError("abandonment reason may not override the marker")
        self.fail(key, attempt_id, {"abandoned": True, **reason})

    def invalidate_complete(
        self, key: ItemKey, receipt_path: str | None, error: dict[str, Any]
    ) -> None:
        error_json = json.dumps(error, ensure_ascii=False, sort_keys=True)
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            existing = self.get(key)
            if existing is None or existing["status"] != "complete":
                raise RuntimeError("only a complete item may be invalidated")
            if receipt_path is not None and existing["receipt_path"] != receipt_path:
                raise RuntimeError("completed receipt path differs from invalidation evidence")
            now = time.time()
            item = self.connection.execute(
                """
                UPDATE item_state
                SET status='invalid', finished_unix=?, error_json=?
                WHERE pipeline_release=? AND release_id=? AND shard_id=?
                  AND stage=? AND item_id=? AND contract_hash=? AND status='complete'
                """,
                (now, error_json, *key.values()),
            )
            if item.rowcount != 1:
                raise RuntimeError("complete item changed during invalidation")
            history = self.connection.execute(
                """
                UPDATE attempt_history
                SET status='invalid', finished_unix=?, error_json=?
                WHERE attempt_id=? AND status='complete'
                """,
                (now, error_json, existing["attempt_id"]),
            )
            if history.rowcount != 1:
                raise RuntimeError("complete attempt history is missing during invalidation")
            self.connection.execute("COMMIT")
        except Exception:
            self.connection.execute("ROLLBACK")
            raise


def item_key_from_args(args: argparse.Namespace) -> ItemKey:
    return ItemKey(
        pipeline_release=args.pipeline_release,
        release_id=args.release_id,
        shard_id=args.shard_id,
        stage=args.stage,
        item_id=args.item_id,
        contract_hash=args.contract_hash,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--pipeline-release", default="stereo4d-prod-v1")
    parser.add_argument("--release-id", required=True)
    parser.add_argument("--shard-id", required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--item-id", required=True)
    parser.add_argument("--contract-hash", required=True)
    subparsers = parser.add_subparsers(dest="command", required=True)

    claim_parser = subparsers.add_parser("claim")
    claim_parser.add_argument("--worker-id", required=True)
    claim_parser.add_argument("--retry-failed", action="store_true")

    complete_parser = subparsers.add_parser("complete")
    complete_parser.add_argument("--attempt-id", required=True)
    complete_parser.add_argument("--receipt-path", required=True)

    fail_parser = subparsers.add_parser("fail")
    fail_parser.add_argument("--attempt-id", required=True)
    fail_parser.add_argument("--error-json", required=True)

    abandon_parser = subparsers.add_parser("abandon")
    abandon_parser.add_argument("--attempt-id", required=True)
    abandon_parser.add_argument("--reason-json", required=True)

    subparsers.add_parser("status")
    args = parser.parse_args()
    key = item_key_from_args(args)
    with StateStore(args.db) as store:
        if args.command == "claim":
            result = store.claim(key, args.worker_id, retry_failed=args.retry_failed)
        elif args.command == "complete":
            store.complete(key, args.attempt_id, args.receipt_path)
            result = {"outcome": "complete"}
        elif args.command == "fail":
            store.fail(key, args.attempt_id, json.loads(args.error_json))
            result = {"outcome": "failed"}
        elif args.command == "abandon":
            store.abandon(key, args.attempt_id, json.loads(args.reason_json))
            result = {"outcome": "abandoned_to_failed"}
        else:
            result = {"outcome": "status", "item": store.get(key)}
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
