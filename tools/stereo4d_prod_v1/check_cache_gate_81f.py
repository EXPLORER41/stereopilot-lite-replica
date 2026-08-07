#!/usr/bin/env python3
"""Independent, fail-closed gate for one immutable V4 dual-cache shard."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

from cache_dual_81f import (
    STAGE,
    cache_stage_paths,
    common_argument_parser,
    contains_absolute_machine_path,
    portable_role,
    prepare_context,
    revalidate_context_inputs,
    stable_cache_audit,
    stable_file_identity,
)
from contract_utils import (
    atomic_publish_json,
    read_json_snapshot,
    require_safe_output_path,
    validate_identifier,
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = common_argument_parser(__doc__ or f"check_{STAGE}")
    return parser.parse_args(argv)


def read_bound_state(
    state_path: Path,
    *,
    pipeline_release: str,
    release_id: str,
    shard_id: str,
    contract_hash: str,
) -> dict[str, Any]:
    require(state_path.is_file() and not state_path.is_symlink(),
            "cache state database is missing or symlinked")
    uri = state_path.resolve(strict=True).as_uri() + "?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA query_only=ON")
        tables = {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        require("item_state" in tables, "cache state database has no item_state table")
        all_rows = connection.execute(
            """
            SELECT * FROM item_state
            WHERE pipeline_release=? AND release_id=? AND shard_id=?
              AND stage=? AND item_id=?
            """,
            (pipeline_release, release_id, shard_id, STAGE, shard_id),
        ).fetchall()
        require(len(all_rows) == 1,
                "cache state contains zero or multiple generations for this shard")
        rows = [row for row in all_rows if row["contract_hash"] == contract_hash]
        require(len(rows) == 1, "cache state contract_hash differs from the live contract")
        item = dict(rows[0])
        history_rows = connection.execute(
            """
            SELECT * FROM attempt_history
            WHERE pipeline_release=? AND release_id=? AND shard_id=?
              AND stage=? AND item_id=?
            """,
            (pipeline_release, release_id, shard_id, STAGE, shard_id),
        ).fetchall()
        require(len(history_rows) == 1,
                "cache attempt history does not contain exactly one shard attempt")
        history = dict(history_rows[0])
        for field in (
            "pipeline_release",
            "release_id",
            "shard_id",
            "stage",
            "item_id",
            "contract_hash",
            "attempt_id",
            "worker_id",
            "status",
            "started_unix",
            "finished_unix",
            "receipt_path",
            "error_json",
        ):
            require(history.get(field) == item.get(field),
                    f"cache attempt history differs from item_state for {field}")
        return item
    finally:
        connection.close()


def run_gate(args: argparse.Namespace) -> dict[str, Any]:
    context = prepare_context(args, cache_mode="existing")
    paths = cache_stage_paths(context["workspace"], context["shard_id"])
    gate_path = context["workspace"] / "gates" / STAGE / f"{context['shard_id']}.json"
    for label, path in {**paths, "gate": gate_path}.items():
        require_safe_output_path(path, context["workspace"], f"cache gate {label}")
    require(paths["receipt"].is_file() and not paths["receipt"].is_symlink(),
            "cache success receipt is missing or symlinked")
    require(not paths["failure"].exists() and not paths["failure"].is_symlink(),
            "cache failure evidence exists in a purported passing generation")
    require(paths["log"].is_file() and not paths["log"].is_symlink(),
            "cache execution log is missing or symlinked")

    receipt, receipt_sha256 = read_json_snapshot(paths["receipt"])
    expected_fields = {
        "schema_version": 1,
        "status": "complete",
        "stage": STAGE,
        "pipeline_release": context["bundle"]["pipeline_release"],
        "release_id": context["release_id"],
        "shard_id": context["shard_id"],
        "contract_hash": context["contract_hash"],
        "contract": context["contract_material"],
        "runtime_identity": context["runtime_identity"],
    }
    for field, expected in expected_fields.items():
        require(receipt.get(field) == expected, f"cache receipt mismatch for {field}")
    validate_identifier(receipt.get("worker_id"), "receipt.worker_id")
    attempt_id = receipt.get("attempt_id")
    require(isinstance(attempt_id, str) and len(attempt_id) == 32
            and all(character in "0123456789abcdef" for character in attempt_id),
            "cache receipt attempt_id is invalid")
    require(not contains_absolute_machine_path(receipt),
            "cache receipt contains an absolute machine path")

    state = read_bound_state(
        paths["state"],
        pipeline_release=context["bundle"]["pipeline_release"],
        release_id=context["release_id"],
        shard_id=context["shard_id"],
        contract_hash=context["contract_hash"],
    )
    expected_receipt_role = portable_role(
        paths["receipt"].relative_to(context["workspace"]).as_posix(),
        "state receipt role",
    )
    require(state.get("status") == "complete", "cache state is not complete")
    require(state.get("item_id") == context["shard_id"], "cache state item_id mismatch")
    require(state.get("attempt_id") == attempt_id, "cache state attempt_id mismatch")
    require(state.get("worker_id") == receipt["worker_id"], "cache state worker_id mismatch")
    require(state.get("receipt_path") == expected_receipt_role,
            "cache state receipt role mismatch")
    require(state.get("error_json") is None, "complete cache state contains failure data")

    revalidate_context_inputs(context)
    audit, cache_tree = stable_cache_audit(context)
    reservation = audit.get("reservation", {}).get("payload", {})
    require(reservation.get("attempt_id") == attempt_id,
            "cache reservation attempt differs from success receipt")
    require(reservation.get("worker_id") == receipt["worker_id"],
            "cache reservation worker differs from success receipt")
    cache = receipt.get("cache")
    require(isinstance(cache, dict), "cache receipt has no cache section")
    require(cache.get("role") == context["cache_role"], "cache receipt root role mismatch")
    require(cache.get("file_count") == len(cache_tree), "cache receipt file count mismatch")
    require(cache.get("files") == cache_tree, "cache file identities/hashes changed")
    require(cache.get("audit") == audit, "cache tensor/metadata audit changed")
    require(audit.get("expected_count") == args.expected_clips,
            "cache audit count differs from requested shard count")
    mapping = audit.get("stem_index_mapping")
    require(isinstance(mapping, list) and len(mapping) == args.expected_clips,
            "cache stem-index mapping count mismatch")
    require([row.get("stem") for row in mapping] == context["ordered_stems"],
            "cache stem-index mapping differs from shard order")

    live_log = stable_file_identity(
        paths["log"], paths["log"].relative_to(context["workspace"]).as_posix()
    )
    require(receipt.get("execution_log") == live_log,
            "cache execution log identity/hash changed")
    expected_safety = {
        "cache_root_was_fresh": True,
        "regenerate_cache": False,
        "trust_cache": False,
        "destructive_flags": False,
        "cleanup_performed": False,
        "move_performed": False,
        "upload_performed": False,
        "failed_retry_policy": "new_workspace_and_new_generation_only",
    }
    require(receipt.get("safety") == expected_safety, "cache safety receipt mismatch")

    receipt_identity = stable_file_identity(paths["receipt"], expected_receipt_role)
    require(receipt_identity["sha256"] == receipt_sha256,
            "cache receipt changed while gate was reading it")
    result = {
        "schema_version": 1,
        "status": "pass",
        "stage": STAGE,
        "pipeline_release": context["bundle"]["pipeline_release"],
        "release_id": context["release_id"],
        "shard_id": context["shard_id"],
        "contract_hash": context["contract_hash"],
        "expected_count": args.expected_clips,
        "selected_count": context["caption_scope"]["selected_count"],
        "accepted_count": context["caption_scope"]["accepted_count"],
        "rejected_count": context["caption_scope"]["rejected_count"],
        "unresolved_count": 0,
        "cache_file_count": len(cache_tree),
        "cache_namespace": "wan_stereo",
        "model_identity": "wan_stereo_dual",
        "bucket": [832, 480, 81],
        "caption_dataset_view": context["caption_dataset_contract"],
        "receipt": receipt_identity,
        "cache_tree_sha256": hashlib.sha256(
            json.dumps(cache_tree, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "tensor_audit_status": audit["status"],
        "runtime_identity_sha256": context["runtime_identity"]["sha256"],
        "portable_paths": True,
        "problems": [],
    }
    require(not contains_absolute_machine_path(result),
            "cache gate result contains an absolute machine path")
    atomic_publish_json(gate_path, result, allow_identical=True)
    return result


def main(argv: list[str] | None = None) -> int:
    try:
        result = run_gate(parse_args(argv))
    except Exception as error:
        print(
            json.dumps(
                {"status": "fail", "error_type": type(error).__name__, "error": str(error)},
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
