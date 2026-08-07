#!/usr/bin/env python3
"""Independent fail-closed gate for one immutable caption_81f shard."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from caption_81f import (
    DECODE_CONTRACT,
    GENERATION_CONTRACT,
    PHYSICAL_CONTRACT,
    SAMPLED_FRAME_INDICES,
    STAGE,
    canonical_json_sha256,
    contains_absolute_machine_path,
    dataset_view_seal,
    model_snapshot_identity,
    media_binary_identity,
    receipt_paths,
    stage_config,
    tool_bundle_identity,
    validate_receipt,
    validate_upstream,
    workspace_identity,
)
from contract_utils import (
    assert_run_workspace,
    load_pipeline_bundle,
    read_json_snapshot,
    read_jsonl_snapshot,
    require_safe_output_path,
    sha256_file,
    validate_identifier,
    validate_release_plan,
    verify_workspace_identity,
)
from state_store import ItemKey, StateStore


def exact_scope(path: Path, expected: set[str], suffix: str, workspace: Path) -> None:
    require_safe_output_path(path, workspace, "caption scope directory")
    if path.is_symlink() or not path.is_dir():
        raise RuntimeError(f"caption scope directory is missing or symlinked: {path}")
    staging = path / ".immutable_staging"
    entries = [entry for entry in path.iterdir() if entry.name != ".immutable_staging"]
    if staging.exists():
        require_safe_output_path(staging, workspace, "caption immutable staging")
        if staging.is_symlink() or not staging.is_dir():
            raise RuntimeError(f"caption immutable staging is invalid: {staging}")
        for evidence in staging.iterdir():
            require_safe_output_path(evidence, workspace, "caption staged evidence")
            if evidence.is_symlink() or not evidence.is_file():
                raise RuntimeError(f"unexpected caption staged evidence: {evidence}")
    for entry in entries:
        require_safe_output_path(entry, workspace, "caption scope entry")
        if entry.is_symlink() or not entry.is_file() or entry.suffix != suffix:
            raise RuntimeError(f"unexpected caption scope entry: {entry}")
    stems = {entry.stem for entry in entries}
    if stems != expected or len(entries) != len(expected):
        raise RuntimeError(f"caption scope mismatch under {path}")


def exact_right_dataset_scope(path: Path, stems: set[str], workspace: Path) -> None:
    require_safe_output_path(path, workspace, "caption right dataset root")
    if path.is_symlink() or not path.is_dir():
        raise RuntimeError("caption right dataset root is missing or symlinked")
    files = []
    for entry in path.iterdir():
        if entry.name == ".immutable_staging":
            if entry.is_symlink() or not entry.is_dir():
                raise RuntimeError("caption right immutable staging is invalid")
            continue
        if entry.name == "cache":
            if entry.is_symlink() or not entry.is_dir():
                raise RuntimeError("reserved caption cache child is invalid")
            continue
        require_safe_output_path(entry, workspace, "caption right dataset entry")
        if entry.is_symlink() or not entry.is_file() or entry.suffix not in {".mp4", ".txt"}:
            raise RuntimeError(f"unexpected caption right dataset entry: {entry}")
        files.append(entry)
    expected_names = {f"{stem}.mp4" for stem in stems} | {
        f"{stem}.txt" for stem in stems
    }
    if {entry.name for entry in files} != expected_names or len(files) != len(expected_names):
        raise RuntimeError("caption right dataset payload scope mismatch")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--upstream-manifest", type=Path, required=True)
    parser.add_argument("--upstream-gate", type=Path, required=True)
    parser.add_argument("--release-plan", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--release-id", required=True)
    parser.add_argument("--shard-id", required=True)
    parser.add_argument("--expected-clips", type=int, default=0)
    parser.add_argument("--caption-python", type=Path, required=True)
    parser.add_argument("--caption-tool", type=Path, required=True)
    parser.add_argument("--caption-tool-dependency", type=Path, action="append", default=[])
    parser.add_argument("--model-snapshot", type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path, required=True)
    parser.add_argument("--ffprobe", type=Path, required=True)
    parser.add_argument("--status-file", type=Path)
    parser.add_argument(
        "--pipeline-contract",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--official-sources-lock",
        type=Path,
        default=Path(__file__).resolve().parent / "config" / "official_sources.lock.json",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    bundle = load_pipeline_bundle(args.pipeline_contract, args.official_sources_lock)
    args.release_id = validate_identifier(args.release_id, "release_id")
    args.shard_id = validate_identifier(args.shard_id, "shard_id")
    plan_identity = validate_release_plan(
        args.release_plan,
        args.candidates,
        bundle["pipeline_release"],
        args.release_id,
        args.shard_id,
        bundle["contract_sha256"],
        bundle["official_lock_sha256"],
        bundle["contract"],
    )
    args.workspace = assert_run_workspace(args.workspace, bundle["protected_roots"])
    verify_workspace_identity(
        args.workspace,
        workspace_identity(bundle, args.release_id, args.shard_id, plan_identity),
    )
    if args.status_file is not None:
        if not args.status_file.is_file() or args.status_file.read_text(
            encoding="utf-8"
        ).strip() != "0":
            raise RuntimeError("caption stage status file is missing or nonzero")

    upstream = validate_upstream(
        candidates_path=args.candidates,
        upstream_manifest_path=args.upstream_manifest,
        upstream_gate_path=args.upstream_gate,
        release_plan_path=args.release_plan,
        workspace=args.workspace,
        release_id=args.release_id,
        shard_id=args.shard_id,
        expected_clips=args.expected_clips,
        bundle=bundle,
        plan_identity=plan_identity,
    )
    config = stage_config(
        bundle=bundle,
        model_identity=model_snapshot_identity(
            args.model_snapshot,
            caption_lock=bundle["official_lock"]["caption"],
            official_lock_path=args.official_sources_lock,
        ),
        tools_identity=tool_bundle_identity(
            args.caption_python, args.caption_tool, args.caption_tool_dependency
        ),
        media_binaries=media_binary_identity(args.ffmpeg, args.ffprobe),
    )
    config_sha256 = canonical_json_sha256(config)
    contract_hash = hashlib.sha256(
        "\0".join(
            (
                config_sha256,
                upstream["candidate_manifest_sha256"],
                upstream["upstream_manifest_sha256"],
                upstream["upstream_gate_sha256"],
                upstream["release_plan_sha256"],
            )
        ).encode("ascii")
    ).hexdigest()

    manifest_path = args.workspace / "manifests" / "caption_manifest.jsonl"
    audit_manifest_path = args.workspace / "manifests" / "caption_audit_manifest.jsonl"
    summary_path = args.workspace / "manifests" / "caption_summary.json"
    state_path = args.workspace / "state.sqlite3"
    for label, path in (
        ("caption manifest", manifest_path),
        ("caption audit manifest", audit_manifest_path),
        ("caption summary", summary_path),
        ("caption state database", state_path),
    ):
        require_safe_output_path(path, args.workspace, label)
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"required caption artifact is missing or symlinked: {path}")

    rows, manifest_sha256 = read_jsonl_snapshot(manifest_path)
    audit_rows, audit_manifest_sha256 = read_jsonl_snapshot(audit_manifest_path)
    summary, _ = read_json_snapshot(summary_path)
    expected_count = upstream["expected_clips"]
    candidate_ids = [candidate["clip_id"] for candidate in upstream["candidates"]]
    expected_compact = [
        {"stem": clip_id, "domain_label": "parallel"} for clip_id in candidate_ids
    ]
    if rows != expected_compact:
        raise RuntimeError("compact caption manifest count/order/schema differs")
    if (
        len(audit_rows) != expected_count
        or [row.get("clip_id") for row in audit_rows] != candidate_ids
    ):
        raise RuntimeError("caption audit manifest count/order differs from accepted scope")
    if contains_absolute_machine_path(rows) or contains_absolute_machine_path(audit_rows):
        raise RuntimeError("portable caption manifests contain an absolute machine path")

    expected_summary: dict[str, Any] = {
        "schema_version": 1,
        "pipeline_release": bundle["pipeline_release"],
        "release_id": args.release_id,
        "shard_id": args.shard_id,
        "selected_count": upstream["selected_count"],
        "accepted_input_count": expected_count,
        "rejected_upstream_count": upstream["rejected_count"],
        "caption_count": expected_count,
        "empty_caption_count": 0,
        "failed_count": 0,
        "status": "complete",
        "physical_contract": PHYSICAL_CONTRACT,
        "sampled_frame_indices": SAMPLED_FRAME_INDICES,
        "decode_contract": DECODE_CONTRACT,
        "generation_contract": GENERATION_CONTRACT,
        "batch_process_count": 1,
        "model_load_count_contract": 1,
        "config_sha256": config_sha256,
        "contract_hash": contract_hash,
        "candidate_manifest_sha256": upstream["candidate_manifest_sha256"],
        "upstream_manifest_sha256": upstream["upstream_manifest_sha256"],
        "upstream_gate_sha256": upstream["upstream_gate_sha256"],
        "release_plan_sha256": upstream["release_plan_sha256"],
        "shard_manifest_sha256": plan_identity["shard_manifest_sha256"],
        "pipeline_contract_sha256": bundle["contract_sha256"],
        "official_sources_lock_sha256": bundle["official_lock_sha256"],
        "portable_manifest_has_absolute_paths": False,
        "caption_manifest_sha256": manifest_sha256,
        "caption_audit_manifest_sha256": audit_manifest_sha256,
        "dataset_view": dataset_view_seal(audit_rows),
    }
    for field, value in expected_summary.items():
        if summary.get(field) != value:
            raise RuntimeError(f"caption summary mismatch for {field}")

    expected_stems = set(candidate_ids)
    exact_scope(
        args.workspace / "artifacts" / "caption_81f_dataset" / "left",
        expected_stems,
        ".mp4",
        args.workspace,
    )
    exact_right_dataset_scope(
        args.workspace / "artifacts" / "caption_81f_dataset" / "right",
        expected_stems,
        args.workspace,
    )
    exact_scope(
        args.workspace / "artifacts" / STAGE / "results",
        expected_stems,
        ".json",
        args.workspace,
    )
    exact_scope(
        args.workspace / "receipts" / STAGE,
        expected_stems,
        ".json",
        args.workspace,
    )
    batch_ids = {row.get("batch", {}).get("batch_id") for row in audit_rows}
    if len(batch_ids) != 1 or None in batch_ids:
        raise RuntimeError("caption manifest is not bound to exactly one shard batch")
    batch_id = next(iter(batch_ids))
    exact_scope(
        args.workspace / "requests" / STAGE,
        {batch_id},
        ".jsonl",
        args.workspace,
    )
    exact_scope(
        args.workspace / "receipts" / "caption_batches",
        {batch_id},
        ".json",
        args.workspace,
    )
    for failure_name in ("caption_failures", "caption_batch_failures"):
        failure_root = args.workspace / "receipts" / failure_name
        require_safe_output_path(failure_root, args.workspace, "caption failure root")
        if failure_root.exists() and any(failure_root.rglob("*.json")):
            raise RuntimeError("caption failure evidence exists in a purported passing workspace")

    with StateStore(state_path) as store:
        for candidate, row in zip(upstream["candidates"], audit_rows, strict=True):
            clip_id = candidate["clip_id"]
            receipt_path = receipt_paths(args.workspace, clip_id)["receipt"]
            receipt, _ = read_json_snapshot(receipt_path)
            if receipt != row:
                raise RuntimeError(f"caption manifest row differs from receipt: {clip_id}")
            validate_receipt(
                receipt,
                candidate=candidate,
                media=upstream["media"][clip_id],
                workspace=args.workspace,
                config=config,
                config_sha256=config_sha256,
                contract_hash=contract_hash,
                upstream=upstream,
                bundle=bundle,
                release_id=args.release_id,
                shard_id=args.shard_id,
            )
            key = ItemKey(
                bundle["pipeline_release"],
                args.release_id,
                args.shard_id,
                STAGE,
                clip_id,
                contract_hash,
            )
            state = store.get(key)
            expected_receipt_role = receipt_path.relative_to(args.workspace).as_posix()
            if (
                state is None
                or state.get("status") != "complete"
                or state.get("receipt_path") != expected_receipt_role
            ):
                raise RuntimeError(f"caption state is not complete and bound: {clip_id}")

    result = {
        "schema_version": 1,
        "status": "pass",
        "pipeline_release": bundle["pipeline_release"],
        "release_id": args.release_id,
        "shard_id": args.shard_id,
        "selected_count": upstream["selected_count"],
        "accepted_count": expected_count,
        "rejected_count": upstream["rejected_count"],
        "unresolved_count": 0,
        "caption_count": expected_count,
        "empty_caption_count": 0,
        "physical_contract": PHYSICAL_CONTRACT,
        "sampled_frame_indices": SAMPLED_FRAME_INDICES,
        "decode_contract": DECODE_CONTRACT,
        "selected_count": upstream["selected_count"],
        "accepted_input_count": expected_count,
        "rejected_upstream_count": upstream["rejected_count"],
        "batch_process_count": 1,
        "caption_manifest_sha256": manifest_sha256,
        "caption_audit_manifest_sha256": audit_manifest_sha256,
        "candidate_manifest_sha256": upstream["candidate_manifest_sha256"],
        "upstream_manifest_sha256": upstream["upstream_manifest_sha256"],
        "upstream_gate_sha256": upstream["upstream_gate_sha256"],
        "shard_manifest_sha256": plan_identity["shard_manifest_sha256"],
        "release_plan_sha256": upstream["release_plan_sha256"],
        "pipeline_contract_sha256": bundle["contract_sha256"],
        "official_sources_lock_sha256": bundle["official_lock_sha256"],
        "config_sha256": config_sha256,
        "contract_hash": contract_hash,
        "dataset_view": dataset_view_seal(audit_rows),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
