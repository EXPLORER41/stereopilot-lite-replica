#!/usr/bin/env python3
"""Independent fail-closed gate for the reviewed physical-81 QA ledger."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from contract_utils import (
    assert_run_workspace,
    atomic_publish_json,
    load_pipeline_bundle,
    read_json_snapshot,
    read_jsonl_snapshot,
    require_safe_output_path,
    sha256_file,
    validate_identifier,
    validate_release_plan,
    verify_workspace_identity,
)
from review_qa_81f import (
    PHYSICAL_CONTRACT,
    canonical_json_sha256,
    portable_role,
    resolve_decision,
    validate_decisions,
)


MODULE_ROOT = Path(__file__).resolve().parent
DEFAULT_OFFICIAL_SOURCES_LOCK = MODULE_ROOT / "config" / "official_sources.lock.json"


def check(args: argparse.Namespace) -> dict[str, Any]:
    bundle = load_pipeline_bundle(args.pipeline_contract, args.official_sources_lock)
    release_id = validate_identifier(args.release_id, "release_id")
    shard_id = validate_identifier(args.shard_id, "shard_id")
    plan_identity = validate_release_plan(
        args.release_plan,
        args.candidates,
        bundle["pipeline_release"],
        release_id,
        shard_id,
        bundle["contract_sha256"],
        bundle["official_lock_sha256"],
        bundle["contract"],
    )
    workspace = assert_run_workspace(args.workspace, bundle["protected_roots"])
    verify_workspace_identity(
        workspace,
        {
            "schema_version": 1,
            "pipeline_release": bundle["pipeline_release"],
            "release_id": release_id,
            "shard_id": shard_id,
            "pipeline_contract_sha256": bundle["contract_sha256"],
            "official_sources_lock_sha256": bundle["official_lock_sha256"],
            **plan_identity,
        },
    )
    if args.review_root.is_symlink() or not args.review_root.is_dir():
        raise RuntimeError("review root is missing or symlinked")
    for label, path in (
        ("canonical manifest", args.canonical_manifest),
        ("QA manifest", args.qa_manifest),
        ("QA summary", args.qa_summary),
        ("review decisions", args.decisions),
    ):
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"{label} is missing or symlinked: {path}")
    candidates, candidate_sha = read_jsonl_snapshot(args.candidates)
    canonical_rows, canonical_sha = read_jsonl_snapshot(args.canonical_manifest)
    qa_rows, qa_sha = read_jsonl_snapshot(args.qa_manifest)
    qa_summary, qa_summary_sha = read_json_snapshot(args.qa_summary)
    decision_rows, decisions_sha = read_jsonl_snapshot(args.decisions)
    resolutions, resolution_sha = read_jsonl_snapshot(
        args.review_root / "review_resolution_manifest.jsonl"
    )
    accepted, accepted_sha = read_jsonl_snapshot(
        args.review_root / "reviewed_accepted_manifest.jsonl"
    )
    summary, _ = read_json_snapshot(args.review_root / "review_summary.json")
    expected = args.expected_clips or len(candidates)
    candidate_ids = [
        validate_identifier(row.get("clip_id"), f"candidate[{index}].clip_id")
        for index, row in enumerate(candidates)
    ]
    if expected <= 0 or len(candidates) != expected or len(set(candidate_ids)) != expected:
        raise RuntimeError("candidate scope is invalid")
    if [row.get("clip_id") for row in canonical_rows] != candidate_ids:
        raise RuntimeError("canonical manifest order/scope differs from candidates")
    if [row.get("clip_id") for row in qa_rows] != candidate_ids:
        raise RuntimeError("QA manifest order/scope differs from candidates")
    qa_summary_expected = {
        "schema_version": 1,
        "pipeline_release": bundle["pipeline_release"],
        "release_id": release_id,
        "shard_id": shard_id,
        "selected_count": expected,
        "hard_pass_count": expected,
        "hard_fail_count": 0,
        "status": "complete",
        "candidate_manifest_sha256": candidate_sha,
        "canonical_manifest_sha256": canonical_sha,
        "qa_manifest_sha256": qa_sha,
        "pipeline_contract_sha256": bundle["contract_sha256"],
        "official_sources_lock_sha256": bundle["official_lock_sha256"],
        "release_plan_sha256": plan_identity["release_plan_sha256"],
        "shard_manifest_sha256": plan_identity["shard_manifest_sha256"],
    }
    for field, value in qa_summary_expected.items():
        if qa_summary.get(field) != value:
            raise RuntimeError(f"QA summary mismatch for {field}")
    explicit = validate_decisions(decision_rows, set(candidate_ids))
    canonical_by_id = {row["clip_id"]: row for row in canonical_rows}
    qa_by_id = {row["clip_id"]: row for row in qa_rows}
    if [row.get("clip_id") for row in resolutions] != candidate_ids:
        raise RuntimeError("review resolution order/scope differs from candidates")
    accepted_ids = [row.get("clip_id") for row in accepted]
    if len(set(accepted_ids)) != len(accepted_ids):
        raise RuntimeError("accepted manifest contains duplicate clips")
    resolution_by_id = {row["clip_id"]: row for row in resolutions}
    candidate_by_id = {row["clip_id"]: row for row in candidates}
    expected_accepted = [
        clip_id for clip_id in candidate_ids if resolution_by_id[clip_id].get("status") == "accepted"
    ]
    if accepted_ids != expected_accepted:
        raise RuntimeError("accepted manifest differs from review resolutions")
    for row in resolutions:
        clip_id = row.get("clip_id")
        candidate = candidate_by_id.get(clip_id)
        qa = qa_by_id.get(clip_id)
        canonical = canonical_by_id.get(clip_id)
        if (
            candidate is None
            or qa is None
            or canonical is None
            or row.get("video_id") != candidate.get("video_id")
            or row.get("pipeline_release") != bundle["pipeline_release"]
            or row.get("release_id") != release_id
            or row.get("shard_id") != shard_id
            or row.get("candidate_manifest_sha256") != candidate_sha
        ):
            raise RuntimeError(f"review resolution identity mismatch: {clip_id}")
        if (
            row.get("canonical_manifest_sha256") != canonical_sha
            or row.get("qa_manifest_sha256") != qa_sha
            or qa.get("video_id") != candidate.get("video_id")
            or qa.get("status") != "hard_pass"
            or canonical.get("video_id") != candidate.get("video_id")
            or canonical.get("status") != "canonicalized"
        ):
            raise RuntimeError(f"review upstream binding mismatch: {clip_id}")
        qa_receipt_path = workspace / "receipts" / "strict_qa_81f" / f"{clip_id}.json"
        require_safe_output_path(qa_receipt_path, workspace, "QA receipt")
        if qa_receipt_path.is_symlink() or not qa_receipt_path.is_file():
            raise RuntimeError(f"QA receipt is missing or symlinked: {clip_id}")
        qa_receipt, qa_receipt_sha = read_json_snapshot(qa_receipt_path)
        if qa_receipt != qa:
            raise RuntimeError(f"QA manifest row differs from receipt: {clip_id}")
        flags = qa.get("review_flags")
        if not isinstance(flags, list) or any(not isinstance(flag, str) for flag in flags):
            raise RuntimeError(f"QA review flags are invalid: {clip_id}")
        decision = row.get("decision")
        expected_decision = resolve_decision(
            clip_id, flags, qa_receipt_sha, explicit.get(clip_id)
        )
        if decision != expected_decision or row.get("review_flags") != flags:
            raise RuntimeError(f"review decision differs from its source evidence: {clip_id}")
        expected_status = "accepted" if decision["decision"] == "accept" else "rejected"
        if row.get("status") != expected_status:
            raise RuntimeError(f"decision/status mismatch: {row.get('clip_id')}")
        for eye in ("left", "right"):
            declared = canonical.get("outputs", {}).get(eye, {})
            role = portable_role(declared.get("pair_path"), f"{clip_id}.{eye}")
            expected_role = (
                Path("artifacts")
                / "canonical_832x480_16fps_81f"
                / "pairs"
                / clip_id
                / f"{eye}.mp4"
            ).as_posix()
            if role != expected_role:
                raise RuntimeError(
                    f"canonical {eye} role differs from contract: {clip_id}"
                )
            media = workspace / role
            require_safe_output_path(media, workspace, f"reviewed canonical {eye} input")
            if media.is_symlink() or not media.is_file():
                raise RuntimeError(
                    f"reviewed canonical {eye} input is missing: {clip_id}"
                )
            if (
                declared.get("size") != media.stat().st_size
                or declared.get("sha256") != sha256_file(media)
                or qa.get("canonical_inputs", {}).get(eye, {}).get("size")
                != media.stat().st_size
                or qa.get("canonical_inputs", {}).get(eye, {}).get("sha256")
                != sha256_file(media)
            ):
                raise RuntimeError(
                    f"canonical/QA {eye}-eye identity mismatch: {clip_id}"
                )
    for row in accepted:
        resolution = resolution_by_id[row["clip_id"]]
        if row.get("review_resolution_sha256") != canonical_json_sha256(resolution):
            raise RuntimeError(f"accepted row is not bound to its resolution: {row['clip_id']}")
        if row.get("status") != "accepted" or row.get("physical_contract") != PHYSICAL_CONTRACT:
            raise RuntimeError(f"accepted row contract mismatch: {row['clip_id']}")
        candidate = candidate_by_id[row["clip_id"]]
        if (
            row.get("video_id") != candidate.get("video_id")
            or row.get("pipeline_release") != bundle["pipeline_release"]
            or row.get("release_id") != release_id
            or row.get("shard_id") != shard_id
            or row.get("canonical_manifest_sha256") != canonical_sha
            or row.get("qa_manifest_sha256") != qa_sha
        ):
            raise RuntimeError(f"accepted row identity mismatch: {row['clip_id']}")
        if row.get("candidate_manifest_sha256") != candidate_sha:
            raise RuntimeError(f"accepted row candidate binding mismatch: {row['clip_id']}")
        for eye in ("left", "right"):
            declared = row.get(f"canonical_{eye}")
            if not isinstance(declared, dict) or set(declared) != {
                "role",
                "size",
                "sha256",
            }:
                raise RuntimeError(
                    f"accepted row has invalid {eye} identity: {row['clip_id']}"
                )
            role = portable_role(
                declared["role"], f"{row['clip_id']}.canonical_{eye}.role"
            )
            expected_role = (
                Path("artifacts")
                / "canonical_832x480_16fps_81f"
                / "pairs"
                / row["clip_id"]
                / f"{eye}.mp4"
            ).as_posix()
            if role != expected_role:
                raise RuntimeError(
                    f"accepted canonical {eye} role mismatch: {row['clip_id']}"
                )
            media = workspace / role
            require_safe_output_path(media, workspace, f"reviewed canonical {eye} input")
            if media.is_symlink() or not media.is_file():
                raise RuntimeError(
                    f"reviewed canonical {eye} input is missing: {row['clip_id']}"
                )
            if (
                declared["size"] != media.stat().st_size
                or declared["sha256"] != sha256_file(media)
            ):
                raise RuntimeError(
                    f"reviewed canonical {eye} input changed: {row['clip_id']}"
                )
    rejected_count = expected - len(accepted)
    summary_expected = {
        "schema_version": 1,
        "stage": "qa_reviewed",
        "status": "resolved",
        "pipeline_release": bundle["pipeline_release"],
        "release_id": release_id,
        "shard_id": shard_id,
        "selected_count": expected,
        "reviewed_count": expected,
        "accepted_count": len(accepted),
        "rejected_count": rejected_count,
        "unresolved_count": 0,
        "physical_contract": PHYSICAL_CONTRACT,
        "candidate_manifest_sha256": candidate_sha,
        "canonical_manifest_sha256": canonical_sha,
        "qa_manifest_sha256": qa_sha,
        "qa_summary_sha256": qa_summary_sha,
        "decisions_manifest_sha256": decisions_sha,
        "resolution_manifest_sha256": resolution_sha,
        "accepted_manifest_sha256": accepted_sha,
        "pipeline_contract_sha256": bundle["contract_sha256"],
        "official_sources_lock_sha256": bundle["official_lock_sha256"],
        "release_plan_sha256": plan_identity["release_plan_sha256"],
        "shard_manifest_sha256": plan_identity["shard_manifest_sha256"],
        "acceptance_profile": plan_identity["acceptance_profile"],
    }
    for field, value in summary_expected.items():
        if summary.get(field) != value:
            raise RuntimeError(f"review summary mismatch for {field}")
    result = {
        "schema_version": 1,
        "stage": "qa_reviewed",
        # This gate proves that every selected item has a complete, immutable
        # review resolution and that the accepted manifest is exactly the
        # accepted, order-preserving subset.  A human rejection is a valid QA
        # outcome, not a broken gate; downstream stages consume only that
        # accepted subset.  Missing/unresolved decisions already fail above.
        "status": "pass",
        "pipeline_release": bundle["pipeline_release"],
        "release_id": release_id,
        "shard_id": shard_id,
        "selected_count": expected,
        "reviewed_count": expected,
        "accepted_count": len(accepted),
        "rejected_count": rejected_count,
        "unresolved_count": 0,
        "physical_contract": PHYSICAL_CONTRACT,
        "candidate_manifest_sha256": candidate_sha,
        "canonical_manifest_sha256": canonical_sha,
        "qa_manifest_sha256": qa_sha,
        "qa_summary_sha256": qa_summary_sha,
        "decisions_manifest_sha256": decisions_sha,
        "accepted_manifest_sha256": accepted_sha,
        "resolution_manifest_sha256": resolution_sha,
        "review_summary_sha256": sha256_file(args.review_root / "review_summary.json"),
        "pipeline_contract_sha256": bundle["contract_sha256"],
        "official_sources_lock_sha256": bundle["official_lock_sha256"],
        "release_plan_sha256": plan_identity["release_plan_sha256"],
        "shard_manifest_sha256": plan_identity["shard_manifest_sha256"],
        "acceptance_profile": plan_identity["acceptance_profile"],
        "safety": {
            "delete_attempted": False,
            "move_attempted": False,
            "cloud_transfer_attempted": False,
            "overwrite_allowed": False,
        },
    }
    output = args.review_root / "reviewed_acceptance_gate.json"
    atomic_publish_json(output, result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--release-plan", type=Path, required=True)
    parser.add_argument("--canonical-manifest", type=Path, required=True)
    parser.add_argument("--qa-manifest", type=Path, required=True)
    parser.add_argument("--qa-summary", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--review-root", type=Path, required=True)
    parser.add_argument("--release-id", required=True)
    parser.add_argument("--shard-id", required=True)
    parser.add_argument("--expected-clips", type=int, default=0)
    parser.add_argument("--pipeline-contract", type=Path, required=True)
    parser.add_argument(
        "--official-sources-lock", type=Path, default=DEFAULT_OFFICIAL_SOURCES_LOCK
    )
    args = parser.parse_args(argv)
    result = check(args)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
