#!/usr/bin/env python3
"""Resolve technical QA flags into an immutable reviewed acceptance ledger."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

from contract_utils import (
    assert_run_workspace,
    atomic_publish_json,
    atomic_publish_text,
    is_within,
    load_pipeline_bundle,
    read_json_snapshot,
    read_jsonl_snapshot,
    require_safe_output_path,
    sha256_file,
    validate_identifier,
    validate_release_plan,
    verify_workspace_identity,
)


MODULE_ROOT = Path(__file__).resolve().parent
DEFAULT_OFFICIAL_SOURCES_LOCK = MODULE_ROOT / "config" / "official_sources.lock.json"
PHYSICAL_CONTRACT = {
    "input_eye": "left",
    "width": 832,
    "height": 480,
    "fps": 16,
    "frames": 81,
}


def canonical_json_sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    atomic_publish_text(
        path,
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
    )


def portable_role(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"missing portable role for {field}")
    role = PurePosixPath(value)
    if role.is_absolute() or ".." in role.parts or "\\" in value:
        raise RuntimeError(f"unsafe portable role for {field}: {value!r}")
    return role.as_posix()


def identity(path: Path, role: str) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"{role} is missing or symlinked: {path}")
    return {"role": role, "size": path.stat().st_size, "sha256": sha256_file(path)}


def validate_decisions(
    rows: list[dict[str, Any]], candidate_ids: set[str]
) -> dict[str, dict[str, Any]]:
    decisions: dict[str, dict[str, Any]] = {}
    allowed = {"clip_id", "decision", "reviewer_id", "rationale", "qa_receipt_sha256"}
    for index, row in enumerate(rows):
        if set(row) != allowed:
            raise RuntimeError(f"decision[{index}] fields differ from the frozen schema")
        clip_id = validate_identifier(row.get("clip_id"), f"decision[{index}].clip_id")
        if clip_id not in candidate_ids or clip_id in decisions:
            raise RuntimeError(f"decision clip is unknown or duplicated: {clip_id}")
        decision = row.get("decision")
        if decision not in {"accept", "reject"}:
            raise RuntimeError(f"invalid decision for {clip_id}: {decision!r}")
        reviewer_id = validate_identifier(
            row.get("reviewer_id"), f"decision[{index}].reviewer_id"
        )
        rationale = row.get("rationale")
        if not isinstance(rationale, str) or not rationale.strip() or len(rationale) > 4000:
            raise RuntimeError(f"decision rationale is missing/too long: {clip_id}")
        receipt_sha = row.get("qa_receipt_sha256")
        if not isinstance(receipt_sha, str) or len(receipt_sha) != 64:
            raise RuntimeError(f"decision QA receipt hash is invalid: {clip_id}")
        decisions[clip_id] = {
            "decision": decision,
            "reviewer_id": reviewer_id,
            "rationale": rationale.strip(),
            "qa_receipt_sha256": receipt_sha,
        }
    return decisions


def resolve_decision(
    clip_id: str,
    review_flags: list[str],
    qa_receipt_sha256: str,
    explicit: dict[str, Any] | None,
) -> dict[str, Any]:
    if explicit is None:
        if review_flags:
            raise RuntimeError(f"flagged QA item has no explicit review decision: {clip_id}")
        return {
            "decision": "accept",
            "resolution_mode": "automatic_technical_pass",
            "reviewer_id": None,
            "rationale": "no technical QA review flags",
            "qa_receipt_sha256": qa_receipt_sha256,
        }
    if explicit["qa_receipt_sha256"] != qa_receipt_sha256:
        raise RuntimeError(f"decision is bound to a different QA receipt: {clip_id}")
    return {**explicit, "resolution_mode": "explicit_human_review"}


def build(args: argparse.Namespace) -> dict[str, Any]:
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
    expected_workspace_identity = {
        "schema_version": 1,
        "pipeline_release": bundle["pipeline_release"],
        "release_id": release_id,
        "shard_id": shard_id,
        "pipeline_contract_sha256": bundle["contract_sha256"],
        "official_sources_lock_sha256": bundle["official_lock_sha256"],
        **plan_identity,
    }
    verify_workspace_identity(workspace, expected_workspace_identity)
    output_dir = assert_run_workspace(args.output_dir, bundle["protected_roots"])
    if output_dir.exists() or output_dir.is_symlink():
        raise RuntimeError(f"review output must be a fresh path: {output_dir}")
    if is_within(output_dir, workspace) or is_within(workspace, output_dir):
        raise RuntimeError("review output and payload workspace must be disjoint")

    for label, path in (
        ("candidate manifest", args.candidates),
        ("canonical manifest", args.canonical_manifest),
        ("QA manifest", args.qa_manifest),
        ("QA summary", args.qa_summary),
        ("review decisions", args.decisions),
        ("release plan", args.release_plan),
    ):
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"{label} is missing or symlinked: {path}")

    candidates, candidate_sha = read_jsonl_snapshot(args.candidates)
    canonical_rows, canonical_sha = read_jsonl_snapshot(args.canonical_manifest)
    qa_rows, qa_sha = read_jsonl_snapshot(args.qa_manifest)
    qa_summary, qa_summary_sha = read_json_snapshot(args.qa_summary)
    decision_rows, decisions_sha = read_jsonl_snapshot(args.decisions)
    expected = args.expected_clips or len(candidates)
    if expected <= 0 or len(candidates) != expected:
        raise RuntimeError("candidate count differs from expected review scope")
    candidate_ids = [
        validate_identifier(row.get("clip_id"), f"candidate[{index}].clip_id")
        for index, row in enumerate(candidates)
    ]
    if len(set(candidate_ids)) != expected:
        raise RuntimeError("candidate clip IDs are duplicated")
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
    accepted: list[dict[str, Any]] = []
    resolutions: list[dict[str, Any]] = []
    used_explicit: set[str] = set()
    for candidate in candidates:
        clip_id = candidate["clip_id"]
        video_id = validate_identifier(candidate.get("video_id"), f"{clip_id}.video_id")
        qa = qa_by_id[clip_id]
        if qa.get("status") != "hard_pass" or qa.get("video_id") != video_id:
            raise RuntimeError(f"QA record identity/status mismatch: {clip_id}")
        qa_receipt_path = workspace / "receipts" / "strict_qa_81f" / f"{clip_id}.json"
        require_safe_output_path(qa_receipt_path, workspace, "QA receipt")
        qa_receipt = identity(qa_receipt_path, f"qa_receipt_{clip_id}")
        receipt_payload, _ = read_json_snapshot(qa_receipt_path)
        if receipt_payload != qa:
            raise RuntimeError(f"QA manifest row differs from receipt: {clip_id}")
        flags = qa.get("review_flags")
        if not isinstance(flags, list) or any(not isinstance(flag, str) for flag in flags):
            raise RuntimeError(f"QA review flags are invalid: {clip_id}")
        decision = resolve_decision(clip_id, flags, qa_receipt["sha256"], explicit.get(clip_id))
        if clip_id in explicit:
            used_explicit.add(clip_id)
        canonical = canonical_by_id[clip_id]
        if canonical.get("video_id") != video_id or canonical.get("status") != "canonicalized":
            raise RuntimeError(f"canonical record identity/status mismatch: {clip_id}")
        canonical_pair: dict[str, dict[str, Any]] = {}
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
            media_path = workspace / role
            require_safe_output_path(media_path, workspace, f"canonical {eye} video")
            media = identity(media_path, role)
            if (
                declared.get("size") != media["size"]
                or declared.get("sha256") != media["sha256"]
                or qa.get("canonical_inputs", {}).get(eye, {}).get("size")
                != media["size"]
                or qa.get("canonical_inputs", {}).get(eye, {}).get("sha256")
                != media["sha256"]
            ):
                raise RuntimeError(
                    f"canonical/QA {eye}-eye identity mismatch: {clip_id}"
                )
            canonical_pair[eye] = media
        resolution = {
            "schema_version": 1,
            "pipeline_release": bundle["pipeline_release"],
            "release_id": release_id,
            "shard_id": shard_id,
            "clip_id": clip_id,
            "video_id": video_id,
            "status": "accepted" if decision["decision"] == "accept" else "rejected",
            "review_flags": flags,
            "decision": decision,
            "candidate_manifest_sha256": candidate_sha,
            "canonical_manifest_sha256": canonical_sha,
            "qa_manifest_sha256": qa_sha,
        }
        resolutions.append(resolution)
        if decision["decision"] == "accept":
            accepted.append(
                {
                    "schema_version": 1,
                    "pipeline_release": bundle["pipeline_release"],
                    "release_id": release_id,
                    "shard_id": shard_id,
                    "clip_id": clip_id,
                    "video_id": video_id,
                    "status": "accepted",
                    "physical_contract": PHYSICAL_CONTRACT,
                    "candidate_manifest_sha256": candidate_sha,
                    "canonical_manifest_sha256": canonical_sha,
                    "qa_manifest_sha256": qa_sha,
                    "review_resolution_sha256": canonical_json_sha256(resolution),
                    "canonical_left": canonical_pair["left"],
                    "canonical_right": canonical_pair["right"],
                }
            )
    if used_explicit != set(explicit):
        raise RuntimeError("one or more explicit decisions were not consumed")

    output_dir.mkdir(parents=True, exist_ok=False)
    resolution_path = output_dir / "review_resolution_manifest.jsonl"
    accepted_path = output_dir / "reviewed_accepted_manifest.jsonl"
    write_jsonl(resolution_path, resolutions)
    write_jsonl(accepted_path, accepted)
    rejected_count = len(resolutions) - len(accepted)
    summary = {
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
        "resolution_manifest_sha256": sha256_file(resolution_path),
        "accepted_manifest_sha256": sha256_file(accepted_path),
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
    atomic_publish_json(output_dir / "review_summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--canonical-manifest", type=Path, required=True)
    parser.add_argument("--qa-manifest", type=Path, required=True)
    parser.add_argument("--qa-summary", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--release-plan", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--release-id", required=True)
    parser.add_argument("--shard-id", required=True)
    parser.add_argument("--expected-clips", type=int, default=0)
    parser.add_argument("--pipeline-contract", type=Path, required=True)
    parser.add_argument(
        "--official-sources-lock", type=Path, default=DEFAULT_OFFICIAL_SOURCES_LOCK
    )
    args = parser.parse_args(argv)
    result = build(args)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
