#!/usr/bin/env python3
"""Create a scale-neutral, immutable downstream evidence chain.

The command is deliberately a metadata controller, not a payload runner.  It
does not execute stage commands and has no delete, move, upload, overwrite, or
retry-in-place operation.  Canonicalization, QA, and captioning reuse one shard
payload workspace with the standard runner identity; cache uses a distinct,
immutable generation workspace.  Passing gate JSON and artifacts are sealed
exactly once, while failed payload workspaces remain preserved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any

from contract_utils import (
    assert_run_workspace,
    atomic_publish_json,
    bind_workspace_identity,
    is_within,
    load_pipeline_bundle,
    read_json_snapshot,
    read_jsonl_snapshot,
    reject_existing_symlink_ancestry,
    require_contained,
    semantic_rectification_manifest_sha256,
    sha256_file,
    validate_identifier,
    validate_release_plan,
    verify_workspace_identity,
)


MODULE_ROOT = Path(__file__).resolve().parent
DEFAULT_OFFICIAL_SOURCES_LOCK = MODULE_ROOT / "config" / "official_sources.lock.json"
RECTIFIER_COMPARE10_SELECTION = MODULE_ROOT / "config" / "rectifier_compare10_selection.json"
RECTIFIER_COMPARE10_SELECTION_SHA256 = (
    "2433f62072b9c443f13056adf5c814df648c4c935e1eb94e1d3373ff41e3bfd6"
)
STAGE_ORDER = (
    "rectification",
    "canonical_81f",
    "canonical_compare",
    "qa_reviewed",
    "caption",
    "cache",
)
CONTROLLER_PROFILE_ID = "rectifier_compare10"
CONTROLLER_EXPECTED_CLIPS = 10
PHYSICAL_CONTRACT = {"width": 832, "height": 480, "fps": 16, "frames": 81}
STAGE_GATE_ROLES = {
    "rectification": "rectification_gate_evidence",
    "canonical_81f": "candidate_canonical_gate_evidence",
    "canonical_compare": "canonical_comparison_report",
    "qa_reviewed": "qa_review_gate_evidence",
    "caption": "caption_gate_evidence",
    "cache": "cache_gate_evidence",
}
STAGE_ARTIFACT_ROLES = {
    "rectification": {
        "rectification_manifest",
        "rectification_adapter_summary",
        "rectification_gate_evidence",
    },
    "canonical_81f": {
        "reference_canonical_manifest",
        "reference_canonical_summary",
        "reference_canonical_gate_evidence",
        "candidate_canonical_manifest",
        "candidate_canonical_summary",
        "candidate_canonical_gate_evidence",
    },
    "canonical_compare": {"canonical_comparison_report"},
    "qa_reviewed": {
        "qa_manifest",
        "qa_summary",
        "review_decisions_manifest",
        "review_resolution_manifest",
        "reviewed_accepted_manifest",
        "review_summary",
        "qa_review_gate_evidence",
    },
    "caption": {
        "caption_manifest",
        "caption_audit_manifest",
        "caption_summary",
        "caption_gate_evidence",
    },
    "cache": {"cache_receipt", "cache_gate_evidence"},
}
PROFILE_KEYS = {
    "schema_version",
    "profile_id",
    "pipeline_release",
    "release_id",
    "shard_id",
    "expected_clips",
    "stage_order",
    "safety",
}
PROFILE_SAFETY = {
    "cleanup_mode": "disabled",
    "cloud_transfer_mode": "disabled",
    "overwrite_mode": "disabled",
}
ENVELOPE_SAFETY = {
    "delete_attempted": False,
    "move_attempted": False,
    "cloud_transfer_attempted": False,
    "overwrite_allowed": False,
}


def existing_file(path: Path, label: str) -> Path:
    reject_existing_symlink_ancestry(path.parent, label)
    if path.is_symlink():
        raise RuntimeError(f"{label} may not be a symlink: {path}")
    resolved = path.resolve(strict=True)
    if not resolved.is_file():
        raise RuntimeError(f"{label} must be a regular file: {path}")
    return resolved


def file_identity(path: Path, role: str) -> dict[str, Any]:
    resolved = existing_file(path, role)
    before = resolved.stat()
    digest = sha256_file(resolved)
    after = resolved.stat()
    fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns")
    if any(getattr(before, field) != getattr(after, field) for field in fields):
        raise RuntimeError(f"{role} changed while hashing: {resolved}")
    return {
        "role": role,
        "size": int(after.st_size),
        "sha256": digest,
    }


def local_locator(path: Path, role: str) -> dict[str, str]:
    """Return a machine-local locator kept outside all sealed evidence."""

    return {"role": role, "path": str(existing_file(path, role))}


def relative_identity(path: Path, root: Path, role: str) -> dict[str, Any]:
    resolved = existing_file(path, role)
    require_contained(resolved, root, role)
    return {
        **file_identity(resolved, role),
        "path": resolved.relative_to(root).as_posix(),
    }


def identity_core(identity: dict[str, Any]) -> dict[str, Any]:
    return {"size": int(identity["size"]), "sha256": str(identity["sha256"])}


def contains_absolute_path(payload: Any) -> bool:
    if isinstance(payload, dict):
        return any(
            contains_absolute_path(key) or contains_absolute_path(value)
            for key, value in payload.items()
        )
    if isinstance(payload, list):
        return any(contains_absolute_path(value) for value in payload)
    if isinstance(payload, str):
        return PurePosixPath(payload).is_absolute() or PureWindowsPath(
            payload
        ).is_absolute()
    return False


def require_identity(live: dict[str, Any], declared: Any, label: str) -> None:
    if not isinstance(declared, dict) or identity_core(live) != identity_core(declared):
        raise RuntimeError(f"{label} immutable identity mismatch")


def load_json(path: Path, role: str) -> tuple[dict[str, Any], dict[str, Any]]:
    resolved = existing_file(path, role)
    payload, _ = read_json_snapshot(resolved)
    return payload, file_identity(resolved, role)


def validate_profile(payload: dict[str, Any], pipeline_release: str) -> dict[str, Any]:
    if set(payload) != PROFILE_KEYS:
        missing = sorted(PROFILE_KEYS - set(payload))
        extra = sorted(set(payload) - PROFILE_KEYS)
        raise RuntimeError(f"profile fields differ from schema; missing={missing}, extra={extra}")
    if payload.get("schema_version") != 1:
        raise RuntimeError("profile schema_version must be 1")
    if payload.get("pipeline_release") != pipeline_release:
        raise RuntimeError("profile pipeline release differs from the frozen contract")
    validate_identifier(payload.get("profile_id"), "profile.profile_id")
    validate_identifier(payload.get("release_id"), "profile.release_id")
    validate_identifier(payload.get("shard_id"), "profile.shard_id")
    expected = payload.get("expected_clips")
    if isinstance(expected, bool) or not isinstance(expected, int) or expected <= 0:
        raise RuntimeError("profile.expected_clips must be a positive integer")
    if payload.get("stage_order") != list(STAGE_ORDER):
        raise RuntimeError("profile stage_order is not the frozen downstream order")
    if payload.get("safety") != PROFILE_SAFETY:
        raise RuntimeError("profile must keep cleanup, cloud transfer, and overwrite disabled")
    return payload


def validate_controller_profile(profile: dict[str, Any]) -> None:
    """Keep this evidence controller scoped to the proven fixed-10 workflow."""

    if profile.get("profile_id") != CONTROLLER_PROFILE_ID:
        raise RuntimeError(
            "downstream evidence controller currently accepts only "
            f"acceptance_profile={CONTROLLER_PROFILE_ID}"
        )
    if profile.get("expected_clips") != CONTROLLER_EXPECTED_CLIPS:
        raise RuntimeError(
            "rectifier_compare10 controller scope must contain exactly 10 clips"
        )


def validate_controller_cohort(
    profile: dict[str, Any], bundle: dict[str, Any]
) -> dict[str, Any]:
    """Bind the contract-validated cohort to its immutable selection document."""

    validate_controller_profile(profile)
    selection, digest = read_json_snapshot(
        existing_file(RECTIFIER_COMPARE10_SELECTION, "rectifier_compare10_selection")
    )
    if digest != RECTIFIER_COMPARE10_SELECTION_SHA256:
        raise RuntimeError("rectifier_compare10 frozen selection file hash differs")
    clips = selection.get("clips")
    if selection.get("schema_version") != 1 or not isinstance(clips, list):
        raise RuntimeError("rectifier_compare10 frozen selection schema differs")
    raw_profile = bundle["contract"].get("acceptance_profiles", {}).get(
        CONTROLLER_PROFILE_ID, {}
    )
    if raw_profile.get("fixed_selection_sha256") != digest:
        raise RuntimeError("pipeline contract and fixed selection document hashes differ")
    documented = [(row.get("clip_id"), row.get("video_id")) for row in clips]
    contracted = list(
        zip(
            raw_profile.get("fixed_selection_clip_ids", []),
            raw_profile.get("fixed_selection_video_ids", []),
            strict=True,
        )
    )
    if documented != contracted:
        raise RuntimeError("pipeline contract and fixed selection document order differ")
    return file_identity(RECTIFIER_COMPARE10_SELECTION, "rectifier_compare10_selection")


def validate_candidates(path: Path, expected_clips: int) -> tuple[list[dict[str, Any]], str]:
    resolved = existing_file(path, "candidate manifest")
    rows, digest = read_jsonl_snapshot(resolved)
    if len(rows) != expected_clips:
        raise RuntimeError(
            f"candidate count {len(rows)} differs from profile expected_clips={expected_clips}"
        )
    clips: set[str] = set()
    for index, row in enumerate(rows):
        clip_id = validate_identifier(row.get("clip_id"), f"candidate[{index}].clip_id")
        validate_identifier(row.get("video_id"), f"candidate[{index}].video_id")
        if clip_id in clips:
            raise RuntimeError(f"duplicate candidate clip_id: {clip_id}")
        clips.add(clip_id)
    return rows, digest


def validate_profile_plan_scope(
    profile: dict[str, Any],
    release_plan_path: Path,
    plan_binding: dict[str, Any],
) -> None:
    plan, _ = read_json_snapshot(existing_file(release_plan_path, "release_plan"))
    if profile["profile_id"] != plan_binding.get("acceptance_profile"):
        raise RuntimeError(
            "execution profile_id differs from release plan acceptance_profile"
        )
    matches = [
        item
        for item in plan.get("shards", [])
        if isinstance(item, dict) and item.get("shard_id") == profile["shard_id"]
    ]
    if len(matches) != 1:
        raise RuntimeError("release plan does not contain exactly one selected shard")
    if matches[0].get("clip_count") != profile["expected_clips"]:
        raise RuntimeError(
            "execution expected_clips differs from selected release-plan shard clip_count"
        )


def validate_upstream_envelope(payload: dict[str, Any]) -> str:
    if payload.get("schema_version") != 1 or payload.get("status") != "pass":
        raise RuntimeError("upstream rectifier envelope is not a passing schema-v1 envelope")
    if payload.get("authority") != "sole_promotion_authority":
        raise RuntimeError("upstream rectifier envelope is not the review authority")
    if payload.get("promotion_authorized") is not False:
        raise RuntimeError("upstream rectifier envelope unexpectedly authorizes promotion")
    return validate_identifier(payload.get("run_id"), "upstream.run_id")


def require_disjoint_workspace(workspace: Path, input_roots: list[Path]) -> None:
    for root in input_roots:
        resolved = root.resolve(strict=True)
        if is_within(workspace, resolved) or is_within(resolved, workspace):
            raise RuntimeError(f"evidence workspace overlaps immutable input root: {resolved}")


def embedded_identity(payload: dict[str, Any], role: str) -> dict[str, Any]:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return {
        "role": role,
        "size": len(encoded),
        "sha256": hashlib.sha256(encoded).hexdigest(),
    }


def derive_execution_profile(
    release_plan_path: Path,
    candidates_path: Path,
    bundle: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], str, dict[str, Any]]:
    """Derive the only valid execution profile from the sealed release plan."""

    release_plan, _ = load_json(release_plan_path, "release_plan")
    candidate_rows, candidate_sha256 = read_jsonl_snapshot(
        existing_file(candidates_path, "candidate manifest")
    )
    shards = release_plan.get("shards")
    if not isinstance(shards, list):
        raise RuntimeError("release plan has no shard list")
    matches = [
        shard
        for shard in shards
        if isinstance(shard, dict)
        and shard.get("manifest_sha256") == candidate_sha256
        and shard.get("clip_count") == len(candidate_rows)
    ]
    if len(matches) != 1:
        raise RuntimeError(
            "candidate manifest must match exactly one release-plan shard identity"
        )
    shard = matches[0]
    profile = validate_profile(
        {
            "schema_version": 1,
            "profile_id": release_plan.get("acceptance_profile"),
            "pipeline_release": release_plan.get("pipeline_release"),
            "release_id": release_plan.get("release_id"),
            "shard_id": shard.get("shard_id"),
            "expected_clips": shard.get("clip_count"),
            "stage_order": list(STAGE_ORDER),
            "safety": dict(PROFILE_SAFETY),
        },
        bundle["pipeline_release"],
    )
    validate_candidates(candidates_path, profile["expected_clips"])
    plan_binding = validate_release_plan(
        release_plan_path,
        candidates_path,
        bundle["pipeline_release"],
        profile["release_id"],
        profile["shard_id"],
        bundle["contract_sha256"],
        bundle["official_lock_sha256"],
        bundle["contract"],
    )
    if candidate_sha256 != plan_binding["shard_manifest_sha256"]:
        raise RuntimeError("candidate manifest differs from release-plan shard binding")
    validate_profile_plan_scope(profile, release_plan_path, plan_binding)
    return (
        profile,
        embedded_identity(profile, "derived_execution_profile"),
        candidate_sha256,
        plan_binding,
    )


def init_evidence(args: argparse.Namespace) -> dict[str, Any]:
    bundle = load_pipeline_bundle(args.pipeline_contract, args.official_sources_lock)
    profile, profile_identity, candidate_sha256, plan_binding = derive_execution_profile(
        args.release_plan, args.candidates, bundle
    )
    selection_identity = validate_controller_cohort(profile, bundle)
    upstream, upstream_identity = load_json(args.upstream_envelope, "upstream_rectifier_envelope")
    upstream_run_id = validate_upstream_envelope(upstream)
    candidates_identity = file_identity(args.candidates, "candidate_manifest")
    release_plan_identity = file_identity(args.release_plan, "release_plan")
    contract_identity = file_identity(args.pipeline_contract, "pipeline_contract")
    lock_identity = file_identity(args.official_sources_lock, "official_sources_lock")

    workspace = assert_run_workspace(args.evidence_root, bundle["protected_roots"])
    if workspace.exists() or workspace.is_symlink():
        raise RuntimeError(f"evidence root must be a fresh path: {workspace}")
    require_disjoint_workspace(
        workspace,
        [
            args.release_plan.resolve(strict=True).parent,
            args.candidates.resolve(strict=True).parent,
            args.upstream_envelope.resolve(strict=True).parent,
        ],
    )
    workspace_identity = {
        "schema_version": 1,
        "kind": "stereo4d_downstream_evidence_workspace",
        "profile_id": profile["profile_id"],
        "pipeline_release": bundle["pipeline_release"],
        "release_id": profile["release_id"],
        "shard_id": profile["shard_id"],
        "expected_clips": profile["expected_clips"],
        "profile_sha256": profile_identity["sha256"],
        "candidate_manifest_sha256": candidate_sha256,
        "release_plan_sha256": plan_binding["release_plan_sha256"],
        "upstream_envelope_sha256": upstream_identity["sha256"],
        "pipeline_contract_sha256": bundle["contract_sha256"],
        "official_sources_lock_sha256": bundle["official_lock_sha256"],
        "rectifier_compare10_selection_sha256": selection_identity["sha256"],
    }
    bind_workspace_identity(workspace, workspace_identity)
    locator = {
        "schema_version": 1,
        "status": "local_only_non_publish",
        "warning": "contains machine-local absolute paths; exclude from archived evidence",
        "inputs": {
            "candidate_manifest": local_locator(
                args.candidates, "candidate_manifest"
            ),
            "release_plan": local_locator(args.release_plan, "release_plan"),
            "upstream_envelope": local_locator(
                args.upstream_envelope, "upstream_envelope"
            ),
            "pipeline_contract": local_locator(
                args.pipeline_contract, "pipeline_contract"
            ),
            "official_sources_lock": local_locator(
                args.official_sources_lock, "official_sources_lock"
            ),
            "rectifier_compare10_selection": local_locator(
                RECTIFIER_COMPARE10_SELECTION, "rectifier_compare10_selection"
            ),
        },
    }
    locator_path = workspace / "local_locators.nonpublish.json"
    atomic_publish_json(locator_path, locator)
    plan = {
        "schema_version": 1,
        "status": "initialized",
        "authority": "downstream_evidence_controller",
        "profile": profile,
        "upstream_run_id": upstream_run_id,
        "workspace_identity": workspace_identity,
        "inputs": {
            "profile": profile_identity,
            "candidate_manifest": candidates_identity,
            "release_plan": release_plan_identity,
            "upstream_envelope": upstream_identity,
            "pipeline_contract": contract_identity,
            "official_sources_lock": lock_identity,
            "rectifier_compare10_selection": selection_identity,
        },
        "local_locator": file_identity(locator_path, "local_nonpublish_locator"),
        "release_plan_binding": plan_binding,
        "stage_order": list(STAGE_ORDER),
        "payload_workspace_policy": {
            "canonical_compare_qa_caption": "one shared shard workspace",
            "rectification": "may record external adapter evidence",
            "cache": "separate immutable generation workspace",
        },
        "safety": {
            "payload_execution": "external_only",
            "cleanup_mode": "disabled",
            "cloud_transfer_mode": "disabled",
            "overwrite_mode": "disabled",
            "retry_in_place": "disabled",
        },
    }
    initial_payload = getattr(args, "payload_workspace", None)
    if initial_payload is not None:
        payload, payload_identity, marker_identity = validate_or_bind_payload_workspace(
            payload_workspace=initial_payload,
            evidence_workspace=workspace,
            plan=plan,
            bundle=bundle,
            stage="canonical_81f",
            mode="shared_shard",
            generation_id=None,
        )
        initial_payload_locator = {
            "schema_version": 1,
            "status": "local_only_non_publish",
            "payload_workspace": str(payload),
            "payload_workspace_mode": "shared_shard",
        }
        atomic_publish_json(
            workspace / "local_locators" / "initial_payload.nonpublish.json",
            initial_payload_locator,
        )
        plan["initial_shared_payload_workspace"] = {
            "mode": "shared_shard",
            "identity": payload_identity,
            "identity_evidence": marker_identity,
        }
    if contains_absolute_path(plan):
        raise RuntimeError("sealed orchestration plan contains an absolute machine path")
    atomic_publish_json(workspace / "orchestration_plan.json", plan)
    return plan


def load_live_plan(evidence_root: Path) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    workspace = evidence_root.resolve(strict=True)
    if evidence_root.is_symlink() or not workspace.is_dir():
        raise RuntimeError("evidence root must be a non-symlink directory")
    plan, _ = load_json(workspace / "orchestration_plan.json", "orchestration_plan")
    if (
        plan.get("schema_version") != 1
        or plan.get("status") != "initialized"
        or plan.get("authority") != "downstream_evidence_controller"
        or plan.get("stage_order") != list(STAGE_ORDER)
    ):
        raise RuntimeError("orchestration plan schema, status, authority, or stage order differs")
    profile = plan.get("profile")
    if not isinstance(profile, dict):
        raise RuntimeError("orchestration plan has no embedded profile")
    inputs = plan.get("inputs")
    if not isinstance(inputs, dict):
        raise RuntimeError("orchestration plan has no immutable inputs")
    locator_path = workspace / "local_locators.nonpublish.json"
    locator, locator_identity = load_json(locator_path, "local_nonpublish_locator")
    require_identity(locator_identity, plan.get("local_locator"), "local locator")
    if (
        locator.get("schema_version") != 1
        or locator.get("status") != "local_only_non_publish"
        or not isinstance(locator.get("inputs"), dict)
    ):
        raise RuntimeError("local non-publish locator schema/status mismatch")
    locators = locator["inputs"]
    contract_declared = inputs.get("pipeline_contract")
    lock_declared = inputs.get("official_sources_lock")
    if not isinstance(contract_declared, dict) or not isinstance(lock_declared, dict):
        raise RuntimeError("orchestration plan has no contract/lock identities")
    contract_path = Path(str(locators.get("pipeline_contract", {}).get("path", "")))
    lock_path = Path(str(locators.get("official_sources_lock", {}).get("path", "")))
    contract_live = file_identity(contract_path, "pipeline_contract")
    lock_live = file_identity(lock_path, "official_sources_lock")
    require_identity(contract_live, contract_declared, "pipeline contract")
    require_identity(lock_live, lock_declared, "official sources lock")
    bundle = load_pipeline_bundle(contract_path, lock_path)
    validate_profile(profile, bundle["pipeline_release"])
    validate_controller_profile(profile)
    if (
        bundle["contract_sha256"] != contract_live["sha256"]
        or bundle["official_lock_sha256"] != lock_live["sha256"]
    ):
        raise RuntimeError("live bundle hashes differ from immutable input identities")
    declared_profile = inputs.get("profile")
    live_profile = embedded_identity(profile, "derived_execution_profile")
    require_identity(live_profile, declared_profile, "derived execution profile")
    for role in (
        "candidate_manifest",
        "release_plan",
        "upstream_envelope",
        "rectifier_compare10_selection",
    ):
        declared = inputs.get(role)
        if not isinstance(declared, dict):
            raise RuntimeError(f"orchestration plan has no {role} identity")
        location = locators.get(role)
        if not isinstance(location, dict) or location.get("role") != role:
            raise RuntimeError(f"local locator has no valid {role} entry")
        live = file_identity(Path(str(location.get("path", ""))), role)
        require_identity(live, declared, role)
    validate_candidates(
        Path(str(locators["candidate_manifest"]["path"])), profile["expected_clips"]
    )
    validate_controller_cohort(profile, bundle)
    upstream, _ = load_json(
        Path(str(locators["upstream_envelope"]["path"])), "upstream_rectifier_envelope"
    )
    if validate_upstream_envelope(upstream) != plan.get("upstream_run_id"):
        raise RuntimeError("upstream run ID differs from orchestration plan")
    plan_binding = validate_release_plan(
        Path(str(locators["release_plan"]["path"])),
        Path(str(locators["candidate_manifest"]["path"])),
        bundle["pipeline_release"],
        profile["release_id"],
        profile["shard_id"],
        bundle["contract_sha256"],
        bundle["official_lock_sha256"],
        bundle["contract"],
    )
    if plan_binding != plan.get("release_plan_binding"):
        raise RuntimeError("live release-plan binding differs from orchestration plan")
    validate_profile_plan_scope(
        profile, Path(str(locators["release_plan"]["path"])), plan_binding
    )
    verify_workspace_identity(workspace, plan["workspace_identity"])
    return workspace, plan, bundle


def receipt_path(workspace: Path, index: int, stage: str) -> Path:
    return workspace / "receipts" / "stages" / f"{index + 1:02d}_{stage}.json"


def parse_artifact_specs(values: Any) -> list[tuple[str, Path]]:
    if not isinstance(values, list):
        raise RuntimeError("--artifact must be supplied at least once")
    parsed: list[tuple[str, Path]] = []
    roles: set[str] = set()
    paths: set[Path] = set()
    for index, value in enumerate(values):
        if not isinstance(value, str) or "=" not in value:
            raise RuntimeError(
                f"artifact[{index}] must use logical_role=/absolute/or/relative/path"
            )
        raw_role, raw_path = value.split("=", 1)
        role = validate_identifier(raw_role, f"artifact[{index}].role")
        path = existing_file(Path(raw_path), f"artifact {role}")
        if role in roles or path in paths:
            raise RuntimeError("stage artifacts contain duplicate logical roles or files")
        roles.add(role)
        paths.add(path)
        parsed.append((role, path))
    return parsed


def stage_locator_path(workspace: Path, stage: str) -> Path:
    return workspace / "local_locators" / f"{stage}.nonpublish.json"


def preparation_locator_path(workspace: Path, stage: str) -> Path:
    return workspace / "local_locators" / f"{stage}.preparation.nonpublish.json"


def preparation_path(workspace: Path, stage: str) -> Path:
    return workspace / "preparations" / f"{stage}.json"


def stage_envelope_path(workspace: Path, stage: str) -> Path:
    return workspace / "sealed_stage_envelopes" / f"{stage}.json"


def live_artifacts_from_locator(
    workspace: Path, stage: str, declared: Any
) -> list[dict[str, Any]]:
    locator, _ = load_json(stage_locator_path(workspace, stage), f"{stage}_local_locator")
    if (
        locator.get("schema_version") != 1
        or locator.get("status") != "local_only_non_publish"
        or locator.get("stage") != stage
    ):
        raise RuntimeError(f"local stage locator schema/status mismatch: {stage}")
    locations = locator.get("artifacts")
    if not isinstance(locations, list) or not isinstance(declared, list):
        raise RuntimeError(f"stage artifact evidence is missing: {stage}")
    if len(locations) != len(declared):
        raise RuntimeError(f"stage artifact locator count mismatch: {stage}")
    live: list[dict[str, Any]] = []
    for index, (location, identity) in enumerate(zip(locations, declared, strict=True)):
        if not isinstance(location, dict) or not isinstance(identity, dict):
            raise RuntimeError(f"stage artifact identity is invalid: {stage}[{index}]")
        if location.get("role") != identity.get("role"):
            raise RuntimeError(f"stage artifact locator role mismatch: {stage}[{index}]")
        observed = file_identity(
            Path(str(location.get("path", ""))), str(identity.get("role", ""))
        )
        if observed != identity:
            raise RuntimeError(f"stage artifact changed after sealing: {stage}[{index}]")
        live.append(observed)
    return live


def require_count(value: Any, label: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise RuntimeError(f"{label} must be an integer >= {minimum}")
    return value


def validate_count_gate(
    stage: str,
    envelope: dict[str, Any],
    selected_count: int,
    accepted_count: int | None = None,
) -> int:
    """Validate selected scope and return the accepted downstream scope."""

    if envelope.get("selected_count") != selected_count:
        raise RuntimeError(
            f"{stage} gate failed: selected_count={envelope.get('selected_count')!r}, "
            f"expected={selected_count!r}"
        )
    required: dict[str, Any]
    if stage == "rectification":
        required = {
            "stage_input_count": selected_count,
            "rectified_count": selected_count,
        }
    elif stage == "canonical_81f":
        required = {
            "stage_input_count": selected_count,
            "canonical_count": selected_count,
            "canonical_gate_status": "pass",
        }
    elif stage == "canonical_compare":
        required = {
            "stage_input_count": selected_count,
            "decoded_exact_clip_count": selected_count,
            "canonical_comparison_status": "pass",
        }
    elif stage == "qa_reviewed":
        reviewed = require_count(
            envelope.get("reviewed_count"), "qa_reviewed.reviewed_count"
        )
        accepted = require_count(
            envelope.get("accepted_count"),
            "qa_reviewed.accepted_count",
            minimum=1,
        )
        rejected = require_count(
            envelope.get("rejected_count"), "qa_reviewed.rejected_count"
        )
        required = {
            "stage_input_count": selected_count,
            "reviewed_count": selected_count,
            "unresolved_count": 0,
        }
        if reviewed != selected_count or accepted + rejected != selected_count:
            raise RuntimeError(
                "qa_reviewed gate failed: accepted_count + rejected_count must "
                "equal the fully reviewed selected_count"
            )
    elif stage == "caption":
        if accepted_count is None:
            raise RuntimeError("caption scope is missing the QA accepted_count")
        required = {
            "stage_input_count": accepted_count,
            "accepted_count": accepted_count,
            "rejected_count": selected_count - accepted_count,
            "caption_count": accepted_count,
            "empty_caption_count": 0,
        }
    elif stage == "cache":
        if accepted_count is None:
            raise RuntimeError("cache scope is missing the QA accepted_count")
        required = {
            "stage_input_count": accepted_count,
            "accepted_count": accepted_count,
            "rejected_count": selected_count - accepted_count,
            "cached_count": accepted_count,
            "cache_audit_status": "pass",
        }
    else:
        raise RuntimeError(f"unsupported downstream stage: {stage}")
    for field, value in required.items():
        if envelope.get(field) != value:
            raise RuntimeError(
                f"{stage} gate failed: {field}={envelope.get(field)!r}, expected={value!r}"
            )
    if stage == "qa_reviewed":
        return int(envelope["accepted_count"])
    return selected_count if accepted_count is None else accepted_count


def validate_receipt_chain(
    workspace: Path, plan: dict[str, Any]
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    receipts: list[tuple[dict[str, Any], dict[str, Any]]] = []
    expected_upstream = plan["inputs"]["upstream_envelope"]["sha256"]
    selected_count = plan["profile"]["expected_clips"]
    accepted_count: int | None = None
    found_gap = False
    for index, stage in enumerate(STAGE_ORDER):
        path = receipt_path(workspace, index, stage)
        if not path.exists():
            found_gap = True
            continue
        if found_gap:
            raise RuntimeError("stage receipts are not a contiguous prefix")
        receipt, identity = load_json(path, f"stage_receipt_{stage}")
        if (
            receipt.get("schema_version") != 1
            or receipt.get("status") != "recorded_pass"
            or receipt.get("authority") != "downstream_stage_evidence"
            or receipt.get("stage") != stage
            or receipt.get("stage_index") != index
            or receipt.get("upstream_receipt_sha256") != expected_upstream
        ):
            raise RuntimeError(f"stage receipt chain mismatch at {stage}")
        profile = plan["profile"]
        receipt_bindings = {
            "profile_id": profile["profile_id"],
            "pipeline_release": profile["pipeline_release"],
            "release_id": profile["release_id"],
            "shard_id": profile["shard_id"],
            "clip_count": profile["expected_clips"],
            "selected_count": selected_count,
            "candidate_manifest_sha256": plan["inputs"]["candidate_manifest"]["sha256"],
            "pipeline_contract_sha256": plan["inputs"]["pipeline_contract"]["sha256"],
            "official_sources_lock_sha256": plan["inputs"]["official_sources_lock"]["sha256"],
            "rectifier_compare10_selection_sha256": plan["inputs"][
                "rectifier_compare10_selection"
            ]["sha256"],
        }
        for field, value in receipt_bindings.items():
            if receipt.get(field) != value:
                raise RuntimeError(f"stage receipt identity mismatch at {stage}: {field}")
        if receipt.get("safety") != ENVELOPE_SAFETY:
            raise RuntimeError(f"stage receipt safety mismatch at {stage}")
        envelope_declared = receipt.get("stage_envelope")
        if not isinstance(envelope_declared, dict):
            raise RuntimeError(f"stage receipt has no envelope identity: {stage}")
        envelope_path = stage_envelope_path(workspace, stage)
        envelope, _ = load_json(envelope_path, f"stage_envelope_{stage}")
        envelope_live = relative_identity(
            envelope_path, workspace, f"stage_envelope_{stage}"
        )
        if envelope_live != envelope_declared:
            raise RuntimeError(f"sealed stage envelope changed: {stage}")
        if envelope != receipt.get("envelope"):
            raise RuntimeError(f"stage receipt/envelope payload mismatch: {stage}")
        for field in (
            "selected_count",
            "stage_input_count",
            "accepted_count",
            "rejected_count",
            "data_outcome",
        ):
            expected_value = envelope.get(
                field,
                selected_count
                if field == "accepted_count"
                else 0 if field == "rejected_count" else None,
            )
            if receipt.get(field) != expected_value:
                raise RuntimeError(
                    f"stage receipt/envelope outcome mismatch at {stage}: {field}"
                )
        if envelope.get("upstream_receipt_sha256") != expected_upstream:
            raise RuntimeError(f"live stage envelope chain mismatch at {stage}")
        expected_envelope = {
            "schema_version": 1,
            "stage": stage,
            "status": "pass",
            "pipeline_release": profile["pipeline_release"],
            "release_id": profile["release_id"],
            "shard_id": profile["shard_id"],
            "acceptance_profile": profile["profile_id"],
            "clip_count": profile["expected_clips"],
            "selected_count": selected_count,
            "stage_input_count": (
                accepted_count
                if stage in {"caption", "cache"} and accepted_count is not None
                else selected_count
            ),
            "candidate_manifest_sha256": plan["inputs"]["candidate_manifest"]["sha256"],
            "pipeline_contract_sha256": plan["inputs"]["pipeline_contract"]["sha256"],
            "official_sources_lock_sha256": plan["inputs"]["official_sources_lock"]["sha256"],
            "rectifier_compare10_selection_sha256": plan["inputs"][
                "rectifier_compare10_selection"
            ]["sha256"],
            "upstream_receipt_sha256": expected_upstream,
        }
        for field, value in expected_envelope.items():
            if envelope.get(field) != value:
                raise RuntimeError(f"sealed stage envelope mismatch at {stage}: {field}")
        if envelope.get("safety") != ENVELOPE_SAFETY or contains_absolute_path(envelope):
            raise RuntimeError(f"sealed stage envelope safety/portability mismatch: {stage}")
        accepted_count = validate_count_gate(
            stage, envelope, selected_count, accepted_count
        )
        declared_artifacts = receipt.get("artifacts")
        live_artifacts = live_artifacts_from_locator(workspace, stage, declared_artifacts)
        if live_artifacts != declared_artifacts:
            raise RuntimeError(f"stage artifact order or identity differs at {stage}")
        preparation, _ = load_json(preparation_path(workspace, stage), f"{stage}_preparation")
        if preparation != receipt.get("preparation"):
            raise RuntimeError(f"stage preparation binding changed: {stage}")
        if preparation.get("upstream_receipt_sha256") != expected_upstream:
            raise RuntimeError(f"stage preparation chain mismatch: {stage}")
        preparation_locator, _ = load_json(
            preparation_locator_path(workspace, stage), f"{stage}_preparation_locator"
        )
        payload = Path(str(preparation_locator.get("payload_workspace", ""))).resolve(
            strict=True
        )
        payload_identity = preparation.get("payload_workspace_identity")
        if not isinstance(payload_identity, dict):
            raise RuntimeError(f"stage preparation has no payload identity: {stage}")
        verify_workspace_identity(payload, payload_identity)
        live_marker = file_identity(
            payload / "workspace_identity.json", "payload_workspace_identity"
        )
        if live_marker != preparation.get("payload_workspace_identity_evidence"):
            raise RuntimeError(f"payload workspace marker changed: {stage}")
        receipts.append((receipt, identity))
        expected_upstream = identity["sha256"]
    return receipts


def next_stage_context(
    workspace: Path, plan: dict[str, Any], requested_stage: str
) -> tuple[int, str, int]:
    validate_identifier(requested_stage, "stage")
    if requested_stage not in STAGE_ORDER:
        raise RuntimeError(f"unknown downstream stage: {requested_stage}")
    receipts = validate_receipt_chain(workspace, plan)
    index = len(receipts)
    if index >= len(STAGE_ORDER):
        raise RuntimeError("all downstream stages are already recorded")
    expected_stage = STAGE_ORDER[index]
    if requested_stage != expected_stage:
        raise RuntimeError(
            f"stage must follow frozen order; next={expected_stage}, requested={requested_stage}"
        )
    upstream_sha256 = (
        plan["inputs"]["upstream_envelope"]["sha256"]
        if not receipts
        else receipts[-1][1]["sha256"]
    )
    selected_count = plan["profile"]["expected_clips"]
    accepted_count = selected_count
    for receipt, _ in receipts:
        if receipt.get("stage") == "qa_reviewed":
            accepted_count = require_count(
                receipt.get("envelope", {}).get("accepted_count"),
                "qa_reviewed.accepted_count",
                minimum=1,
            )
    stage_input_count = (
        accepted_count if expected_stage in {"caption", "cache"} else selected_count
    )
    return index, upstream_sha256, stage_input_count


def standard_payload_workspace_identity(plan: dict[str, Any]) -> dict[str, Any]:
    profile = plan["profile"]
    return {
        "schema_version": 1,
        "pipeline_release": profile["pipeline_release"],
        "release_id": profile["release_id"],
        "shard_id": profile["shard_id"],
        "pipeline_contract_sha256": plan["inputs"]["pipeline_contract"]["sha256"],
        "official_sources_lock_sha256": plan["inputs"]["official_sources_lock"]["sha256"],
        "rectifier_compare10_selection_sha256": plan["inputs"][
            "rectifier_compare10_selection"
        ]["sha256"],
        "release_plan_sha256": plan["release_plan_binding"]["release_plan_sha256"],
        "shard_manifest_sha256": plan["release_plan_binding"]["shard_manifest_sha256"],
    }


def cache_generation_workspace_identity(
    plan: dict[str, Any], generation_id: str
) -> dict[str, Any]:
    return {
        **standard_payload_workspace_identity(plan),
        "kind": "stereo4d_cache_generation_workspace",
        "generation_id": validate_identifier(generation_id, "generation_id"),
    }


def validate_or_bind_payload_workspace(
    *,
    payload_workspace: Path,
    evidence_workspace: Path,
    plan: dict[str, Any],
    bundle: dict[str, Any],
    stage: str,
    mode: str,
    generation_id: str | None,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    payload = assert_run_workspace(payload_workspace, bundle["protected_roots"])
    if is_within(payload, evidence_workspace) or is_within(evidence_workspace, payload):
        raise RuntimeError("payload workspace must be disjoint from controller evidence root")
    if mode == "shared_shard":
        if generation_id is not None:
            raise RuntimeError("generation_id is only valid for external cache generation")
        identity = standard_payload_workspace_identity(plan)
    elif mode == "external_generation":
        if stage != "cache":
            raise RuntimeError("external_generation workspace mode is cache-only")
        if generation_id is None:
            raise RuntimeError("cache external_generation requires --generation-id")
        identity = cache_generation_workspace_identity(plan, generation_id)
    else:
        raise RuntimeError(f"unknown payload workspace mode: {mode}")
    if payload.exists():
        if payload.is_symlink() or not payload.is_dir():
            raise RuntimeError("payload workspace must be a non-symlink directory")
        verify_workspace_identity(payload, identity)
    else:
        bind_workspace_identity(payload, identity)
    marker = file_identity(payload / "workspace_identity.json", "payload_workspace_identity")
    return payload, identity, marker


def require_shared_payload_reuse(
    evidence_workspace: Path, stage: str, payload_workspace: Path
) -> None:
    if stage not in {"canonical_81f", "canonical_compare", "qa_reviewed", "caption"}:
        return
    initial_locator = evidence_workspace / "local_locators" / "initial_payload.nonpublish.json"
    if initial_locator.is_file():
        locator, _ = load_json(initial_locator, "initial_payload_locator")
        initial_payload = Path(str(locator.get("payload_workspace", ""))).resolve(
            strict=True
        )
        if initial_payload != payload_workspace:
            raise RuntimeError(
                "stage payload workspace differs from the one bound during init"
            )
    for prior in ("canonical_81f", "canonical_compare", "qa_reviewed", "caption"):
        locator_path = preparation_locator_path(evidence_workspace, prior)
        if not locator_path.is_file():
            continue
        locator, _ = load_json(locator_path, f"{prior}_local_locator")
        prior_payload = Path(str(locator.get("payload_workspace", ""))).resolve(
            strict=True
        )
        if prior_payload != payload_workspace:
            raise RuntimeError(
                "canonical_81f, canonical_compare, qa_reviewed, and caption must reuse "
                "one shard payload workspace"
            )


def prepare_stage(args: argparse.Namespace) -> dict[str, Any]:
    workspace, plan, bundle = load_live_plan(args.evidence_root)
    index, upstream_sha256, stage_input_count = next_stage_context(
        workspace, plan, args.stage
    )
    payload, identity, marker = validate_or_bind_payload_workspace(
        payload_workspace=args.payload_workspace,
        evidence_workspace=workspace,
        plan=plan,
        bundle=bundle,
        stage=args.stage,
        mode=args.payload_workspace_mode,
        generation_id=args.generation_id,
    )
    require_shared_payload_reuse(workspace, args.stage, payload)
    preparation = {
        "schema_version": 1,
        "status": "prepared",
        "stage": args.stage,
        "stage_index": index,
        "selected_count": plan["profile"]["expected_clips"],
        "stage_input_count": stage_input_count,
        "profile_id": plan["profile"]["profile_id"],
        "payload_workspace_mode": args.payload_workspace_mode,
        "payload_workspace_identity": identity,
        "payload_workspace_identity_evidence": marker,
        "upstream_receipt_sha256": upstream_sha256,
        "payload_execution": "external_only",
        "safety": ENVELOPE_SAFETY,
    }
    if contains_absolute_path(preparation):
        raise RuntimeError("sealed stage preparation contains an absolute machine path")
    locator = {
        "schema_version": 1,
        "status": "local_only_non_publish",
        "stage": args.stage,
        "payload_workspace": str(payload),
        "payload_workspace_mode": args.payload_workspace_mode,
        "artifacts": [],
    }
    atomic_publish_json(
        preparation_locator_path(workspace, args.stage), locator, allow_identical=True
    )
    atomic_publish_json(
        preparation_path(workspace, args.stage), preparation, allow_identical=True
    )
    return {
        **preparation,
        "payload_workspace": str(payload),
    }


def require_sha256(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise RuntimeError(f"{label} must be a lowercase SHA256")
    return value


def require_fields(payload: Any, expected: dict[str, Any], label: str) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise RuntimeError(f"{label} must be a JSON object")
    for field, value in expected.items():
        if payload.get(field) != value:
            raise RuntimeError(
                f"{label} mismatch for {field}: {payload.get(field)!r}, expected={value!r}"
            )
    return payload


def common_stage_fields(plan: dict[str, Any]) -> dict[str, Any]:
    profile = plan["profile"]
    return {
        "pipeline_release": profile["pipeline_release"],
        "release_id": profile["release_id"],
        "shard_id": profile["shard_id"],
    }


def plan_hash_fields(plan: dict[str, Any]) -> dict[str, str]:
    return {
        "candidate_manifest_sha256": plan["inputs"]["candidate_manifest"]["sha256"],
        "pipeline_contract_sha256": plan["inputs"]["pipeline_contract"]["sha256"],
        "official_sources_lock_sha256": plan["inputs"]["official_sources_lock"]["sha256"],
        "rectifier_compare10_selection_sha256": plan["inputs"][
            "rectifier_compare10_selection"
        ]["sha256"],
        "release_plan_sha256": plan["release_plan_binding"]["release_plan_sha256"],
        "shard_manifest_sha256": plan["release_plan_binding"]["shard_manifest_sha256"],
    }


def stage_artifact_maps(
    stage: str,
    artifact_specs: list[tuple[str, Path]],
    artifacts: list[dict[str, Any]],
) -> tuple[dict[str, Path], dict[str, dict[str, Any]]]:
    paths = {role: path for role, path in artifact_specs}
    identities = {item["role"]: item for item in artifacts}
    expected = STAGE_ARTIFACT_ROLES[stage]
    if set(paths) != expected or set(identities) != expected:
        raise RuntimeError(
            f"{stage} artifact roles differ from frozen schema; "
            f"missing={sorted(expected - set(paths))}, extra={sorted(set(paths) - expected)}"
        )
    return paths, identities


def load_artifact_json(
    paths: dict[str, Path], identities: dict[str, dict[str, Any]], role: str
) -> dict[str, Any]:
    payload, live = load_json(paths[role], role)
    require_identity(live, identities[role], role)
    return payload


def load_artifact_jsonl(
    paths: dict[str, Path], identities: dict[str, dict[str, Any]], role: str
) -> list[dict[str, Any]]:
    rows, digest = read_jsonl_snapshot(existing_file(paths[role], role))
    if digest != identities[role]["sha256"]:
        raise RuntimeError(f"{role} changed while reading")
    return rows


def candidate_rows_from_plan(workspace: Path, plan: dict[str, Any]) -> list[dict[str, Any]]:
    locator, _ = load_json(
        workspace / "local_locators.nonpublish.json", "local_nonpublish_locator"
    )
    path = Path(str(locator.get("inputs", {}).get("candidate_manifest", {}).get("path", "")))
    rows, digest = read_jsonl_snapshot(existing_file(path, "candidate_manifest"))
    if digest != plan["inputs"]["candidate_manifest"]["sha256"]:
        raise RuntimeError("candidate manifest changed during stage validation")
    return rows


def receipt_artifact_identities(
    workspace: Path, stage: str
) -> dict[str, dict[str, Any]]:
    index = STAGE_ORDER.index(stage)
    receipt, _ = load_json(receipt_path(workspace, index, stage), f"stage_receipt_{stage}")
    artifacts = receipt.get("artifacts")
    if not isinstance(artifacts, list):
        raise RuntimeError(f"prior {stage} receipt has no artifact list")
    result = {
        item.get("role"): item
        for item in artifacts
        if isinstance(item, dict) and isinstance(item.get("role"), str)
    }
    if len(result) != len(artifacts):
        raise RuntimeError(f"prior {stage} receipt artifact roles are invalid")
    return result


def prior_artifact_json(workspace: Path, stage: str, role: str) -> dict[str, Any]:
    locator, _ = load_json(stage_locator_path(workspace, stage), f"{stage}_local_locator")
    locations = locator.get("artifacts")
    if not isinstance(locations, list):
        raise RuntimeError(f"prior {stage} locator has no artifacts")
    matches = [item for item in locations if isinstance(item, dict) and item.get("role") == role]
    if len(matches) != 1:
        raise RuntimeError(f"prior {stage} has no unique artifact role {role}")
    payload, live = load_json(Path(str(matches[0].get("path", ""))), role)
    declared = receipt_artifact_identities(workspace, stage).get(role)
    require_identity(live, declared, f"prior {stage}/{role}")
    return payload


def prior_artifact_jsonl(workspace: Path, stage: str, role: str) -> list[dict[str, Any]]:
    locator, _ = load_json(stage_locator_path(workspace, stage), f"{stage}_local_locator")
    locations = locator.get("artifacts")
    if not isinstance(locations, list):
        raise RuntimeError(f"prior {stage} locator has no artifacts")
    matches = [item for item in locations if isinstance(item, dict) and item.get("role") == role]
    if len(matches) != 1:
        raise RuntimeError(f"prior {stage} has no unique artifact role {role}")
    rows, digest = read_jsonl_snapshot(
        existing_file(Path(str(matches[0].get("path", ""))), role)
    )
    declared = receipt_artifact_identities(workspace, stage).get(role)
    if not isinstance(declared, dict) or digest != declared.get("sha256"):
        raise RuntimeError(f"prior {stage}/{role} immutable identity mismatch")
    return rows


def require_manifest_order(
    rows: list[dict[str, Any]], candidates: list[dict[str, Any]], label: str
) -> None:
    expected = [row["clip_id"] for row in candidates]
    observed = [row.get("clip_id") for row in rows]
    if observed != expected or len(set(observed)) != len(observed):
        raise RuntimeError(f"{label} order/scope differs from the frozen candidate shard")


def require_embedded_identity(
    payload: dict[str, Any], field: str, live: dict[str, Any], label: str
) -> None:
    declared = payload.get(field)
    require_identity(live, declared, f"{label}.{field}")


def validate_rectification_stage(
    *,
    workspace: Path,
    plan: dict[str, Any],
    bundle: dict[str, Any],
    gate: dict[str, Any],
    paths: dict[str, Path],
    identities: dict[str, dict[str, Any]],
) -> None:
    selected = plan["profile"]["expected_clips"]
    hashes = plan_hash_fields(plan)
    expected_gate = {
        "schema_version": 1,
        "stage": "rectification",
        "status": "pass",
        **common_stage_fields(plan),
        "clip_count": selected,
        "rectified_count": selected,
        "candidate_manifest_sha256": hashes["candidate_manifest_sha256"],
        "pipeline_contract_sha256": hashes["pipeline_contract_sha256"],
        "official_sources_lock_sha256": hashes["official_sources_lock_sha256"],
        "release_plan_sha256": hashes["release_plan_sha256"],
        "acceptance_profile": plan["profile"]["profile_id"],
        "safety": ENVELOPE_SAFETY,
    }
    require_fields(gate, expected_gate, "rectification gate")
    arm = gate.get("selected_arm")
    if arm not in {"reference", "candidate"}:
        raise RuntimeError("rectification gate selected_arm must be reference or candidate")
    implementation = gate.get("implementation")
    if not isinstance(implementation, dict):
        raise RuntimeError("rectification gate has no implementation identity")
    approved = {
        (item["implementation_id"], item["code_revision"], item["script_sha256"])
        for item in bundle["approved_rectifiers"]
    }
    triple = (
        implementation.get("implementation_id"),
        implementation.get("code_revision"),
        implementation.get("script_sha256"),
    )
    if triple not in approved:
        raise RuntimeError("rectification gate implementation is not approved by current lock")

    rows = load_artifact_jsonl(paths, identities, "rectification_manifest")
    candidates = candidate_rows_from_plan(workspace, plan)
    if len(rows) != selected:
        raise RuntimeError("rectification manifest count differs from fixed compare10 scope")
    require_manifest_order(rows, candidates, "rectification manifest")
    for index, (row, candidate) in enumerate(zip(rows, candidates, strict=True)):
        require_fields(
            row,
            {
                "schema_version": 1,
                **common_stage_fields(plan),
                "clip_id": candidate["clip_id"],
                "video_id": candidate["video_id"],
                "status": "verified_existing",
                "implementation_id": implementation["implementation_id"],
                "official_code_revision": implementation["code_revision"],
                "rectifier_sha256": implementation["script_sha256"],
                "current_promoted_lock_sha256": hashes["official_sources_lock_sha256"],
                "current_pipeline_contract_sha256": hashes["pipeline_contract_sha256"],
            },
            f"rectification manifest row {index}",
        )
        if not isinstance(row.get("npz"), dict) or not all(
            isinstance(row.get(eye), dict) for eye in ("left", "right")
        ):
            raise RuntimeError(f"rectification manifest row {index} lacks NPZ/eye evidence")
    semantic_sha256 = semantic_rectification_manifest_sha256(rows)
    summary = load_artifact_json(paths, identities, "rectification_adapter_summary")
    require_fields(
        summary,
        {
            "schema_version": 1,
            "stage": "rectification",
            "status": "pass",
            **common_stage_fields(plan),
            "selected_arm": arm,
            "implementation": implementation,
            "rectified_count": selected,
            "candidate_manifest_sha256": hashes["candidate_manifest_sha256"],
            "pipeline_contract_sha256": hashes["pipeline_contract_sha256"],
            "official_sources_lock_sha256": hashes["official_sources_lock_sha256"],
            "release_plan_sha256": hashes["release_plan_sha256"],
            "acceptance_profile": plan["profile"]["profile_id"],
            "semantic_rectification_manifest_sha256": semantic_sha256,
        },
        "rectification adapter summary",
    )
    require_embedded_identity(
        summary, "manifest", identities["rectification_manifest"], "rectification summary"
    )
    embedded = gate.get("artifacts")
    if not isinstance(embedded, list) or len(embedded) != 2:
        raise RuntimeError("rectification gate must bind exactly manifest and adapter summary")
    embedded_by_role = {
        item.get("role"): item for item in embedded if isinstance(item, dict)
    }
    for role in ("rectification_manifest", "rectification_adapter_summary"):
        require_identity(identities[role], embedded_by_role.get(role), f"rectification gate {role}")


def validate_canonical_arm(
    *,
    arm: str,
    workspace: Path,
    plan: dict[str, Any],
    paths: dict[str, Path],
    identities: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest_role = f"{arm}_canonical_manifest"
    summary_role = f"{arm}_canonical_summary"
    gate_role = f"{arm}_canonical_gate_evidence"
    selected = plan["profile"]["expected_clips"]
    hashes = plan_hash_fields(plan)
    candidates = candidate_rows_from_plan(workspace, plan)
    rows = load_artifact_jsonl(paths, identities, manifest_role)
    if len(rows) != selected:
        raise RuntimeError(f"{arm} canonical manifest count differs from compare10 scope")
    require_manifest_order(rows, candidates, f"{arm} canonical manifest")
    summary = load_artifact_json(paths, identities, summary_role)
    rectification_sha256 = require_sha256(
        summary.get("rectification_manifest_sha256"),
        f"{arm} canonical summary rectification_manifest_sha256",
    )
    config_sha256 = require_sha256(
        summary.get("config_sha256"), f"{arm} canonical summary config_sha256"
    )
    expected_contract_hash = hashlib.sha256(
        "\0".join(
            (config_sha256, hashes["candidate_manifest_sha256"], rectification_sha256)
        ).encode("ascii")
    ).hexdigest()
    require_fields(
        summary,
        {
            "schema_version": 1,
            **common_stage_fields(plan),
            "selected_count": selected,
            "successful_count": selected,
            "failed_count": 0,
            "physical_contract": PHYSICAL_CONTRACT,
            "candidate_manifest_sha256": hashes["candidate_manifest_sha256"],
            "canonical_manifest_sha256": identities[manifest_role]["sha256"],
            "pipeline_contract_sha256": hashes["pipeline_contract_sha256"],
            "official_sources_lock_sha256": hashes["official_sources_lock_sha256"],
            "release_plan_sha256": hashes["release_plan_sha256"],
            "shard_manifest_sha256": hashes["shard_manifest_sha256"],
            "status": "complete",
            "contract_hash": expected_contract_hash,
        },
        f"{arm} canonical summary",
    )
    gate = load_artifact_json(paths, identities, gate_role)
    require_fields(
        gate,
        {
            "status": "pass",
            "clip_count": selected,
            "physical_contract": PHYSICAL_CONTRACT,
            "candidate_manifest_sha256": hashes["candidate_manifest_sha256"],
            "rectification_manifest_sha256": rectification_sha256,
            "canonical_manifest_sha256": identities[manifest_role]["sha256"],
        },
        f"{arm} canonical gate",
    )
    for index, (row, candidate) in enumerate(zip(rows, candidates, strict=True)):
        require_fields(
            row,
            {
                "schema_version": 1,
                **common_stage_fields(plan),
                "clip_id": candidate["clip_id"],
                "video_id": candidate["video_id"],
                "status": "canonicalized",
                "candidate_manifest_sha256": hashes["candidate_manifest_sha256"],
                "rectification_manifest_sha256": rectification_sha256,
                "config_sha256": config_sha256,
                "contract_hash": expected_contract_hash,
            },
            f"{arm} canonical manifest row {index}",
        )
        outputs = row.get("outputs")
        if not isinstance(outputs, dict) or not all(
            isinstance(outputs.get(eye), dict) for eye in ("left", "right")
        ):
            raise RuntimeError(f"{arm} canonical row {index} lacks two-eye outputs")
    return summary, gate


def validate_canonical_stage(
    *,
    workspace: Path,
    plan: dict[str, Any],
    gate: dict[str, Any],
    gate_identity: dict[str, Any],
    paths: dict[str, Path],
    identities: dict[str, dict[str, Any]],
) -> None:
    reference_summary, _ = validate_canonical_arm(
        arm="reference",
        workspace=workspace,
        plan=plan,
        paths=paths,
        identities=identities,
    )
    candidate_summary, candidate_gate = validate_canonical_arm(
        arm="candidate",
        workspace=workspace,
        plan=plan,
        paths=paths,
        identities=identities,
    )
    if gate != candidate_gate or identity_core(gate_identity) != identity_core(
        identities["candidate_canonical_gate_evidence"]
    ):
        raise RuntimeError("canonical record-stage gate is not the candidate arm gate")
    if reference_summary.get("config_sha256") != candidate_summary.get("config_sha256"):
        raise RuntimeError("canonical arms do not share one matched canonical config")
    rectification_summary = prior_artifact_json(
        workspace, "rectification", "rectification_adapter_summary"
    )
    selected_arm = rectification_summary.get("selected_arm")
    selected_summary = (
        reference_summary if selected_arm == "reference" else candidate_summary
    )
    if selected_summary.get("rectification_manifest_sha256") != rectification_summary.get(
        "semantic_rectification_manifest_sha256"
    ):
        raise RuntimeError("selected canonical arm is not bound to recorded rectification evidence")


def validate_canonical_comparison_stage(
    *,
    workspace: Path,
    plan: dict[str, Any],
    gate: dict[str, Any],
    gate_identity: dict[str, Any],
    identities: dict[str, dict[str, Any]],
) -> None:
    if identity_core(gate_identity) != identity_core(
        identities["canonical_comparison_report"]
    ):
        raise RuntimeError("canonical comparison gate/report identity mismatch")
    selected = plan["profile"]["expected_clips"]
    hashes = plan_hash_fields(plan)
    require_fields(
        gate,
        {
            "schema_version": 1,
            "pipeline_release": plan["profile"]["pipeline_release"],
            "status": "pass",
            "authority": "canonical81_decoded_exact_comparison",
            "profile": plan["profile"],
            "release_plan_binding": plan["release_plan_binding"],
            "physical_contract": PHYSICAL_CONTRACT,
            "expected_clips": selected,
            "decoded_exact_clip_count": selected,
        },
        "canonical comparison report",
    )
    require_identity(plan["inputs"]["profile"], gate.get("profile_evidence"), "comparison profile")
    for field, plan_role in (
        ("candidate_manifest", "candidate_manifest"),
        ("release_plan", "release_plan"),
        ("pipeline_contract", "pipeline_contract"),
        ("official_sources_lock", "official_sources_lock"),
    ):
        require_identity(plan["inputs"][plan_role], gate.get(field), f"comparison {field}")
    prior = receipt_artifact_identities(workspace, "canonical_81f")
    for arm in ("reference", "candidate"):
        evidence = gate.get(f"{arm}_evidence")
        if not isinstance(evidence, dict):
            raise RuntimeError(f"comparison report has no {arm}_evidence")
        for report_field, prior_role in (
            ("canonical_manifest", f"{arm}_canonical_manifest"),
            ("canonical_summary", f"{arm}_canonical_summary"),
            ("canonical_gate_evidence", f"{arm}_canonical_gate_evidence"),
        ):
            require_identity(
                prior[prior_role], evidence.get(report_field), f"comparison {arm}/{report_field}"
            )
        summary = prior_artifact_json(
            workspace, "canonical_81f", f"{arm}_canonical_summary"
        )
        if evidence.get("rectification_manifest_sha256") != summary.get(
            "rectification_manifest_sha256"
        ) or evidence.get("config_sha256") != summary.get("config_sha256"):
            raise RuntimeError(f"comparison {arm} summary binding mismatch")
        if not isinstance(evidence.get("workspace_identity"), dict) or not isinstance(
            evidence.get("workspace_identity_evidence"), dict
        ):
            raise RuntimeError(f"comparison {arm} lacks workspace identity evidence")
    candidates = candidate_rows_from_plan(workspace, plan)
    results = gate.get("results")
    if not isinstance(results, list) or len(results) != selected:
        raise RuntimeError("canonical comparison result count differs from compare10 scope")
    require_manifest_order(results, candidates, "canonical comparison results")
    for index, result in enumerate(results):
        if result.get("decoded_exact") is not True:
            raise RuntimeError(f"canonical comparison row {index} is not decoded_exact")
        eyes = result.get("eyes")
        if not isinstance(eyes, dict):
            raise RuntimeError(f"canonical comparison row {index} has no eyes")
        for eye in ("left", "right"):
            payload = eyes.get(eye)
            if (
                not isinstance(payload, dict)
                or payload.get("decoded_exact") is not True
                or payload.get("exact_frame_count") != 81
            ):
                raise RuntimeError(
                    f"canonical comparison row {index}/{eye} is not exact for 81 frames"
                )
    tools = gate.get("tools")
    required_tools = {"comparator", "canonicalizer", "canonical_gate", "ffmpeg", "ffprobe", "numpy_version"}
    if not isinstance(tools, dict) or not required_tools <= set(tools):
        raise RuntimeError("canonical comparison report lacks complete tool identities")
    safety = gate.get("safety")
    require_fields(
        safety,
        {
            "contains_absolute_machine_paths": False,
            "overwrite_allowed": False,
            "delete_attempted": False,
            "move_attempted": False,
            "cloud_transfer_attempted": False,
        },
        "canonical comparison safety",
    )
    if hashes["candidate_manifest_sha256"] != gate["candidate_manifest"]["sha256"]:
        raise RuntimeError("canonical comparison candidate manifest hash mismatch")


def validate_qa_stage(
    *,
    workspace: Path,
    plan: dict[str, Any],
    gate: dict[str, Any],
    paths: dict[str, Path],
    identities: dict[str, dict[str, Any]],
) -> None:
    selected = plan["profile"]["expected_clips"]
    hashes = plan_hash_fields(plan)
    canonical = receipt_artifact_identities(workspace, "canonical_81f")
    canonical_sha256 = canonical["candidate_canonical_manifest"]["sha256"]
    accepted = require_count(gate.get("accepted_count"), "qa gate accepted_count", minimum=1)
    rejected = require_count(gate.get("rejected_count"), "qa gate rejected_count")
    require_fields(
        gate,
        {
            "schema_version": 1,
            "stage": "qa_reviewed",
            "status": "pass",
            **common_stage_fields(plan),
            "selected_count": selected,
            "reviewed_count": selected,
            "accepted_count": accepted,
            "rejected_count": rejected,
            "unresolved_count": 0,
            "physical_contract": PHYSICAL_CONTRACT,
            "candidate_manifest_sha256": hashes["candidate_manifest_sha256"],
            "canonical_manifest_sha256": canonical_sha256,
            "qa_manifest_sha256": identities["qa_manifest"]["sha256"],
            "qa_summary_sha256": identities["qa_summary"]["sha256"],
            "decisions_manifest_sha256": identities["review_decisions_manifest"]["sha256"],
            "accepted_manifest_sha256": identities["reviewed_accepted_manifest"]["sha256"],
            "resolution_manifest_sha256": identities["review_resolution_manifest"]["sha256"],
            "review_summary_sha256": identities["review_summary"]["sha256"],
            "pipeline_contract_sha256": hashes["pipeline_contract_sha256"],
            "official_sources_lock_sha256": hashes["official_sources_lock_sha256"],
            "release_plan_sha256": hashes["release_plan_sha256"],
            "shard_manifest_sha256": hashes["shard_manifest_sha256"],
            "acceptance_profile": plan["profile"]["profile_id"],
            "safety": ENVELOPE_SAFETY,
        },
        "reviewed QA gate",
    )
    if accepted + rejected != selected:
        raise RuntimeError("reviewed QA gate accepted + rejected differs from selected scope")
    candidates = candidate_rows_from_plan(workspace, plan)
    qa_rows = load_artifact_jsonl(paths, identities, "qa_manifest")
    if len(qa_rows) != selected:
        raise RuntimeError("QA manifest count differs from selected scope")
    require_manifest_order(qa_rows, candidates, "QA manifest")
    for index, row in enumerate(qa_rows):
        if row.get("status") != "hard_pass":
            raise RuntimeError(f"QA manifest row {index} is not hard_pass")
    qa_summary = load_artifact_json(paths, identities, "qa_summary")
    require_fields(
        qa_summary,
        {
            "schema_version": 1,
            **common_stage_fields(plan),
            "selected_count": selected,
            "hard_pass_count": selected,
            "hard_fail_count": 0,
            "status": "complete",
            "candidate_manifest_sha256": hashes["candidate_manifest_sha256"],
            "canonical_manifest_sha256": canonical_sha256,
            "qa_manifest_sha256": identities["qa_manifest"]["sha256"],
            "pipeline_contract_sha256": hashes["pipeline_contract_sha256"],
            "official_sources_lock_sha256": hashes["official_sources_lock_sha256"],
            "release_plan_sha256": hashes["release_plan_sha256"],
            "shard_manifest_sha256": hashes["shard_manifest_sha256"],
        },
        "QA summary",
    )
    decisions = load_artifact_jsonl(paths, identities, "review_decisions_manifest")
    if any(row.get("clip_id") not in {item["clip_id"] for item in candidates} for row in decisions):
        raise RuntimeError("review decisions contain a clip outside the frozen shard")
    resolutions = load_artifact_jsonl(paths, identities, "review_resolution_manifest")
    if len(resolutions) != selected:
        raise RuntimeError("review resolution count differs from selected scope")
    require_manifest_order(resolutions, candidates, "review resolution manifest")
    expected_accepted_ids: list[str] = []
    for index, row in enumerate(resolutions):
        if row.get("status") not in {"accepted", "rejected"}:
            raise RuntimeError(f"review resolution row {index} has invalid status")
        if row["status"] == "accepted":
            expected_accepted_ids.append(row["clip_id"])
    accepted_rows = load_artifact_jsonl(paths, identities, "reviewed_accepted_manifest")
    if [row.get("clip_id") for row in accepted_rows] != expected_accepted_ids:
        raise RuntimeError("reviewed accepted manifest differs from review resolutions")
    if len(accepted_rows) != accepted or len(expected_accepted_ids) != accepted:
        raise RuntimeError("reviewed accepted manifest count differs from QA gate")
    for index, row in enumerate(accepted_rows):
        require_fields(
            row,
            {
                "schema_version": 1,
                **common_stage_fields(plan),
                "status": "accepted",
                "physical_contract": PHYSICAL_CONTRACT,
                "candidate_manifest_sha256": hashes["candidate_manifest_sha256"],
                "canonical_manifest_sha256": canonical_sha256,
                "qa_manifest_sha256": identities["qa_manifest"]["sha256"],
            },
            f"reviewed accepted row {index}",
        )
    review_summary = load_artifact_json(paths, identities, "review_summary")
    require_fields(
        review_summary,
        {
            "schema_version": 1,
            "stage": "qa_reviewed",
            "status": "resolved",
            **common_stage_fields(plan),
            "selected_count": selected,
            "reviewed_count": selected,
            "accepted_count": accepted,
            "rejected_count": rejected,
            "unresolved_count": 0,
            "physical_contract": PHYSICAL_CONTRACT,
            "candidate_manifest_sha256": hashes["candidate_manifest_sha256"],
            "canonical_manifest_sha256": canonical_sha256,
            "qa_manifest_sha256": identities["qa_manifest"]["sha256"],
            "qa_summary_sha256": identities["qa_summary"]["sha256"],
            "decisions_manifest_sha256": identities["review_decisions_manifest"]["sha256"],
            "resolution_manifest_sha256": identities["review_resolution_manifest"]["sha256"],
            "accepted_manifest_sha256": identities["reviewed_accepted_manifest"]["sha256"],
            "pipeline_contract_sha256": hashes["pipeline_contract_sha256"],
            "official_sources_lock_sha256": hashes["official_sources_lock_sha256"],
            "release_plan_sha256": hashes["release_plan_sha256"],
            "shard_manifest_sha256": hashes["shard_manifest_sha256"],
            "acceptance_profile": plan["profile"]["profile_id"],
        },
        "review summary",
    )


def validate_caption_stage(
    *,
    workspace: Path,
    plan: dict[str, Any],
    gate: dict[str, Any],
    paths: dict[str, Path],
    identities: dict[str, dict[str, Any]],
) -> None:
    selected = plan["profile"]["expected_clips"]
    hashes = plan_hash_fields(plan)
    qa = receipt_artifact_identities(workspace, "qa_reviewed")
    accepted_rows = prior_artifact_jsonl(
        workspace, "qa_reviewed", "reviewed_accepted_manifest"
    )
    accepted = len(accepted_rows)
    rejected = selected - accepted
    require_fields(
        gate,
        {
            "schema_version": 1,
            "status": "pass",
            **common_stage_fields(plan),
            "selected_count": selected,
            "accepted_count": accepted,
            "rejected_count": rejected,
            "unresolved_count": 0,
            "caption_count": accepted,
            "empty_caption_count": 0,
            "accepted_input_count": accepted,
            "rejected_upstream_count": rejected,
            "batch_process_count": 1,
            "caption_manifest_sha256": identities["caption_manifest"]["sha256"],
            "caption_audit_manifest_sha256": identities["caption_audit_manifest"]["sha256"],
            "candidate_manifest_sha256": hashes["candidate_manifest_sha256"],
            "upstream_manifest_sha256": qa["reviewed_accepted_manifest"]["sha256"],
            "upstream_gate_sha256": qa["qa_review_gate_evidence"]["sha256"],
            "shard_manifest_sha256": hashes["shard_manifest_sha256"],
            "release_plan_sha256": hashes["release_plan_sha256"],
            "pipeline_contract_sha256": hashes["pipeline_contract_sha256"],
            "official_sources_lock_sha256": hashes["official_sources_lock_sha256"],
        },
        "caption gate",
    )
    for field in ("physical_contract", "sampled_frame_indices", "decode_contract", "dataset_view"):
        if field not in gate:
            raise RuntimeError(f"caption gate lacks {field}")
    require_sha256(gate.get("config_sha256"), "caption gate config_sha256")
    require_sha256(gate.get("contract_hash"), "caption gate contract_hash")
    accepted_ids = [row["clip_id"] for row in accepted_rows]
    compact = load_artifact_jsonl(paths, identities, "caption_manifest")
    if compact != [
        {"stem": clip_id, "domain_label": "parallel"} for clip_id in accepted_ids
    ]:
        raise RuntimeError("caption compact manifest differs from QA-accepted scope")
    audit = load_artifact_jsonl(paths, identities, "caption_audit_manifest")
    if len(audit) != accepted or [row.get("clip_id") for row in audit] != accepted_ids:
        raise RuntimeError("caption audit manifest differs from QA-accepted scope")
    summary = load_artifact_json(paths, identities, "caption_summary")
    canonical = receipt_artifact_identities(workspace, "canonical_81f")
    require_fields(
        summary,
        {
            "schema_version": 1,
            **common_stage_fields(plan),
            "selected_count": selected,
            "accepted_input_count": accepted,
            "rejected_upstream_count": rejected,
            "caption_count": accepted,
            "empty_caption_count": 0,
            "failed_count": 0,
            "status": "complete",
            "physical_contract": gate["physical_contract"],
            "sampled_frame_indices": gate["sampled_frame_indices"],
            "decode_contract": gate["decode_contract"],
            "batch_process_count": 1,
            "dataset_view": gate["dataset_view"],
            "config_sha256": gate["config_sha256"],
            "contract_hash": gate["contract_hash"],
            "candidate_manifest_sha256": hashes["candidate_manifest_sha256"],
            "upstream_manifest_sha256": qa["reviewed_accepted_manifest"]["sha256"],
            "upstream_gate_sha256": qa["qa_review_gate_evidence"]["sha256"],
            "canonical_manifest_sha256": canonical["candidate_canonical_manifest"]["sha256"],
            "qa_manifest_sha256": qa["qa_manifest"]["sha256"],
            "release_plan_sha256": hashes["release_plan_sha256"],
            "shard_manifest_sha256": hashes["shard_manifest_sha256"],
            "pipeline_contract_sha256": hashes["pipeline_contract_sha256"],
            "official_sources_lock_sha256": hashes["official_sources_lock_sha256"],
            "caption_manifest_sha256": identities["caption_manifest"]["sha256"],
            "caption_audit_manifest_sha256": identities["caption_audit_manifest"]["sha256"],
        },
        "caption summary",
    )


def canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_cache_stage(
    *,
    workspace: Path,
    plan: dict[str, Any],
    gate: dict[str, Any],
    paths: dict[str, Path],
    identities: dict[str, dict[str, Any]],
) -> None:
    selected = plan["profile"]["expected_clips"]
    caption = receipt_artifact_identities(workspace, "caption")
    qa_rows = prior_artifact_jsonl(workspace, "qa_reviewed", "reviewed_accepted_manifest")
    accepted = len(qa_rows)
    rejected = selected - accepted
    receipt = load_artifact_json(paths, identities, "cache_receipt")
    contract = receipt.get("contract")
    if not isinstance(contract, dict):
        raise RuntimeError("cache receipt has no immutable contract")
    expected_contract = {
        "schema_version": 1,
        "stage": "cache_dual_81f",
        **common_stage_fields(plan),
        "expected_count": accepted,
        "selected_count": selected,
        "accepted_count": accepted,
        "rejected_count": rejected,
        "unresolved_count": 0,
        "bucket": [832, 480, 81],
        "model_identity": "wan_stereo_dual",
        "cache_namespace": "wan_stereo",
        "plan_identity": plan["release_plan_binding"],
    }
    require_fields(contract, expected_contract, "cache receipt contract")
    inputs = contract.get("inputs")
    if not isinstance(inputs, dict):
        raise RuntimeError("cache contract has no input identity map")
    for input_name, prior_role in (
        ("caption_manifest", "caption_manifest"),
        ("caption_gate", "caption_gate_evidence"),
    ):
        require_identity(
            caption[prior_role], inputs.get(input_name), f"cache contract {input_name}"
        )
    contract_hash = canonical_json_sha256(contract)
    require_fields(
        receipt,
        {
            "schema_version": 1,
            "status": "complete",
            "stage": "cache_dual_81f",
            **common_stage_fields(plan),
            "contract_hash": contract_hash,
            "contract": contract,
        },
        "cache receipt",
    )
    cache = receipt.get("cache")
    if not isinstance(cache, dict) or not isinstance(cache.get("files"), list):
        raise RuntimeError("cache receipt has no complete cache tree")
    if cache.get("file_count") != len(cache["files"]):
        raise RuntimeError("cache receipt file count differs from cache tree")
    audit = cache.get("audit")
    if not isinstance(audit, dict) or audit.get("status") != "pass" or audit.get(
        "expected_count"
    ) != accepted:
        raise RuntimeError("cache receipt tensor audit is not a passing accepted scope")
    require_fields(
        gate,
        {
            "schema_version": 1,
            "status": "pass",
            "stage": "cache_dual_81f",
            **common_stage_fields(plan),
            "contract_hash": contract_hash,
            "expected_count": accepted,
            "selected_count": selected,
            "accepted_count": accepted,
            "rejected_count": rejected,
            "unresolved_count": 0,
            "cache_file_count": len(cache["files"]),
            "cache_namespace": "wan_stereo",
            "model_identity": "wan_stereo_dual",
            "bucket": [832, 480, 81],
            "cache_tree_sha256": canonical_json_sha256(cache["files"]),
            "tensor_audit_status": "pass",
            "portable_paths": True,
            "problems": [],
        },
        "cache gate",
    )
    require_identity(
        identities["cache_receipt"], gate.get("receipt"), "cache gate receipt"
    )
    if gate.get("caption_dataset_view") != contract.get("caption_dataset_view"):
        raise RuntimeError("cache gate dataset view differs from cache receipt contract")


def validate_stage_evidence_contract(
    *,
    workspace: Path,
    plan: dict[str, Any],
    bundle: dict[str, Any],
    stage: str,
    gate: dict[str, Any],
    gate_identity: dict[str, Any],
    artifact_specs: list[tuple[str, Path]],
    artifacts: list[dict[str, Any]],
) -> None:
    paths, identities = stage_artifact_maps(stage, artifact_specs, artifacts)
    if identity_core(gate_identity) != identity_core(identities[STAGE_GATE_ROLES[stage]]):
        raise RuntimeError(f"{stage} gate identity differs from its required artifact role")
    if stage == "rectification":
        validate_rectification_stage(
            workspace=workspace,
            plan=plan,
            bundle=bundle,
            gate=gate,
            paths=paths,
            identities=identities,
        )
    elif stage == "canonical_81f":
        validate_canonical_stage(
            workspace=workspace,
            plan=plan,
            gate=gate,
            gate_identity=gate_identity,
            paths=paths,
            identities=identities,
        )
    elif stage == "canonical_compare":
        validate_canonical_comparison_stage(
            workspace=workspace,
            plan=plan,
            gate=gate,
            gate_identity=gate_identity,
            identities=identities,
        )
    elif stage == "qa_reviewed":
        validate_qa_stage(
            workspace=workspace,
            plan=plan,
            gate=gate,
            paths=paths,
            identities=identities,
        )
    elif stage == "caption":
        validate_caption_stage(
            workspace=workspace,
            plan=plan,
            gate=gate,
            paths=paths,
            identities=identities,
        )
    elif stage == "cache":
        validate_cache_stage(
            workspace=workspace,
            plan=plan,
            gate=gate,
            paths=paths,
            identities=identities,
        )
    else:
        raise RuntimeError(f"unsupported downstream stage: {stage}")


def normalize_gate_counts(
    stage: str,
    gate: dict[str, Any],
    selected_count: int,
    stage_input_count: int,
) -> dict[str, Any]:
    if gate.get("status") != "pass":
        raise RuntimeError(f"{stage} gate evidence is not pass")
    if stage == "rectification":
        count = gate.get("rectified_count", gate.get("clip_count"))
        normalized = {"rectified_count": count}
    elif stage == "canonical_81f":
        normalized = {
            "canonical_count": gate.get("clip_count"),
            "canonical_gate_status": "pass",
        }
    elif stage == "canonical_compare":
        normalized = {
            "decoded_exact_clip_count": gate.get("decoded_exact_clip_count"),
            "canonical_comparison_status": gate.get("status"),
        }
    elif stage == "qa_reviewed":
        normalized = {
            field: gate.get(field)
            for field in (
                "reviewed_count",
                "accepted_count",
                "rejected_count",
                "unresolved_count",
            )
        }
        normalized["selected_count"] = gate.get("selected_count")
    elif stage == "caption":
        normalized = {
            "caption_count": gate.get("caption_count"),
            "empty_caption_count": gate.get("empty_caption_count"),
            "selected_count": gate.get("selected_count"),
            "accepted_count": gate.get("accepted_input_count"),
            "rejected_count": gate.get("rejected_upstream_count"),
        }
    elif stage == "cache":
        audit_status = gate.get("tensor_audit_status")
        normalized = {
            "cached_count": gate.get("expected_count", gate.get("cached_count")),
            "cache_audit_status": "pass" if audit_status == "pass" else audit_status,
            "selected_count": gate.get("selected_count"),
            "accepted_count": gate.get("accepted_count"),
            "rejected_count": gate.get("rejected_count"),
        }
    else:
        raise RuntimeError(f"unsupported downstream stage: {stage}")
    normalized.setdefault("selected_count", selected_count)
    normalized["stage_input_count"] = stage_input_count
    accepted_count = stage_input_count if stage in {"caption", "cache"} else None
    validate_count_gate(stage, normalized, selected_count, accepted_count)
    return normalized


def build_stage_envelope(
    *,
    plan: dict[str, Any],
    preparation: dict[str, Any],
    stage: str,
    upstream_sha256: str,
    gate: dict[str, Any],
    gate_identity: dict[str, Any],
    artifacts: list[dict[str, Any]],
    stage_input_count: int,
) -> dict[str, Any]:
    if contains_absolute_path(gate):
        raise RuntimeError("persisted gate evidence contains an absolute machine path")
    profile = plan["profile"]
    envelope = {
        "schema_version": 1,
        "stage": stage,
        "status": "pass",
        "pipeline_release": profile["pipeline_release"],
        "release_id": profile["release_id"],
        "shard_id": profile["shard_id"],
        "acceptance_profile": profile["profile_id"],
        "clip_count": profile["expected_clips"],
        "selected_count": profile["expected_clips"],
        "stage_input_count": stage_input_count,
        "candidate_manifest_sha256": plan["inputs"]["candidate_manifest"]["sha256"],
        "pipeline_contract_sha256": plan["inputs"]["pipeline_contract"]["sha256"],
        "official_sources_lock_sha256": plan["inputs"]["official_sources_lock"]["sha256"],
        "rectifier_compare10_selection_sha256": plan["inputs"][
            "rectifier_compare10_selection"
        ]["sha256"],
        "upstream_receipt_sha256": upstream_sha256,
        "payload_workspace_mode": preparation["payload_workspace_mode"],
        "payload_workspace_identity": preparation["payload_workspace_identity"],
        "payload_workspace_identity_evidence": preparation[
            "payload_workspace_identity_evidence"
        ],
        "gate_evidence": gate_identity,
        "artifacts": artifacts,
        "safety": ENVELOPE_SAFETY,
    }
    envelope.update(
        normalize_gate_counts(
            stage,
            gate,
            profile["expected_clips"],
            stage_input_count,
        )
    )
    rejected_count = envelope.get("rejected_count", 0)
    envelope["data_outcome"] = (
        "pass_with_rejections"
        if isinstance(rejected_count, int) and rejected_count > 0
        else "pass"
    )
    if contains_absolute_path(envelope):
        raise RuntimeError("sealed stage envelope contains an absolute machine path")
    return envelope


def record_stage(args: argparse.Namespace) -> dict[str, Any]:
    workspace, plan, bundle = load_live_plan(args.evidence_root)
    index, upstream_sha256, stage_input_count = next_stage_context(
        workspace, plan, args.stage
    )
    preparation, _ = load_json(
        preparation_path(workspace, args.stage), f"{args.stage}_preparation"
    )
    if (
        preparation.get("stage") != args.stage
        or preparation.get("stage_index") != index
        or preparation.get("upstream_receipt_sha256") != upstream_sha256
        or preparation.get("stage_input_count") != stage_input_count
    ):
        raise RuntimeError("stage preparation does not match the current chain head")
    preparation_locator, _ = load_json(
        preparation_locator_path(workspace, args.stage),
        f"{args.stage}_preparation_locator",
    )
    payload = Path(str(preparation_locator.get("payload_workspace", ""))).resolve(
        strict=True
    )
    if payload != args.payload_workspace.resolve(strict=True):
        raise RuntimeError("record-stage payload workspace differs from preparation")
    _, payload_identity, marker_identity = validate_or_bind_payload_workspace(
        payload_workspace=payload,
        evidence_workspace=workspace,
        plan=plan,
        bundle=bundle,
        stage=args.stage,
        mode=preparation["payload_workspace_mode"],
        generation_id=preparation["payload_workspace_identity"].get("generation_id"),
    )
    if (
        payload_identity != preparation.get("payload_workspace_identity")
        or marker_identity != preparation.get("payload_workspace_identity_evidence")
    ):
        raise RuntimeError("payload workspace identity changed after preparation")

    gate_path = existing_file(args.gate_evidence, f"{args.stage}_gate_evidence")
    gate, gate_identity = load_json(gate_path, f"{args.stage}_gate_evidence")
    artifact_specs = parse_artifact_specs(args.artifact)
    gate_role = STAGE_GATE_ROLES[args.stage]
    roles = {role for role, _ in artifact_specs}
    if gate_role in roles:
        declared_gate = next(path for role, path in artifact_specs if role == gate_role)
        if declared_gate != gate_path:
            raise RuntimeError("gate artifact role points to a different file")
    else:
        artifact_specs.append((gate_role, gate_path))
    artifacts = [file_identity(path, role) for role, path in artifact_specs]
    validate_stage_evidence_contract(
        workspace=workspace,
        plan=plan,
        bundle=bundle,
        stage=args.stage,
        gate=gate,
        gate_identity=gate_identity,
        artifact_specs=artifact_specs,
        artifacts=artifacts,
    )
    envelope = build_stage_envelope(
        plan=plan,
        preparation=preparation,
        stage=args.stage,
        upstream_sha256=upstream_sha256,
        gate=gate,
        gate_identity=gate_identity,
        artifacts=artifacts,
        stage_input_count=stage_input_count,
    )
    locator = {
        "schema_version": 1,
        "status": "local_only_non_publish",
        "stage": args.stage,
        "payload_workspace": str(payload),
        "payload_workspace_mode": preparation["payload_workspace_mode"],
        "gate_evidence": str(gate_path),
        "artifacts": [
            {"role": role, "path": str(path)} for role, path in artifact_specs
        ],
    }
    atomic_publish_json(stage_locator_path(workspace, args.stage), locator)
    envelope_path = stage_envelope_path(workspace, args.stage)
    atomic_publish_json(envelope_path, envelope)
    envelope_identity = relative_identity(
        envelope_path, workspace, f"stage_envelope_{args.stage}"
    )
    receipt = {
        "schema_version": 1,
        "status": "recorded_pass",
        "authority": "downstream_stage_evidence",
        "stage": args.stage,
        "stage_index": index,
        "profile_id": plan["profile"]["profile_id"],
        "pipeline_release": plan["profile"]["pipeline_release"],
        "release_id": plan["profile"]["release_id"],
        "shard_id": plan["profile"]["shard_id"],
        "clip_count": plan["profile"]["expected_clips"],
        "selected_count": plan["profile"]["expected_clips"],
        "stage_input_count": stage_input_count,
        "accepted_count": envelope.get(
            "accepted_count", plan["profile"]["expected_clips"]
        ),
        "rejected_count": envelope.get("rejected_count", 0),
        "data_outcome": envelope["data_outcome"],
        "candidate_manifest_sha256": plan["inputs"]["candidate_manifest"]["sha256"],
        "pipeline_contract_sha256": plan["inputs"]["pipeline_contract"]["sha256"],
        "official_sources_lock_sha256": plan["inputs"]["official_sources_lock"]["sha256"],
        "rectifier_compare10_selection_sha256": plan["inputs"][
            "rectifier_compare10_selection"
        ]["sha256"],
        "upstream_receipt_sha256": upstream_sha256,
        "preparation": preparation,
        "stage_envelope": envelope_identity,
        "envelope": envelope,
        "artifacts": artifacts,
        "safety": ENVELOPE_SAFETY,
    }
    if contains_absolute_path(receipt):
        raise RuntimeError("sealed stage receipt contains an absolute machine path")
    path = receipt_path(workspace, index, args.stage)
    atomic_publish_json(path, receipt)
    result = dict(receipt)
    result["receipt"] = file_identity(path, f"stage_receipt_{args.stage}")
    return result


def finalize_evidence(args: argparse.Namespace) -> dict[str, Any]:
    workspace, plan, _ = load_live_plan(args.evidence_root)
    receipts = validate_receipt_chain(workspace, plan)
    if len(receipts) != len(STAGE_ORDER):
        next_stage = STAGE_ORDER[len(receipts)]
        raise RuntimeError(f"cannot finalize: next unrecorded stage is {next_stage}")
    receipt_identities = [identity for _, identity in receipts]
    qa_receipt = next(
        receipt for receipt, _ in receipts if receipt.get("stage") == "qa_reviewed"
    )
    selected_count = plan["profile"]["expected_clips"]
    accepted_count = require_count(
        qa_receipt.get("accepted_count"), "qa_reviewed.accepted_count", minimum=1
    )
    rejected_count = require_count(
        qa_receipt.get("rejected_count"), "qa_reviewed.rejected_count"
    )
    data_outcome = "pass_with_rejections" if rejected_count else "pass"
    final = {
        "schema_version": 1,
        "status": "pass",
        "authority": "e2e_evidence_index",
        "promotion_authorized": False,
        "promotion_eligible_for_owner_review": False,
        "independent_gate_authority": "retained_by_each_stage_gate",
        "authority_limitation": (
            "this controller indexes immutable gate evidence but does not rerun the "
            "independent payload gates and cannot authorize promotion"
        ),
        "data_outcome": data_outcome,
        "selected_count": selected_count,
        "accepted_count": accepted_count,
        "rejected_count": rejected_count,
        "unresolved_count": 0,
        "profile": plan["profile"],
        "upstream_run_id": plan["upstream_run_id"],
        "candidate_manifest": plan["inputs"]["candidate_manifest"],
        "release_plan": plan["inputs"]["release_plan"],
        "upstream_rectifier_envelope": plan["inputs"]["upstream_envelope"],
        "pipeline_contract": plan["inputs"]["pipeline_contract"],
        "official_sources_lock": plan["inputs"]["official_sources_lock"],
        "rectifier_compare10_selection": plan["inputs"][
            "rectifier_compare10_selection"
        ],
        "stage_order": list(STAGE_ORDER),
        "stage_receipts": receipt_identities,
        "final_stage_receipt_sha256": receipt_identities[-1]["sha256"],
        "safety": {
            "delete_attempted": False,
            "move_attempted": False,
            "cloud_transfer_attempted": False,
            "overwrite_attempted": False,
            "cleanup_mode": "disabled",
            "payload_retry_policy": "runner_receipt_state_machine_without_cleanup",
        },
    }
    if contains_absolute_path(final):
        raise RuntimeError("sealed e2e envelope contains an absolute machine path")
    destination = workspace / "e2e_envelope.json"
    atomic_publish_json(destination, final)
    result = dict(final)
    result["e2e_envelope"] = file_identity(destination, "e2e_envelope")
    return result


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser()
    subparsers = root.add_subparsers(dest="command", required=True)
    initialize = subparsers.add_parser("init")
    initialize.add_argument("--candidates", type=Path, required=True)
    initialize.add_argument("--release-plan", type=Path, required=True)
    initialize.add_argument("--upstream-envelope", type=Path, required=True)
    initialize.add_argument("--evidence-root", type=Path, required=True)
    initialize.add_argument(
        "--payload-workspace",
        type=Path,
        help="optional shared canonical/QA/caption shard workspace to bind at init",
    )
    initialize.add_argument("--pipeline-contract", type=Path, required=True)
    initialize.add_argument(
        "--official-sources-lock", type=Path, default=DEFAULT_OFFICIAL_SOURCES_LOCK
    )
    initialize.set_defaults(handler=init_evidence)

    prepare = subparsers.add_parser("prepare-stage")
    prepare.add_argument("--evidence-root", type=Path, required=True)
    prepare.add_argument("--stage", required=True)
    prepare.add_argument("--payload-workspace", type=Path, required=True)
    prepare.add_argument(
        "--payload-workspace-mode",
        choices=("shared_shard", "external_generation"),
        default="shared_shard",
    )
    prepare.add_argument("--generation-id")
    prepare.set_defaults(handler=prepare_stage)

    record = subparsers.add_parser("record-stage")
    record.add_argument("--evidence-root", type=Path, required=True)
    record.add_argument("--stage", required=True)
    record.add_argument("--payload-workspace", type=Path, required=True)
    record.add_argument(
        "--gate-evidence",
        type=Path,
        required=True,
        help="persisted pure-JSON output from the independent stage gate",
    )
    record.add_argument(
        "--artifact",
        action="append",
        required=True,
        help="repeat logical_role=path; absolute paths are kept only in local non-publish locators",
    )
    record.set_defaults(handler=record_stage)

    finalize = subparsers.add_parser("finalize")
    finalize.add_argument("--evidence-root", type=Path, required=True)
    finalize.set_defaults(handler=finalize_evidence)
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    result = args.handler(args)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
