#!/usr/bin/env python3
"""Adapt immutable rectifier-run evidence into a formal rectification manifest.

This command only reads upstream inputs and creates one previously nonexistent
metadata directory.  It has no retry, overwrite, delete, move, transfer, or
payload-copy operation.  The emitted JSONL records are directly consumable by
``canonicalize_81f.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tomllib
from fractions import Fraction
from pathlib import Path
from typing import Any

from contract_utils import (
    assert_run_workspace,
    atomic_publish_json,
    atomic_publish_text,
    is_within,
    load_pipeline_bundle,
    read_json_snapshot,
    read_jsonl_snapshot,
    read_stable_bytes,
    rectification_record_identity,
    semantic_rectification_manifest_sha256,
    sha256_file,
    validate_identifier,
    validate_release_plan,
)


MODULE_ROOT = Path(__file__).resolve().parent
DEFAULT_OFFICIAL_SOURCES_LOCK = MODULE_ROOT / "config" / "official_sources.lock.json"


def identity_core(identity: dict[str, Any]) -> dict[str, Any]:
    return {"size": int(identity["size"]), "sha256": str(identity["sha256"])}


def sealed_identity(identity: dict[str, Any], *, path: str | None = None) -> dict[str, Any]:
    sealed = {
        key: identity[key]
        for key in ("role", "size", "sha256", "version_first_line")
        if key in identity
    }
    if path is not None:
        sealed["path"] = path
    return sealed


def existing_file(path: Path, label: str) -> Path:
    resolved = path.resolve(strict=True)
    if path.is_symlink() or not resolved.is_file():
        raise RuntimeError(f"{label} must be a non-symlink regular file: {path}")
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
        "path": str(resolved),
        "size": int(after.st_size),
        "sha256": digest,
    }


def require_bound_identity(
    observed: dict[str, Any], expected: Any, label: str
) -> None:
    if not isinstance(expected, dict) or identity_core(observed) != identity_core(expected):
        raise RuntimeError(f"{label} identity does not match its upstream envelope")


def require_declared_identity(identity: Any, label: str) -> dict[str, Any]:
    """Validate an identity embedded in immutable evidence without dereferencing it.

    The fixed-10 run may have been created with a pre-promotion lock at a path
    whose live contents are now the promoted lock.  Dereferencing that old
    locator would therefore be both incorrect and unnecessarily brittle.  The
    immutable evidence SHA is instead chained through the current lock's
    completed-equivalence gate below.
    """

    if not isinstance(identity, dict):
        raise RuntimeError(f"{label} is missing from upstream evidence")
    size = identity.get("size")
    digest = identity.get("sha256")
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise RuntimeError(f"{label}.size must be a non-negative integer")
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise RuntimeError(f"{label}.sha256 must be a lowercase SHA256")
    return identity


def validate_lock_transition(
    *,
    bundle: dict[str, Any],
    implementation: dict[str, Any],
    generation: dict[str, Any],
    comparison: dict[str, Any],
    generation_identity: dict[str, Any],
    comparison_identity: dict[str, Any],
    final_identity: dict[str, Any],
    run_id: str,
    source_contract: dict[str, Any],
    source_contract_identity: dict[str, Any],
) -> dict[str, Any]:
    """Bind pre-promotion run evidence to the current promoted source lock.

    A fixed-10 generation/comparison pair is expected to retain the lock used
    when it ran.  That source-evidence lock is allowed to differ from the
    current lock.  For any implementation not approved directly as official
    upstream source, the current lock must contain exactly one completed gate
    that anchors the old run by run ID and all three immutable evidence hashes.
    """

    source_lock = require_declared_identity(
        generation.get("official_sources_lock"),
        "generation official_sources_lock",
    )
    comparison_source_lock = require_declared_identity(
        comparison.get("official_sources_lock"),
        "comparison official_sources_lock",
    )
    if identity_core(source_lock) != identity_core(comparison_source_lock):
        raise RuntimeError(
            "generation and comparison used different source-evidence locks"
        )

    generation_contract = require_declared_identity(
        generation.get("pipeline_contract"), "generation pipeline_contract"
    )
    comparison_contract = require_declared_identity(
        comparison.get("pipeline_contract"), "comparison pipeline_contract"
    )
    if identity_core(generation_contract) != identity_core(comparison_contract):
        raise RuntimeError("generation and comparison used different pipeline contracts")
    if identity_core(generation_contract) != identity_core(source_contract_identity):
        raise RuntimeError(
            "live source pipeline contract does not match immutable run evidence"
        )
    current_contract = bundle["contract"]
    if (
        source_contract.get("schema_version") != 1
        or source_contract.get("pipeline_release") != bundle["pipeline_release"]
    ):
        raise RuntimeError(
            "source pipeline contract schema/release differs from the current pipeline"
        )
    if source_contract.get("rectification") != current_contract.get("rectification"):
        raise RuntimeError(
            "source/current pipeline contracts differ in the frozen rectification scope"
        )
    changed_sections = sorted(
        key
        for key in set(source_contract) | set(current_contract)
        if source_contract.get(key) != current_contract.get(key)
    )

    current_lock_sha256 = bundle["official_lock_sha256"]
    transition: dict[str, Any] = {
        "source_evidence_lock": sealed_identity(source_lock),
        "source_evidence_lock_sha256": source_lock["sha256"],
        "current_promoted_lock_sha256": current_lock_sha256,
        "source_and_current_lock_same": source_lock["sha256"]
        == current_lock_sha256,
        "validation": "source evidence lock retained; current approval evaluated separately",
        "source_evidence_contract_sha256": source_contract_identity["sha256"],
        "current_pipeline_contract_sha256": bundle["contract_sha256"],
        "source_and_current_contract_same": source_contract_identity["sha256"]
        == bundle["contract_sha256"],
        "contract_transition": {
            "frozen_equal_scope": ["schema_version", "pipeline_release", "rectification"],
            "changed_top_level_sections": changed_sections,
        },
    }

    source_differs = source_lock["sha256"] != current_lock_sha256
    if (
        implementation.get("approval_basis") == "official-upstream-source"
        and not source_differs
    ):
        transition["approval_mode"] = "direct_official_source"
        transition["transition_implementation"] = implementation
        transition["completed_equivalence_gate"] = None
        return transition

    transition_implementation = implementation
    if implementation.get("approval_basis") == "official-upstream-source":
        # A reference-arm adapter can still consume a run created under the
        # old pending lock, but the old->current transition was caused by the
        # candidate promotion.  Bind that candidate triple, not the selected
        # official reference triple, to the completed run-level gate.
        candidate = generation.get("candidate_rectifier")
        if not isinstance(candidate, dict):
            raise RuntimeError(
                "old-to-current lock transition has no candidate implementation evidence"
            )
        candidate_key = (
            candidate.get("lock_entry", {}).get("code_revision"),
            candidate.get("sha256"),
        )
        if candidate.get("lock_entry", {}).get("script_sha256") != candidate.get(
            "sha256"
        ):
            raise RuntimeError(
                "candidate rectifier code hash differs from its source-lock entry"
            )
        approved = {
            (item["code_revision"], item["script_sha256"]): item
            for item in bundle["approved_rectifiers"]
        }
        promoted_candidate = approved.get(candidate_key)
        if (
            promoted_candidate is None
            or candidate.get("lock_entry", {}).get("implementation_id")
            != promoted_candidate["implementation_id"]
        ):
            raise RuntimeError(
                "source/current lock transition is not explained by an approved candidate"
            )
        transition_implementation = promoted_candidate

    lock = bundle.get("official_lock")
    rectification = lock.get("rectification") if isinstance(lock, dict) else None
    gates = (
        rectification.get("completed_equivalence_gates")
        if isinstance(rectification, dict)
        else None
    )
    if not isinstance(gates, list):
        raise RuntimeError(
            "current lock has no completed equivalence-gate history for promoted rectifier"
        )
    matching = [
        gate
        for gate in gates
        if isinstance(gate, dict)
        and gate.get("implementation_id")
        == transition_implementation["implementation_id"]
        and gate.get("code_revision") == transition_implementation["code_revision"]
        and gate.get("script_sha256") == transition_implementation["script_sha256"]
    ]
    if len(matching) != 1:
        raise RuntimeError(
            "promoted rectifier must bind exactly one completed equivalence gate"
        )
    gate = matching[0]
    expected = {
        "status": "passed_and_owner_approved_scoped",
        "run_id": run_id,
        "generation_receipt_sha256": generation_identity["sha256"],
        "comparison_report_sha256": comparison_identity["sha256"],
        "final_envelope_sha256": final_identity["sha256"],
    }
    for field, value in expected.items():
        if gate.get(field) != value:
            raise RuntimeError(
                f"completed equivalence gate {field} does not anchor selected evidence"
            )
    transition["approval_mode"] = "completed_equivalence_gate"
    transition["transition_implementation"] = transition_implementation
    transition["completed_equivalence_gate"] = {
        "implementation_id": transition_implementation["implementation_id"],
        "code_revision": transition_implementation["code_revision"],
        "script_sha256": transition_implementation["script_sha256"],
        **expected,
    }
    return transition


def load_json(path: Path, role: str) -> tuple[dict[str, Any], dict[str, Any]]:
    resolved = existing_file(path, role)
    payload, _ = read_json_snapshot(resolved)
    return payload, file_identity(resolved, role)


def load_source_pipeline_contract(
    path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    resolved = existing_file(path, "source_pipeline_contract")
    before = resolved.stat()
    raw = read_stable_bytes(resolved)
    payload = tomllib.loads(raw.decode("utf-8"))
    after = resolved.stat()
    fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns")
    if any(getattr(before, field) != getattr(after, field) for field in fields):
        raise RuntimeError("source pipeline contract changed while reading")
    identity = {
        "role": "source_pipeline_contract",
        "path": str(resolved),
        "size": int(after.st_size),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    return payload, identity


def resolve_tool(binary: str) -> tuple[Path, dict[str, Any]]:
    resolved = existing_file(Path(shutil.which(binary) or binary), "ffprobe")
    completed = subprocess.run(
        [str(resolved), "-version"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    identity = file_identity(resolved, "ffprobe")
    identity["version_first_line"] = completed.stdout.splitlines()[0]
    return resolved, identity


def probe_video(path: Path, ffprobe: Path) -> dict[str, Any]:
    payload = json.loads(
        subprocess.run(
            [
                str(ffprobe),
                "-v",
                "error",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,avg_frame_rate,nb_frames,nb_read_frames,time_base",
                "-show_entries",
                "frame=best_effort_timestamp",
                "-of",
                "json",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=600,
        ).stdout
    )
    streams = payload.get("streams", [])
    if len(streams) != 1:
        raise RuntimeError(f"expected one video stream: {path}")
    stream = streams[0]
    time_base = Fraction(stream.get("time_base") or "0/1")
    if time_base <= 0:
        raise RuntimeError(f"invalid video time_base: {path}")
    pts = [
        str(Fraction(integer_timestamp(item.get("best_effort_timestamp"), "video PTS")) * time_base)
        for item in payload.get("frames", [])
    ]
    frames = int(stream.get("nb_read_frames") or stream.get("nb_frames") or 0)
    if frames != len(pts):
        raise RuntimeError(f"frame/PTS count mismatch: {path}")
    return {
        "width": int(stream.get("width") or 0),
        "height": int(stream.get("height") or 0),
        "fps": str(Fraction(stream.get("avg_frame_rate") or "0/1")),
        "decoded_frames": frames,
        "pts": pts,
        "pts_sha256": hashlib.sha256("\n".join(pts).encode("ascii")).hexdigest(),
        "first_pts": pts[0] if pts else None,
        "last_pts": pts[-1] if pts else None,
    }


def validate_live_native(
    path: Path,
    declared: dict[str, Any],
    ffprobe: Path,
    *,
    expected_frames: int,
    label: str,
) -> dict[str, Any]:
    live_identity = file_identity(path, label)
    require_bound_identity(live_identity, declared, label)
    structure = probe_video(path, ffprobe)
    expected = {
        "width": 832,
        "height": 480,
        "fps": "30",
        "decoded_frames": expected_frames,
    }
    for field, value in expected.items():
        if structure[field] != value:
            raise RuntimeError(
                f"{label} native structure mismatch: {field}={structure[field]!r}, expected={value!r}"
            )
    required_pts = [Fraction(index, 30) for index in range(expected_frames)]
    if [Fraction(value) for value in structure["pts"]] != required_pts:
        raise RuntimeError(f"{label} does not use the exact i/30 PTS grid")
    return {
        "path": str(path.resolve(strict=True)),
        "size": live_identity["size"],
        "sha256": live_identity["sha256"],
        "decoded_frames": structure["decoded_frames"],
        "pts_sha256": structure["pts_sha256"],
        "first_pts": structure["first_pts"],
        "last_pts": structure["last_pts"],
    }


def integer_timestamp(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise RuntimeError(f"{label} is not an integer timestamp")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.lstrip("-").isdigit():
        return int(value)
    raise RuntimeError(f"{label} is not an integer timestamp: {value!r}")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    atomic_publish_text(
        path,
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
        ),
    )


def sealed_rectification_receipt(record: dict[str, Any]) -> dict[str, Any]:
    """Keep provenance/hash evidence while externalizing machine locators."""

    sealed = json.loads(json.dumps(record, ensure_ascii=False))
    for field in ("npz", "left", "right"):
        payload = sealed.get(field)
        if isinstance(payload, dict):
            payload.pop("path", None)
    sealed["locator"] = {
        "status": "local_only_non_publish",
        "manifest_role": "rectification_manifest.jsonl",
        "lookup_key": record["clip_id"],
    }
    return sealed


def ensure_disjoint_output(output_dir: Path, upstream_roots: list[Path]) -> None:
    for root in upstream_roots:
        if is_within(output_dir, root) or is_within(root, output_dir):
            raise RuntimeError(f"adapter output overlaps upstream evidence root: {root}")


def build(args: argparse.Namespace) -> dict[str, Any]:
    bundle = load_pipeline_bundle(args.pipeline_contract, args.official_sources_lock)
    source_contract, source_contract_identity = load_source_pipeline_contract(
        args.source_pipeline_contract
    )
    current_lock_identity = file_identity(
        args.official_sources_lock, "current_promoted_official_sources_lock"
    )
    if current_lock_identity["sha256"] != bundle["official_lock_sha256"]:
        raise RuntimeError("current official-source lock changed while loading")
    args.release_id = validate_identifier(args.release_id, "release_id")
    args.shard_id = validate_identifier(args.shard_id, "shard_id")
    if args.arm not in {"reference", "candidate"}:
        raise RuntimeError("arm must be reference or candidate")

    candidates_path = existing_file(args.candidates, "candidate manifest")
    generation, generation_identity = load_json(
        args.generation_receipt, "rectifier_generation_receipt"
    )
    comparison, comparison_identity = load_json(
        args.comparison_report, "rectifier_comparison_report"
    )
    final, final_identity = load_json(args.final_envelope, "rectifier_final_envelope")
    if final.get("schema_version") != 1 or final.get("status") != "pass":
        raise RuntimeError("upstream final envelope is not a passing schema-v1 envelope")
    if final.get("authority") != "sole_promotion_authority":
        raise RuntimeError("upstream envelope is not the reviewed evidence authority")
    if final.get("promotion_authorized") is not False:
        raise RuntimeError("upstream envelope unexpectedly claims automatic promotion")
    if generation.get("schema_version") != 1 or generation.get("status") != "generated":
        raise RuntimeError("upstream generation receipt is not generated")
    run_id = validate_identifier(generation.get("run_id"), "generation.run_id")
    if final.get("run_id") != run_id or comparison.get("generation_run_id") != run_id:
        raise RuntimeError("upstream run IDs do not match")
    require_bound_identity(generation_identity, final.get("generation_receipt"), "generation")
    require_bound_identity(comparison_identity, final.get("comparison_report"), "comparison")
    if comparison.get("schema_version") != 3 or comparison.get("status") != "pass":
        raise RuntimeError("upstream exact comparison did not pass")
    require_bound_identity(
        generation_identity,
        comparison.get("generation_evidence"),
        "comparison generation evidence",
    )

    candidates, candidate_sha256 = read_jsonl_snapshot(candidates_path)
    expected_count = args.expected_clips or len(candidates)
    if expected_count <= 0 or len(candidates) != expected_count:
        raise RuntimeError(
            f"candidate count {len(candidates)} differs from expected {expected_count}"
        )
    plan_binding = validate_release_plan(
        args.release_plan,
        candidates_path,
        bundle["pipeline_release"],
        args.release_id,
        args.shard_id,
        bundle["contract_sha256"],
        bundle["official_lock_sha256"],
        bundle["contract"],
    )
    if plan_binding["shard_manifest_sha256"] != candidate_sha256:
        raise RuntimeError("candidate manifest differs from release-plan shard binding")
    candidate_ids: list[str] = []
    candidate_by_id: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(candidates):
        clip_id = validate_identifier(row.get("clip_id"), f"candidate[{index}].clip_id")
        validate_identifier(row.get("video_id"), f"candidate[{index}].video_id")
        if clip_id in candidate_by_id:
            raise RuntimeError(f"duplicate candidate clip_id: {clip_id}")
        candidate_ids.append(clip_id)
        candidate_by_id[clip_id] = row

    selected_key = f"{args.arm}_rectifier"
    selected = generation.get(selected_key)
    if not isinstance(selected, dict):
        raise RuntimeError(f"generation receipt has no {selected_key}")
    require_bound_identity(selected, final.get(selected_key), f"final {selected_key}")
    approved = {
        (item["code_revision"], item["script_sha256"]): item
        for item in bundle["approved_rectifiers"]
    }
    implementation_key = (
        selected.get("lock_entry", {}).get("code_revision"),
        selected.get("sha256"),
    )
    if selected.get("lock_entry", {}).get("script_sha256") != selected.get("sha256"):
        raise RuntimeError(
            f"selected {args.arm} rectifier code hash differs from its source-lock entry"
        )
    implementation = approved.get(implementation_key)
    if implementation is None:
        raise RuntimeError(
            f"selected {args.arm} implementation is not approved by the current lock"
        )
    if selected.get("lock_entry", {}).get("implementation_id") != implementation[
        "implementation_id"
    ]:
        raise RuntimeError("selected rectifier implementation ID differs from lock")
    lock_transition = validate_lock_transition(
        bundle=bundle,
        implementation=implementation,
        generation=generation,
        comparison=comparison,
        generation_identity=generation_identity,
        comparison_identity=comparison_identity,
        final_identity=final_identity,
        run_id=run_id,
        source_contract=source_contract,
        source_contract_identity=source_contract_identity,
    )

    input_rows = generation.get("input_snapshot_before")
    pair_rows = generation.get("final_eye_pairs")
    result_rows = comparison.get("results")
    if not all(isinstance(value, list) for value in (input_rows, pair_rows, result_rows)):
        raise RuntimeError("upstream evidence is missing inputs, final pairs, or comparison rows")
    inputs = {item.get("clip_id"): item for item in input_rows}
    results = {item.get("clip_id"): item for item in result_rows}
    pairs = {
        (item.get("clip_id"), item.get("eye")): item for item in pair_rows
    }
    if len(inputs) != expected_count or len(results) != expected_count or len(pairs) != expected_count * 2:
        raise RuntimeError("upstream evidence scope differs from the candidate manifest")

    ffprobe, ffprobe_identity = resolve_tool(args.ffprobe)
    records: list[dict[str, Any]] = []
    receipt_identities: list[dict[str, Any]] = []
    output_dir = args.output_dir
    receipts_dir = output_dir / "receipts"
    for clip_id in candidate_ids:
        candidate = candidate_by_id[clip_id]
        input_row = inputs.get(clip_id)
        result = results.get(clip_id)
        if not isinstance(input_row, dict) or not isinstance(result, dict):
            raise RuntimeError(f"missing upstream evidence for {clip_id}")
        if input_row.get("video_id") != candidate["video_id"] or result.get("video_id") != candidate[
            "video_id"
        ]:
            raise RuntimeError(f"upstream video_id mismatch for {clip_id}")
        if result.get("decoded_exact") is not True:
            raise RuntimeError(f"upstream decoded comparison did not pass for {clip_id}")
        npz_identity = input_row.get("npz")
        npz_semantics = input_row.get("npz_semantics")
        if not isinstance(npz_identity, dict) or not isinstance(npz_semantics, dict):
            raise RuntimeError(f"missing NPZ evidence for {clip_id}")
        npz_path = Path(str(npz_identity.get("path", "")))
        live_npz = file_identity(npz_path, f"npz:{clip_id}")
        require_bound_identity(live_npz, npz_identity, f"NPZ {clip_id}")
        if npz_semantics.get("normalized_video_id") != candidate["video_id"]:
            raise RuntimeError(f"NPZ video_id mismatch for {clip_id}")
        timestamp_count = npz_semantics.get("timestamp_count")
        if isinstance(timestamp_count, bool) or not isinstance(timestamp_count, int) or timestamp_count < 81:
            raise RuntimeError(f"invalid NPZ timestamp count for {clip_id}")
        first_timestamp = integer_timestamp(
            npz_semantics.get("first_timestamp"), f"{clip_id}.first_timestamp"
        )
        last_timestamp = integer_timestamp(
            npz_semantics.get("last_timestamp"), f"{clip_id}.last_timestamp"
        )

        eyes: dict[str, dict[str, Any]] = {}
        live_paths: dict[str, Path] = {}
        for eye in ("left", "right"):
            pair = pairs.get((clip_id, eye))
            eye_result = result.get("eyes", {}).get(eye)
            if not isinstance(pair, dict) or not isinstance(eye_result, dict):
                raise RuntimeError(f"missing {eye} evidence for {clip_id}")
            declared = pair.get(args.arm)
            comparison_declared = eye_result.get(f"{args.arm}_input")
            if not isinstance(declared, dict) or eye_result.get("decoded_exact") is not True:
                raise RuntimeError(f"upstream {eye} did not compare exact for {clip_id}")
            require_bound_identity(declared, comparison_declared, f"comparison {clip_id}/{eye}")
            path = Path(str(declared.get("path", "")))
            eyes[eye] = validate_live_native(
                path,
                declared,
                ffprobe,
                expected_frames=timestamp_count,
                label=f"{args.arm}:{clip_id}:{eye}",
            )
            live_paths[eye] = path.resolve(strict=True)
        if os.path.samefile(live_paths["left"], live_paths["right"]):
            raise RuntimeError(f"rectified eyes are the same file: {clip_id}")
        if eyes["left"]["sha256"] == eyes["right"]["sha256"]:
            raise RuntimeError(f"rectified eyes are byte-identical: {clip_id}")
        for field in ("decoded_frames", "pts_sha256", "first_pts", "last_pts"):
            if eyes["left"][field] != eyes["right"][field]:
                raise RuntimeError(f"rectified eye timing mismatch for {clip_id}: {field}")

        record = {
            "schema_version": 1,
            "pipeline_release": bundle["pipeline_release"],
            "release_id": args.release_id,
            "shard_id": args.shard_id,
            "clip_id": clip_id,
            "video_id": candidate["video_id"],
            "status": "verified_existing",
            "implementation_id": implementation["implementation_id"],
            "official_code_revision": implementation["code_revision"],
            "rectifier_sha256": implementation["script_sha256"],
            "upstream_run_id": run_id,
            "upstream_final_envelope_sha256": final_identity["sha256"],
            "upstream_generation_receipt_sha256": generation_identity["sha256"],
            "upstream_comparison_report_sha256": comparison_identity["sha256"],
            "source_evidence_lock_sha256": lock_transition[
                "source_evidence_lock_sha256"
            ],
            "current_promoted_lock_sha256": lock_transition[
                "current_promoted_lock_sha256"
            ],
            "source_evidence_contract_sha256": lock_transition[
                "source_evidence_contract_sha256"
            ],
            "current_pipeline_contract_sha256": lock_transition[
                "current_pipeline_contract_sha256"
            ],
            "npz": {
                "path": str(npz_path.resolve(strict=True)),
                "raw_video_id": candidate["video_id"],
                "timestamp_count": timestamp_count,
                "first_timestamp_us": first_timestamp,
                "last_timestamp_us": last_timestamp,
                "timestamp_span_us": last_timestamp - first_timestamp,
                "timestamps_dtype": npz_semantics.get("timestamps_dtype"),
                "timestamps_shape": npz_semantics.get("timestamps_shape"),
                "timestamps_bytes_sha256": npz_semantics.get("timestamps_bytes_sha256"),
                "timestamps_values_sha256": npz_semantics.get("timestamps_values_sha256"),
                "sha256": live_npz["sha256"],
                "size": live_npz["size"],
            },
            "left": eyes["left"],
            "right": eyes["right"],
        }
        # Exercise the exact semantic projection consumed downstream before publish.
        rectification_record_identity(record)
        receipt_path = receipts_dir / f"{clip_id}.json"
        atomic_publish_json(receipt_path, sealed_rectification_receipt(record))
        receipt_identities.append(file_identity(receipt_path, f"rectification_receipt:{clip_id}"))
        records.append(record)

    require_bound_identity(
        file_identity(
            args.official_sources_lock, "current_promoted_official_sources_lock"
        ),
        current_lock_identity,
        "current promoted official-source lock",
    )
    require_bound_identity(
        file_identity(args.source_pipeline_contract, "source_pipeline_contract"),
        source_contract_identity,
        "source pipeline contract",
    )
    manifest_path = output_dir / "rectification_manifest.jsonl"
    write_jsonl(manifest_path, records)
    manifest_identity = file_identity(manifest_path, "rectification_manifest")
    semantic_sha256 = semantic_rectification_manifest_sha256(records)
    receipts_aggregate_sha256 = hashlib.sha256(
        json.dumps(
            [identity_core(item) for item in receipt_identities],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    summary = {
        "schema_version": 1,
        "stage": "rectification",
        "status": "pass",
        "pipeline_release": bundle["pipeline_release"],
        "release_id": args.release_id,
        "shard_id": args.shard_id,
        "selected_arm": args.arm,
        "implementation": implementation,
        "rectified_count": expected_count,
        "candidate_manifest_sha256": candidate_sha256,
        "pipeline_contract_sha256": bundle["contract_sha256"],
        "official_sources_lock_sha256": bundle["official_lock_sha256"],
        "source_evidence_lock_sha256": lock_transition[
            "source_evidence_lock_sha256"
        ],
        "current_promoted_lock_sha256": lock_transition[
            "current_promoted_lock_sha256"
        ],
        "source_evidence_contract_sha256": lock_transition[
            "source_evidence_contract_sha256"
        ],
        "current_pipeline_contract_sha256": lock_transition[
            "current_pipeline_contract_sha256"
        ],
        "lock_transition": lock_transition,
        "upstream_final_envelope": sealed_identity(final_identity),
        "upstream_generation_receipt": sealed_identity(generation_identity),
        "upstream_comparison_report": sealed_identity(comparison_identity),
        "release_plan_sha256": plan_binding["release_plan_sha256"],
        "acceptance_profile": plan_binding["acceptance_profile"],
        "manifest": sealed_identity(manifest_identity),
        "semantic_rectification_manifest_sha256": semantic_sha256,
        "receipt_count": len(receipt_identities),
        "rectification_receipts_aggregate_sha256": receipts_aggregate_sha256,
        "ffprobe": sealed_identity(ffprobe_identity),
    }
    summary_path = output_dir / "rectification_adapter_summary.json"
    atomic_publish_json(summary_path, summary)
    summary_identity = file_identity(summary_path, "rectification_adapter_summary")
    stage_envelope = {
        "schema_version": 1,
        "stage": "rectification",
        "status": "pass",
        "pipeline_release": bundle["pipeline_release"],
        "release_id": args.release_id,
        "shard_id": args.shard_id,
        "clip_count": expected_count,
        "rectified_count": expected_count,
        "candidate_manifest_sha256": candidate_sha256,
        "pipeline_contract_sha256": bundle["contract_sha256"],
        "official_sources_lock_sha256": bundle["official_lock_sha256"],
        "source_evidence_lock_sha256": lock_transition[
            "source_evidence_lock_sha256"
        ],
        "current_promoted_lock_sha256": lock_transition[
            "current_promoted_lock_sha256"
        ],
        "source_evidence_contract_sha256": lock_transition[
            "source_evidence_contract_sha256"
        ],
        "current_pipeline_contract_sha256": lock_transition[
            "current_pipeline_contract_sha256"
        ],
        "lock_transition": lock_transition,
        "release_plan_sha256": plan_binding["release_plan_sha256"],
        "acceptance_profile": plan_binding["acceptance_profile"],
        "upstream_receipt_sha256": final_identity["sha256"],
        "selected_arm": args.arm,
        "implementation": implementation,
        "artifacts": [
            sealed_identity(manifest_identity, path=manifest_path.name),
            sealed_identity(summary_identity, path=summary_path.name),
        ],
        "safety": {
            "delete_attempted": False,
            "move_attempted": False,
            "cloud_transfer_attempted": False,
            "overwrite_allowed": False,
        },
    }
    atomic_publish_json(output_dir / "stage_envelope.json", stage_envelope)
    return stage_envelope


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--generation-receipt", type=Path, required=True)
    parser.add_argument("--comparison-report", type=Path, required=True)
    parser.add_argument("--final-envelope", type=Path, required=True)
    parser.add_argument("--release-plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--release-id", required=True)
    parser.add_argument("--shard-id", required=True)
    parser.add_argument("--arm", choices=("reference", "candidate"), required=True)
    parser.add_argument("--expected-clips", type=int, default=0)
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--source-pipeline-contract", type=Path, required=True)
    parser.add_argument("--pipeline-contract", type=Path, required=True)
    parser.add_argument(
        "--official-sources-lock", type=Path, default=DEFAULT_OFFICIAL_SOURCES_LOCK
    )
    args = parser.parse_args(argv)

    bundle = load_pipeline_bundle(args.pipeline_contract, args.official_sources_lock)
    args.output_dir = assert_run_workspace(args.output_dir, bundle["protected_roots"])
    if args.output_dir.exists() or args.output_dir.is_symlink():
        raise RuntimeError(f"adapter output directory must not exist: {args.output_dir}")
    ensure_disjoint_output(
        args.output_dir,
        [
            args.generation_receipt.resolve(strict=True).parent,
            args.comparison_report.resolve(strict=True).parent,
            args.final_envelope.resolve(strict=True).parent,
            args.release_plan.resolve(strict=True).parent,
        ],
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    try:
        result = build(args)
    except BaseException as error:
        failure = {
            "schema_version": 1,
            "stage": "rectification_adapter",
            "status": "failed_preserved",
            "error_type": type(error).__name__,
            "error": str(error),
            "output_preserved": str(args.output_dir),
            "cleanup_attempted": False,
            "move_attempted": False,
            "cloud_transfer_attempted": False,
        }
        try:
            atomic_publish_json(args.output_dir / "failure.json", failure)
        except BaseException:
            pass
        raise
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
