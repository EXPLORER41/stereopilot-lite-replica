#!/usr/bin/env python3
"""Strict two-arm comparison of canonical Stereo4D outputs.

Both arms must be independently materialized canonical workspaces for the same
frozen release-plan shard.  Saved gate JSON is evidence, not a substitute for
this comparison: every live output is re-hashed, re-probed, decoded to RGB24,
and compared with ``numpy.array_equal`` frame by frame.

The report is immutable and pathless.  It records roles, sizes, hashes, and
tool versions, but never absolute machine paths.  This command has no delete,
move, upload, payload-copy, or overwrite operation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, BinaryIO

import numpy as np

from contract_utils import (
    atomic_publish_json,
    is_within,
    load_pipeline_bundle,
    read_json_snapshot,
    read_jsonl_snapshot,
    reject_existing_symlink_ancestry,
    require_contained,
    sha256_file,
    validate_identifier,
    validate_release_plan,
    verify_workspace_identity,
)
from downstream_evidence import derive_execution_profile, validate_profile


MODULE_ROOT = Path(__file__).resolve().parent
DEFAULT_OFFICIAL_SOURCES_LOCK = MODULE_ROOT / "config" / "official_sources.lock.json"
CANONICALIZER = MODULE_ROOT / "canonicalize_81f.py"
CANONICAL_GATE = MODULE_ROOT / "check_canonical_gate.py"
WIDTH = 832
HEIGHT = 480
FPS = Fraction(16, 1)
FRAMES = 81
PHYSICAL_CONTRACT = {"width": WIDTH, "height": HEIGHT, "fps": 16, "frames": FRAMES}


def existing_file(path: Path, label: str) -> Path:
    reject_existing_symlink_ancestry(path.parent, label)
    if path.is_symlink():
        raise RuntimeError(f"{label} may not be a symlink: {path}")
    resolved = path.resolve(strict=True)
    if not resolved.is_file():
        raise RuntimeError(f"{label} must be a regular file: {path}")
    return resolved


def existing_workspace(path: Path, label: str) -> Path:
    reject_existing_symlink_ancestry(path, label)
    if path.is_symlink():
        raise RuntimeError(f"{label} may not be a symlink: {path}")
    resolved = path.resolve(strict=True)
    if not resolved.is_dir():
        raise RuntimeError(f"{label} must be a directory: {path}")
    return resolved


def file_identity(path: Path, role: str) -> dict[str, Any]:
    resolved = existing_file(path, role)
    before = resolved.stat()
    digest = sha256_file(resolved)
    after = resolved.stat()
    fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns")
    if any(getattr(before, field) != getattr(after, field) for field in fields):
        raise RuntimeError(f"{role} changed while hashing")
    return {"role": role, "size": int(after.st_size), "sha256": digest}


def require_identity(path: Path, declared: Any, role: str) -> dict[str, Any]:
    live = file_identity(path, role)
    if not isinstance(declared, dict) or any(
        declared.get(field) != live[field] for field in ("size", "sha256")
    ):
        raise RuntimeError(f"{role} live identity differs from immutable evidence")
    return live


def load_json(path: Path, role: str) -> tuple[dict[str, Any], dict[str, Any]]:
    resolved = existing_file(path, role)
    payload, _ = read_json_snapshot(resolved)
    return payload, file_identity(resolved, role)


def canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def resolve_tool(binary: str, role: str) -> tuple[Path, dict[str, Any]]:
    located = Path(shutil.which(binary) or binary).resolve(strict=True)
    resolved = existing_file(located, role)
    completed = subprocess.run(
        [str(resolved), "-version"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    identity = file_identity(resolved, role)
    lines = completed.stdout.splitlines()
    if not lines:
        raise RuntimeError(f"{role} returned no version identity")
    identity["version_first_line"] = lines[0]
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
        raise RuntimeError("canonical output must contain exactly one video stream")
    stream = streams[0]
    time_base = Fraction(stream.get("time_base") or "0/1")
    pts = [
        str(Fraction(int(frame["best_effort_timestamp"])) * time_base)
        for frame in payload.get("frames", [])
    ]
    decoded_frames = int(stream.get("nb_read_frames") or stream.get("nb_frames") or 0)
    if decoded_frames != len(pts):
        raise RuntimeError("canonical frame count differs from its PTS count")
    return {
        "width": int(stream.get("width") or 0),
        "height": int(stream.get("height") or 0),
        "fps": str(Fraction(stream.get("avg_frame_rate") or "0/1")),
        "frames": decoded_frames,
        "pts": pts,
        "pts_sha256": hashlib.sha256("\n".join(pts).encode("ascii")).hexdigest(),
    }


def read_exact(stream: BinaryIO, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def start_rgb_decoder(path: Path, ffmpeg: Path) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [
            str(ffmpeg),
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def compare_canonical_pair(
    reference: Path, candidate: Path, ffmpeg: Path, ffprobe: Path
) -> dict[str, Any]:
    reference_identity = file_identity(reference, "reference_canonical_output")
    candidate_identity = file_identity(candidate, "candidate_canonical_output")
    reference_info = probe_video(reference, ffprobe)
    candidate_info = probe_video(candidate, ffprobe)
    expected_structure = {
        "width": WIDTH,
        "height": HEIGHT,
        "fps": str(FPS),
        "frames": FRAMES,
    }
    for role, info in (("reference", reference_info), ("candidate", candidate_info)):
        for field, expected in expected_structure.items():
            if info.get(field) != expected:
                raise RuntimeError(
                    f"{role} canonical structure mismatch: {field}={info.get(field)!r}, "
                    f"expected={expected!r}"
                )
    required_pts = [Fraction(index, 16) for index in range(FRAMES)]
    reference_pts = [Fraction(value) for value in reference_info["pts"]]
    candidate_pts = [Fraction(value) for value in candidate_info["pts"]]
    if reference_pts != required_pts or candidate_pts != required_pts:
        raise RuntimeError("canonical PTS grid must be exactly i/16 for i=0..80")

    frame_bytes = WIDTH * HEIGHT * 3
    reference_process = start_rgb_decoder(reference, ffmpeg)
    candidate_process = start_rgb_decoder(candidate, ffmpeg)
    if reference_process.stdout is None or candidate_process.stdout is None:
        raise AssertionError("RGB24 decoder stdout pipe was not created")
    exact_frames = 0
    differing_values = 0
    total_abs_difference = 0
    maximum_abs_difference = 0
    reference_frame_hashes: list[str] = []
    candidate_frame_hashes: list[str] = []
    for frame_index in range(FRAMES):
        reference_bytes = read_exact(reference_process.stdout, frame_bytes)
        candidate_bytes = read_exact(candidate_process.stdout, frame_bytes)
        if len(reference_bytes) != frame_bytes or len(candidate_bytes) != frame_bytes:
            raise RuntimeError(f"short RGB24 decode at canonical frame {frame_index}")
        reference_frame_hashes.append(hashlib.sha256(reference_bytes).hexdigest())
        candidate_frame_hashes.append(hashlib.sha256(candidate_bytes).hexdigest())
        reference_frame = np.frombuffer(reference_bytes, dtype=np.uint8).reshape(
            HEIGHT, WIDTH, 3
        )
        candidate_frame = np.frombuffer(candidate_bytes, dtype=np.uint8).reshape(
            HEIGHT, WIDTH, 3
        )
        frame_exact = bool(np.array_equal(reference_frame, candidate_frame))
        exact_frames += int(frame_exact)
        if not frame_exact:
            difference = np.abs(
                reference_frame.astype(np.int16) - candidate_frame.astype(np.int16)
            )
            differing_values += int(np.count_nonzero(difference))
            total_abs_difference += int(difference.sum(dtype=np.int64))
            maximum_abs_difference = max(
                maximum_abs_difference, int(difference.max(initial=0))
            )
    if read_exact(reference_process.stdout, 1) or read_exact(candidate_process.stdout, 1):
        raise RuntimeError("canonical decoder produced more than 81 frames")
    reference_stderr = (
        reference_process.stderr.read() if reference_process.stderr else b""
    ).decode("utf-8", errors="replace")
    candidate_stderr = (
        candidate_process.stderr.read() if candidate_process.stderr else b""
    ).decode("utf-8", errors="replace")
    reference_code = reference_process.wait()
    candidate_code = candidate_process.wait()
    if (
        reference_code != 0
        or candidate_code != 0
        or reference_stderr.strip()
        or candidate_stderr.strip()
    ):
        raise RuntimeError(
            "canonical RGB24 decode failed: "
            f"reference={reference_code}/{reference_stderr[-1000:]}, "
            f"candidate={candidate_code}/{candidate_stderr[-1000:]}"
        )
    require_identity(reference, reference_identity, "reference_canonical_output")
    require_identity(candidate, candidate_identity, "candidate_canonical_output")
    total_values = FRAMES * frame_bytes
    return {
        "reference_input": reference_identity,
        "candidate_input": candidate_identity,
        "structure": expected_structure,
        "pts_equal_and_expected": True,
        "pts_sha256": reference_info["pts_sha256"],
        "exact_frame_count": exact_frames,
        "decoded_exact": exact_frames == FRAMES,
        "differing_rgb_values": differing_values,
        "mae": total_abs_difference / total_values,
        "max_abs_diff": maximum_abs_difference,
        "reference_decoded_sequence_sha256": hashlib.sha256(
            "\n".join(reference_frame_hashes).encode("ascii")
        ).hexdigest(),
        "candidate_decoded_sequence_sha256": hashlib.sha256(
            "\n".join(candidate_frame_hashes).encode("ascii")
        ).hexdigest(),
    }


def safe_relative_file(workspace: Path, role_value: Any, label: str) -> Path:
    if not isinstance(role_value, str) or not role_value:
        raise RuntimeError(f"{label} must be a non-empty relative POSIX path")
    role = PurePosixPath(role_value)
    if role.is_absolute() or ".." in role.parts or "." in role.parts:
        raise RuntimeError(f"{label} is not a safe relative POSIX path")
    unresolved = workspace / Path(*role.parts)
    resolved = existing_file(unresolved, label)
    require_contained(resolved, workspace, label)
    return resolved


def expected_workspace_identity(
    bundle: dict[str, Any], profile: dict[str, Any], plan_binding: dict[str, str]
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "pipeline_release": bundle["pipeline_release"],
        "release_id": profile["release_id"],
        "shard_id": profile["shard_id"],
        "pipeline_contract_sha256": bundle["contract_sha256"],
        "official_sources_lock_sha256": bundle["official_lock_sha256"],
        **plan_binding,
    }


def validate_gate_evidence(
    gate: dict[str, Any],
    expected_clips: int,
    candidate_sha256: str,
    manifest_sha256: str,
    rectification_sha256: str,
) -> None:
    if contains_absolute_path(gate):
        raise RuntimeError("saved canonical gate evidence contains an absolute path")
    expected = {
        "status": "pass",
        "clip_count": expected_clips,
        "physical_contract": PHYSICAL_CONTRACT,
        "candidate_manifest_sha256": candidate_sha256,
        "rectification_manifest_sha256": rectification_sha256,
        "canonical_manifest_sha256": manifest_sha256,
    }
    for field, value in expected.items():
        if gate.get(field) != value:
            raise RuntimeError(f"saved canonical gate evidence mismatch for {field}")


def validate_summary(
    summary: dict[str, Any],
    bundle: dict[str, Any],
    profile: dict[str, Any],
    plan_binding: dict[str, str],
    candidate_sha256: str,
    manifest_sha256: str,
) -> str:
    expected = {
        "schema_version": 1,
        "pipeline_release": bundle["pipeline_release"],
        "release_id": profile["release_id"],
        "shard_id": profile["shard_id"],
        "selected_count": profile["expected_clips"],
        "successful_count": profile["expected_clips"],
        "failed_count": 0,
        "physical_contract": PHYSICAL_CONTRACT,
        "candidate_manifest_sha256": candidate_sha256,
        "canonical_manifest_sha256": manifest_sha256,
        "pipeline_contract_sha256": bundle["contract_sha256"],
        "official_sources_lock_sha256": bundle["official_lock_sha256"],
        "release_plan_sha256": plan_binding["release_plan_sha256"],
        "shard_manifest_sha256": plan_binding["shard_manifest_sha256"],
        "status": "complete",
    }
    for field, value in expected.items():
        if summary.get(field) != value:
            raise RuntimeError(f"canonical summary mismatch for {field}")
    rectification_sha256 = summary.get("rectification_manifest_sha256")
    if not isinstance(rectification_sha256, str) or len(rectification_sha256) != 64:
        raise RuntimeError("canonical summary has no rectification manifest identity")
    for field in ("config_sha256", "contract_hash"):
        value = summary.get(field)
        if not isinstance(value, str) or len(value) != 64:
            raise RuntimeError(f"canonical summary has no valid {field}")
    expected_contract_hash = hashlib.sha256(
        "\0".join(
            (
                summary["config_sha256"],
                candidate_sha256,
                rectification_sha256,
            )
        ).encode("ascii")
    ).hexdigest()
    if summary["contract_hash"] != expected_contract_hash:
        raise RuntimeError("canonical summary contract_hash does not bind its three inputs")
    return rectification_sha256


def validate_arm(
    *,
    arm: str,
    workspace: Path,
    manifest_path: Path,
    summary_path: Path,
    gate_path: Path,
    candidates: list[dict[str, Any]],
    candidate_sha256: str,
    profile: dict[str, Any],
    plan_binding: dict[str, str],
    bundle: dict[str, Any],
    ffmpeg_identity: dict[str, Any],
    ffprobe_identity: dict[str, Any],
) -> dict[str, Any]:
    workspace = existing_workspace(workspace, f"{arm}_canonical_workspace")
    workspace_identity = expected_workspace_identity(bundle, profile, plan_binding)
    verify_workspace_identity(workspace, workspace_identity)
    workspace_marker = file_identity(
        workspace / "workspace_identity.json", f"{arm}_workspace_identity"
    )
    canonical_root = workspace / "artifacts" / bundle["contract"]["canonical"][
        "output_directory_name"
    ]
    if not canonical_root.is_dir() or canonical_root.is_symlink():
        raise RuntimeError(f"{arm} canonical artifact root is missing or symlinked")

    manifest_path = existing_file(manifest_path, f"{arm}_canonical_manifest")
    summary_path = existing_file(summary_path, f"{arm}_canonical_summary")
    gate_path = existing_file(gate_path, f"{arm}_canonical_gate_evidence")
    expected_manifest_path = (workspace / "manifests" / "canonical_manifest.jsonl").resolve()
    expected_summary_path = (workspace / "manifests" / "canonical_summary.json").resolve()
    if manifest_path != expected_manifest_path or summary_path != expected_summary_path:
        raise RuntimeError(f"{arm} manifest/summary are not the canonical workspace roles")
    require_contained(gate_path, workspace, f"{arm} saved canonical gate evidence")

    rows, manifest_sha256 = read_jsonl_snapshot(manifest_path)
    manifest_identity = file_identity(manifest_path, f"{arm}_canonical_manifest")
    summary, summary_identity = load_json(summary_path, f"{arm}_canonical_summary")
    rectification_sha256 = validate_summary(
        summary,
        bundle,
        profile,
        plan_binding,
        candidate_sha256,
        manifest_sha256,
    )
    gate, gate_identity = load_json(gate_path, f"{arm}_canonical_gate_evidence")
    validate_gate_evidence(
        gate,
        profile["expected_clips"],
        candidate_sha256,
        manifest_sha256,
        rectification_sha256,
    )
    candidate_ids = [row["clip_id"] for row in candidates]
    row_ids = [validate_identifier(row.get("clip_id"), f"{arm}.clip_id") for row in rows]
    if row_ids != candidate_ids or len(set(row_ids)) != len(row_ids):
        raise RuntimeError(f"{arm} canonical manifest order/scope differs from frozen shard")
    candidate_by_id = {row["clip_id"]: row for row in candidates}
    current_canonicalizer_sha256 = sha256_file(CANONICALIZER)
    expected_tool_core = {
        "ffmpeg": {
            key: ffmpeg_identity[key]
            for key in ("size", "sha256", "version_first_line")
        },
        "ffprobe": {
            key: ffprobe_identity[key]
            for key in ("size", "sha256", "version_first_line")
        },
    }
    outputs: dict[tuple[str, str], Path] = {}
    live_output_identities: list[dict[str, Any]] = []
    common_config_sha256: str | None = None
    for row in rows:
        clip_id = row["clip_id"]
        candidate = candidate_by_id[clip_id]
        expected_row = {
            "schema_version": 1,
            "pipeline_release": bundle["pipeline_release"],
            "release_id": profile["release_id"],
            "shard_id": profile["shard_id"],
            "clip_id": clip_id,
            "video_id": candidate["video_id"],
            "status": "canonicalized",
            "candidate_manifest_sha256": candidate_sha256,
            "rectification_manifest_sha256": rectification_sha256,
            "config_sha256": summary["config_sha256"],
            "contract_hash": summary["contract_hash"],
        }
        for field, value in expected_row.items():
            if row.get(field) != value:
                raise RuntimeError(f"{arm}/{clip_id} canonical record mismatch for {field}")
        config = row.get("config")
        if not isinstance(config, dict) or canonical_json_sha256(config) != row["config_sha256"]:
            raise RuntimeError(f"{arm}/{clip_id} canonical config identity mismatch")
        if common_config_sha256 is None:
            common_config_sha256 = row["config_sha256"]
        elif common_config_sha256 != row["config_sha256"]:
            raise RuntimeError(f"{arm} canonical manifest mixes config identities")
        expected_config = {
            "physical_contract": {
                "width": WIDTH,
                "height": HEIGHT,
                "fps": 16,
                "frames": FRAMES,
                "pts": "0..80 / 16",
            },
            "encoder": {
                "codec": "libx264",
                "preset": "veryfast",
                "crf": 18,
                "pix_fmt": "yuv420p",
            },
            "pipeline_identity": workspace_identity,
            "canonicalizer_script_sha256": current_canonicalizer_sha256,
            "pipeline_contract_sha256": bundle["contract_sha256"],
            "official_sources_lock_sha256": bundle["official_lock_sha256"],
            **expected_tool_core,
        }
        if config != expected_config:
            raise RuntimeError(f"{arm}/{clip_id} canonical config differs from live tools/contract")

        eye_paths: dict[str, Path] = {}
        eye_hashes: dict[str, str] = {}
        for eye in ("left", "right"):
            declared = row.get("outputs", {}).get(eye)
            if not isinstance(declared, dict):
                raise RuntimeError(f"{arm}/{clip_id}/{eye} has no output evidence")
            expected_pair_role = (
                PurePosixPath("artifacts")
                / bundle["contract"]["canonical"]["output_directory_name"]
                / "pairs"
                / clip_id
                / f"{eye}.mp4"
            ).as_posix()
            expected_view_role = (
                PurePosixPath("artifacts")
                / bundle["contract"]["canonical"]["output_directory_name"]
                / eye
                / f"{clip_id}.mp4"
            ).as_posix()
            if declared.get("path") != expected_pair_role or declared.get(
                "pair_path"
            ) != expected_pair_role:
                raise RuntimeError(f"{arm}/{clip_id}/{eye} pair role mismatch")
            if declared.get("dataset_view_path") != expected_view_role:
                raise RuntimeError(f"{arm}/{clip_id}/{eye} dataset-view role mismatch")
            pair_path = safe_relative_file(
                workspace, expected_pair_role, f"{arm}_{clip_id}_{eye}_canonical_pair"
            )
            view_path = safe_relative_file(
                workspace, expected_view_role, f"{arm}_{clip_id}_{eye}_canonical_view"
            )
            if not os.path.samefile(pair_path, view_path):
                raise RuntimeError(f"{arm}/{clip_id}/{eye} dataset view is not the pair inode")
            live = require_identity(
                pair_path, declared, f"{arm}_{clip_id}_{eye}_canonical_output"
            )
            spec = declared.get("spec", {})
            for field, value in {
                "width": WIDTH,
                "height": HEIGHT,
                "fps": str(FPS),
                "frames": FRAMES,
            }.items():
                if spec.get(field) != value:
                    raise RuntimeError(f"{arm}/{clip_id}/{eye} declared spec mismatch for {field}")
            outputs[(clip_id, eye)] = pair_path
            eye_paths[eye] = pair_path
            eye_hashes[eye] = live["sha256"]
            live_output_identities.append(
                {**live, "role": f"{arm}_{eye}_canonical_output", "clip_id": clip_id}
            )
        if os.path.samefile(eye_paths["left"], eye_paths["right"]):
            raise RuntimeError(f"{arm}/{clip_id} canonical eyes are one file")
        if eye_hashes["left"] == eye_hashes["right"]:
            raise RuntimeError(f"{arm}/{clip_id} canonical eyes are byte-identical")
    return {
        "workspace": workspace,
        "workspace_identity": workspace_identity,
        "workspace_identity_evidence": workspace_marker,
        "manifest": manifest_identity,
        "summary": summary_identity,
        "gate_evidence": gate_identity,
        "rectification_manifest_sha256": rectification_sha256,
        "config_sha256": common_config_sha256,
        "outputs": outputs,
        "records": {row["clip_id"]: row for row in rows},
        "live_outputs": live_output_identities,
    }


def contains_absolute_path(payload: Any) -> bool:
    if isinstance(payload, dict):
        return any(contains_absolute_path(key) or contains_absolute_path(value) for key, value in payload.items())
    if isinstance(payload, list):
        return any(contains_absolute_path(value) for value in payload)
    if isinstance(payload, str):
        return PurePosixPath(payload).is_absolute() or PureWindowsPath(payload).is_absolute()
    return False


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    bundle = load_pipeline_bundle(args.pipeline_contract, args.official_sources_lock)
    candidates_path = existing_file(args.candidates, "candidate_manifest")
    profile, derived_profile_identity, candidate_sha256, plan_binding = (
        derive_execution_profile(args.release_plan, candidates_path, bundle)
    )
    profile_identity = derived_profile_identity
    supplied_profile_input: tuple[Path, dict[str, Any], str] | None = None
    if args.profile is not None:
        supplied_profile, supplied_profile_identity = load_json(
            args.profile, "canonical_comparison_profile"
        )
        validate_profile(supplied_profile, bundle["pipeline_release"])
        if supplied_profile != profile:
            raise RuntimeError(
                "supplied canonical comparison profile differs from the uniquely "
                "derived release-plan shard profile"
            )
        profile_identity = supplied_profile_identity
        supplied_profile_input = (
            args.profile,
            supplied_profile_identity,
            "canonical_comparison_profile",
        )
    candidates, observed_candidate_sha256 = read_jsonl_snapshot(candidates_path)
    if observed_candidate_sha256 != candidate_sha256:
        raise RuntimeError("candidate manifest changed during profile derivation")
    clip_ids: set[str] = set()
    for index, row in enumerate(candidates):
        clip_id = validate_identifier(row.get("clip_id"), f"candidate[{index}].clip_id")
        validate_identifier(row.get("video_id"), f"candidate[{index}].video_id")
        if clip_id in clip_ids:
            raise RuntimeError(f"duplicate candidate clip_id: {clip_id}")
        clip_ids.add(clip_id)
    reference_workspace = existing_workspace(
        args.reference_workspace, "reference_canonical_workspace"
    )
    candidate_workspace = existing_workspace(
        args.candidate_workspace, "candidate_canonical_workspace"
    )
    if is_within(reference_workspace, candidate_workspace) or is_within(
        candidate_workspace, reference_workspace
    ):
        raise RuntimeError("canonical arms must use disjoint fresh workspaces")
    output = args.output.resolve(strict=False)
    if output.exists() or output.is_symlink():
        raise RuntimeError(f"immutable canonical comparison report already exists: {output}")
    reject_existing_symlink_ancestry(output.parent, "canonical comparison report")
    for root in (
        reference_workspace,
        candidate_workspace,
        args.release_plan.resolve(strict=True).parent,
    ):
        if is_within(output, root):
            raise RuntimeError("comparison report must be outside canonical/input workspaces")
    for protected in bundle["protected_roots"]:
        if is_within(output, protected):
            raise RuntimeError("comparison report may not be written in a protected root")

    ffmpeg, ffmpeg_identity = resolve_tool(args.ffmpeg, "ffmpeg_rgb24_decoder")
    ffprobe, ffprobe_identity = resolve_tool(args.ffprobe, "ffprobe_structure_probe")
    reference = validate_arm(
        arm="reference",
        workspace=reference_workspace,
        manifest_path=args.reference_manifest,
        summary_path=args.reference_summary,
        gate_path=args.reference_gate_evidence,
        candidates=candidates,
        candidate_sha256=candidate_sha256,
        profile=profile,
        plan_binding=plan_binding,
        bundle=bundle,
        ffmpeg_identity=ffmpeg_identity,
        ffprobe_identity=ffprobe_identity,
    )
    candidate = validate_arm(
        arm="candidate",
        workspace=candidate_workspace,
        manifest_path=args.candidate_manifest,
        summary_path=args.candidate_summary,
        gate_path=args.candidate_gate_evidence,
        candidates=candidates,
        candidate_sha256=candidate_sha256,
        profile=profile,
        plan_binding=plan_binding,
        bundle=bundle,
        ffmpeg_identity=ffmpeg_identity,
        ffprobe_identity=ffprobe_identity,
    )
    if reference["config_sha256"] != candidate["config_sha256"]:
        raise RuntimeError("canonical arms were not generated with one matched config")

    results: list[dict[str, Any]] = []
    for row in candidates:
        clip_result: dict[str, Any] = {
            "clip_id": row["clip_id"],
            "video_id": row["video_id"],
            "eyes": {},
        }
        for eye in ("left", "right"):
            pair_result = compare_canonical_pair(
                reference["outputs"][(row["clip_id"], eye)],
                candidate["outputs"][(row["clip_id"], eye)],
                ffmpeg,
                ffprobe,
            )
            for arm_name, arm_payload in (
                ("reference", reference),
                ("candidate", candidate),
            ):
                declared_row = arm_payload["records"][row["clip_id"]]
                declared_pts = declared_row["outputs"][eye].get("pts_sha256")
                if pair_result["pts_sha256"] != declared_pts:
                    raise RuntimeError(
                        f"{arm_name}/{row['clip_id']}/{eye} live PTS differs from canonical manifest"
                    )
            clip_result["eyes"][eye] = pair_result
        clip_result["decoded_exact"] = all(
            clip_result["eyes"][eye]["decoded_exact"] for eye in ("left", "right")
        )
        results.append(clip_result)
    exact_count = sum(int(item["decoded_exact"]) for item in results)

    stable_inputs = (
        (candidates_path, file_identity(candidates_path, "candidate_manifest"), "candidate_manifest"),
        (args.release_plan, file_identity(args.release_plan, "release_plan"), "release_plan"),
        (args.pipeline_contract, file_identity(args.pipeline_contract, "pipeline_contract"), "pipeline_contract"),
        (args.official_sources_lock, file_identity(args.official_sources_lock, "official_sources_lock"), "official_sources_lock"),
        (ffmpeg, ffmpeg_identity, "ffmpeg_rgb24_decoder"),
        (ffprobe, ffprobe_identity, "ffprobe_structure_probe"),
        (
            args.reference_manifest,
            reference["manifest"],
            "reference_canonical_manifest",
        ),
        (
            args.reference_summary,
            reference["summary"],
            "reference_canonical_summary",
        ),
        (
            args.reference_gate_evidence,
            reference["gate_evidence"],
            "reference_canonical_gate_evidence",
        ),
        (
            args.reference_workspace / "workspace_identity.json",
            reference["workspace_identity_evidence"],
            "reference_workspace_identity",
        ),
        (
            args.candidate_manifest,
            candidate["manifest"],
            "candidate_canonical_manifest",
        ),
        (
            args.candidate_summary,
            candidate["summary"],
            "candidate_canonical_summary",
        ),
        (
            args.candidate_gate_evidence,
            candidate["gate_evidence"],
            "candidate_canonical_gate_evidence",
        ),
        (
            args.candidate_workspace / "workspace_identity.json",
            candidate["workspace_identity_evidence"],
            "candidate_workspace_identity",
        ),
    )
    if supplied_profile_input is not None:
        stable_inputs = (supplied_profile_input, *stable_inputs)
    for path, identity, role in stable_inputs:
        require_identity(Path(path), identity, role)
    report = {
        "schema_version": 1,
        "pipeline_release": bundle["pipeline_release"],
        "status": "pass" if exact_count == len(results) else "fail",
        "authority": "canonical81_decoded_exact_comparison",
        "comparison_scope": "same frozen shard; two disjoint canonical 81-frame workspaces",
        "comparison_method": (
            "832x480, 16 fps, 81 physical frames, exact i/16 PTS, then "
            "np.array_equal for every decoded RGB24 frame"
        ),
        "profile": profile,
        "profile_evidence": profile_identity,
        "candidate_manifest": file_identity(candidates_path, "candidate_manifest"),
        "release_plan": file_identity(args.release_plan, "release_plan"),
        "release_plan_binding": plan_binding,
        "pipeline_contract": file_identity(args.pipeline_contract, "pipeline_contract"),
        "official_sources_lock": file_identity(args.official_sources_lock, "official_sources_lock"),
        "physical_contract": PHYSICAL_CONTRACT,
        "expected_clips": profile["expected_clips"],
        "decoded_exact_clip_count": exact_count,
        "reference_evidence": {
            "workspace_identity": reference["workspace_identity"],
            "workspace_identity_evidence": reference[
                "workspace_identity_evidence"
            ],
            "canonical_manifest": reference["manifest"],
            "canonical_summary": reference["summary"],
            "canonical_gate_evidence": reference["gate_evidence"],
            "rectification_manifest_sha256": reference[
                "rectification_manifest_sha256"
            ],
            "config_sha256": reference["config_sha256"],
        },
        "candidate_evidence": {
            "workspace_identity": candidate["workspace_identity"],
            "workspace_identity_evidence": candidate[
                "workspace_identity_evidence"
            ],
            "canonical_manifest": candidate["manifest"],
            "canonical_summary": candidate["summary"],
            "canonical_gate_evidence": candidate["gate_evidence"],
            "rectification_manifest_sha256": candidate[
                "rectification_manifest_sha256"
            ],
            "config_sha256": candidate["config_sha256"],
        },
        "tools": {
            "comparator": file_identity(Path(__file__), "canonical_comparator"),
            "canonicalizer": file_identity(CANONICALIZER, "canonicalizer"),
            "canonical_gate": file_identity(CANONICAL_GATE, "canonical_gate"),
            "ffmpeg": ffmpeg_identity,
            "ffprobe": ffprobe_identity,
            "numpy_version": np.__version__,
        },
        "results": results,
        "safety": {
            "contains_absolute_machine_paths": False,
            "overwrite_allowed": False,
            "delete_attempted": False,
            "move_attempted": False,
            "cloud_transfer_attempted": False,
        },
    }
    if contains_absolute_path(report):
        raise RuntimeError("canonical comparison report unexpectedly contains an absolute path")
    return report


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser()
    root.add_argument(
        "--profile",
        type=Path,
        help=(
            "optional legacy profile; when supplied it must equal the profile "
            "uniquely derived from release-plan + candidate shard"
        ),
    )
    root.add_argument("--candidates", type=Path, required=True)
    root.add_argument("--release-plan", type=Path, required=True)
    root.add_argument("--reference-workspace", type=Path, required=True)
    root.add_argument("--candidate-workspace", type=Path, required=True)
    root.add_argument("--reference-manifest", type=Path, required=True)
    root.add_argument("--candidate-manifest", type=Path, required=True)
    root.add_argument("--reference-summary", type=Path, required=True)
    root.add_argument("--candidate-summary", type=Path, required=True)
    root.add_argument(
        "--reference-gate-evidence",
        type=Path,
        required=True,
        help="saved pure-JSON stdout from check_canonical_gate.py inside the reference workspace",
    )
    root.add_argument(
        "--candidate-gate-evidence",
        type=Path,
        required=True,
        help="saved pure-JSON stdout from check_canonical_gate.py inside the candidate workspace",
    )
    root.add_argument("--output", type=Path, required=True)
    root.add_argument("--pipeline-contract", type=Path, required=True)
    root.add_argument(
        "--official-sources-lock", type=Path, default=DEFAULT_OFFICIAL_SOURCES_LOCK
    )
    root.add_argument("--ffmpeg", default="ffmpeg")
    root.add_argument("--ffprobe", default="ffprobe")
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    report = build_report(args)
    atomic_publish_json(args.output.resolve(strict=False), report)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
