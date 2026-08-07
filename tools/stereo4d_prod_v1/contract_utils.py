#!/usr/bin/env python3
"""Shared immutable-contract and safe-path helpers for prod-v1."""

from __future__ import annotations

import hashlib
import ctypes
import errno
import json
import math
import os
import re
import tomllib
import uuid
from pathlib import Path, PurePosixPath
from typing import Any


SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9_-][A-Za-z0-9._-]{0,254}$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024**2):
            digest.update(chunk)
    return digest.hexdigest()


def read_stable_bytes(path: Path) -> bytes:
    if not path.is_file():
        raise RuntimeError(f"required identity file is missing: {path}")
    before = path.stat()
    payload = path.read_bytes()
    after = path.stat()
    stable_fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns")
    if (
        any(getattr(before, field) != getattr(after, field) for field in stable_fields)
        or len(payload) != after.st_size
    ):
        raise RuntimeError(f"identity file changed while reading: {path}")
    return payload


def read_json_snapshot(path: Path) -> tuple[dict[str, Any], str]:
    payload = read_stable_bytes(path)
    parsed = json.loads(payload.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise RuntimeError(f"expected a JSON object: {path}")
    return parsed, hashlib.sha256(payload).hexdigest()


def read_jsonl_snapshot(path: Path) -> tuple[list[dict[str, Any]], str]:
    payload = read_stable_bytes(path)
    rows = [
        json.loads(line)
        for line in payload.decode("utf-8").splitlines()
        if line.strip()
    ]
    if any(not isinstance(row, dict) for row in rows):
        raise RuntimeError(f"expected JSON objects in JSONL file: {path}")
    return rows, hashlib.sha256(payload).hexdigest()


def validate_identifier(value: Any, field: str) -> str:
    if not isinstance(value, str) or not SAFE_IDENTIFIER.fullmatch(value):
        raise RuntimeError(f"unsafe {field}: {value!r}")
    if value in {".", ".."} or "/" in value or "\\" in value or "\0" in value:
        raise RuntimeError(f"unsafe {field}: {value!r}")
    return value


def validate_git_sha1(value: Any, field: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40}", value):
        raise RuntimeError(f"invalid Git SHA-1 for {field}: {value!r}")
    return value


def validate_sha256(value: Any, field: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise RuntimeError(f"invalid SHA-256 for {field}: {value!r}")
    return value


def reject_existing_symlink_ancestry(path: Path, label: str) -> None:
    """Reject output paths whose existing ancestry contains a symlink.

    This is deliberately stricter than ``Path.resolve``.  A resolved path can
    still hide that a caller entered the run through a symlink, which weakens
    the protected-root and containment guarantees.
    """

    for candidate in (path, *path.parents):
        if candidate.is_symlink():
            raise RuntimeError(f"{label} may not traverse a symlink: {candidate}")


def fsync_directory(path: Path) -> None:
    """Persist a directory entry update where the platform supports it."""

    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def fsync_file(path: Path) -> None:
    mode = "r+b" if os.name == "nt" else "rb"
    with path.open(mode) as handle:
        os.fsync(handle.fileno())


def rename_directory_noreplace(source: Path, destination: Path) -> None:
    """Atomically publish a directory without replacing any destination."""

    if destination.exists() or destination.is_symlink():
        raise RuntimeError(f"directory commit destination already exists: {destination}")
    if os.name == "nt":
        os.rename(source, destination)
        return
    if os.uname().sysname != "Linux":
        raise RuntimeError("no-replace directory commit is only implemented for Linux/Windows")
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise RuntimeError("Linux libc does not expose renameat2(RENAME_NOREPLACE)")
    renameat2.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    renameat2.restype = ctypes.c_int
    result = renameat2(
        -100,
        os.fsencode(source),
        -100,
        os.fsencode(destination),
        1,
    )
    if result != 0:
        error_number = ctypes.get_errno()
        if error_number == errno.EEXIST:
            raise RuntimeError(f"concurrent directory commit conflict: {destination}")
        raise OSError(error_number, os.strerror(error_number), str(destination))


def is_within(path: Path, root: Path) -> bool:
    resolved_path = path.resolve(strict=False)
    resolved_root = root.resolve(strict=False)
    return resolved_path == resolved_root or resolved_root in resolved_path.parents


def require_contained(path: Path, root: Path, label: str) -> None:
    if not is_within(path, root):
        raise RuntimeError(f"{label} escapes run workspace: {path} not within {root}")


def require_safe_output_path(path: Path, workspace: Path, label: str) -> None:
    """Recheck containment and reject symlinked output ancestry at write time."""

    require_contained(path, workspace, label)
    workspace_resolved = workspace.resolve(strict=False)
    current = path
    while True:
        if current.is_symlink():
            raise RuntimeError(f"{label} may not traverse a symlink: {current}")
        if current.resolve(strict=False) == workspace_resolved:
            break
        if current.parent == current:
            raise RuntimeError(f"{label} ancestry did not reach run workspace: {path}")
        current = current.parent


def atomic_publish_bytes(path: Path, payload: bytes, *, allow_identical: bool = False) -> None:
    """Publish without ever replacing an existing destination.

    A same-filesystem hardlink is the no-replace commit primitive.  The hidden
    staging hardlink is deliberately retained, so this helper performs no
    delete/unlink operation and a crash remains auditable.
    """

    reject_existing_symlink_ancestry(path.parent, "immutable destination")
    path.parent.mkdir(parents=True, exist_ok=True)
    reject_existing_symlink_ancestry(path.parent, "immutable destination")
    if path.exists():
        if path.is_symlink():
            raise RuntimeError(f"immutable destination may not be a symlink: {path}")
        if allow_identical and path.is_file() and path.read_bytes() == payload:
            return
        raise RuntimeError(f"immutable destination already exists: {path}")
    staging_root = path.parent / ".immutable_staging"
    staging_root.mkdir(exist_ok=True)
    if staging_root.is_symlink():
        raise RuntimeError(f"immutable staging root may not be a symlink: {staging_root}")
    staged = staging_root / f"{path.name}.{uuid.uuid4().hex}.staged"
    with staged.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(staged, path)
    except FileExistsError:
        if path.is_symlink():
            raise RuntimeError(f"immutable destination may not be a symlink: {path}")
        if allow_identical and path.is_file() and path.read_bytes() == payload:
            return
        raise RuntimeError(f"concurrent immutable publish conflict: {path}")
    fsync_directory(staging_root)
    fsync_directory(path.parent)


def atomic_publish_text(path: Path, text: str, *, allow_identical: bool = False) -> None:
    atomic_publish_bytes(path, text.encode("utf-8"), allow_identical=allow_identical)


def atomic_publish_json(
    path: Path, payload: dict[str, Any], *, allow_identical: bool = False
) -> None:
    atomic_publish_text(
        path,
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        allow_identical=allow_identical,
    )


def load_pipeline_bundle(contract_path: Path, lock_path: Path) -> dict[str, Any]:
    if not contract_path.is_file() or not lock_path.is_file():
        raise RuntimeError("pipeline contract and official-source lock must both exist")
    contract_bytes = read_stable_bytes(contract_path)
    lock_bytes = read_stable_bytes(lock_path)
    contract = tomllib.loads(contract_bytes.decode("utf-8"))
    lock = json.loads(lock_bytes.decode("utf-8"))
    if contract.get("schema_version") != 1 or lock.get("schema_version") != 1:
        raise RuntimeError("unsupported pipeline contract/source-lock schema")
    pipeline_release = validate_identifier(
        contract.get("pipeline_release"), "contract.pipeline_release"
    )
    if lock.get("pipeline_release") != pipeline_release:
        raise RuntimeError("pipeline release differs between contract and official lock")
    stereopilot = lock.get("stereopilot", {})
    if stereopilot.get("repository") != "https://github.com/KlingAIResearch/StereoPilot.git":
        raise RuntimeError("official StereoPilot repository identity mismatch")
    validate_git_sha1(stereopilot.get("commit"), "stereopilot.commit")
    for field in (
        "stereo4d_readme_git_blob",
        "rectify_832_py_git_blob",
        "batch_rectify_832_py_git_blob",
        "movie_readme_git_blob",
    ):
        validate_git_sha1(stereopilot.get(field), f"stereopilot.{field}")
    baseline = lock.get("pilot_baseline", {})
    validate_git_sha1(
        baseline.get("stereo4d_upstream_commit"),
        "pilot_baseline.stereo4d_upstream_commit",
    )
    validate_sha256(
        baseline.get("rectify_stereopilot_py_sha256"),
        "pilot_baseline.rectify_stereopilot_py_sha256",
    )
    validate_sha256(
        baseline.get("utils_py_sha256"),
        "pilot_baseline.utils_py_sha256",
    )
    rectification_lock = lock.get("rectification", {})
    approved_rectifiers = rectification_lock.get("approved_implementations")
    if not isinstance(approved_rectifiers, list) or not approved_rectifiers:
        raise RuntimeError("official-source lock has no approved rectification implementation")
    approved_rectifier_identities: list[dict[str, str]] = []
    approved_pairs: set[tuple[str, str]] = set()
    for index, implementation in enumerate(approved_rectifiers):
        implementation_id = validate_identifier(
            implementation.get("implementation_id"),
            f"rectification.approved_implementations[{index}].implementation_id",
        )
        revision = validate_git_sha1(
            implementation.get("code_revision"),
            f"rectification.approved_implementations[{index}].code_revision",
        )
        script_sha256 = validate_sha256(
            implementation.get("script_sha256"),
            f"rectification.approved_implementations[{index}].script_sha256",
        )
        basis = implementation.get("approval_basis")
        if not isinstance(basis, str) or not basis:
            raise RuntimeError(f"approved rectifier {implementation_id} has no basis")
        if implementation.get("script_git_blob") is not None:
            validate_git_sha1(
                implementation.get("script_git_blob"),
                f"rectification.approved_implementations[{index}].script_git_blob",
            )
        pair = (revision, script_sha256)
        if pair in approved_pairs:
            raise RuntimeError("duplicate approved rectifier code/hash identity")
        approved_pairs.add(pair)
        approved_rectifier_identities.append(
            {
                "implementation_id": implementation_id,
                "code_revision": revision,
                "script_sha256": script_sha256,
                "approval_basis": basis,
            }
        )
    pending_rectifiers = rectification_lock.get("pending_equivalence_implementations")
    if not isinstance(pending_rectifiers, list):
        raise RuntimeError("pending rectification implementations must be a list")
    pending_rectifier_identities: list[dict[str, str]] = []
    pending_pairs: set[tuple[str, str]] = set()
    for index, implementation in enumerate(pending_rectifiers):
        implementation_id = validate_identifier(
            implementation.get("implementation_id"),
            (
                "rectification.pending_equivalence_implementations"
                f"[{index}].implementation_id"
            ),
        )
        revision = validate_git_sha1(
            implementation.get("code_revision"),
            (
                "rectification.pending_equivalence_implementations"
                f"[{index}].code_revision"
            ),
        )
        script_sha256 = validate_sha256(
            implementation.get("script_sha256"),
            (
                "rectification.pending_equivalence_implementations"
                f"[{index}].script_sha256"
            ),
        )
        required_gate = implementation.get("required_gate")
        if not isinstance(required_gate, str) or not required_gate:
            raise RuntimeError(f"pending rectifier {implementation_id} has no gate")
        pair = (revision, script_sha256)
        if pair in approved_pairs or pair in pending_pairs:
            raise RuntimeError("duplicate approved/pending rectifier code/hash identity")
        pending_pairs.add(pair)
        pending_rectifier_identities.append(
            {
                "implementation_id": implementation_id,
                "code_revision": revision,
                "script_sha256": script_sha256,
                "required_gate": required_gate,
            }
        )
    pilot_candidates = [
        item
        for item in (*approved_rectifier_identities, *pending_rectifier_identities)
        if item["implementation_id"] == "pilot100-compat-rectifier"
    ]
    if len(pilot_candidates) != 1:
        raise RuntimeError(
            "official-source lock must contain exactly one pilot100 compatibility rectifier"
        )
    pilot_candidate = pilot_candidates[0]
    if (
        pilot_candidate["code_revision"] != baseline["stereo4d_upstream_commit"]
        or pilot_candidate["script_sha256"]
        != baseline["rectify_stereopilot_py_sha256"]
    ):
        raise RuntimeError("pilot rectifier differs from the frozen pilot baseline")

    pilot_is_approved = any(
        item["implementation_id"] == "pilot100-compat-rectifier"
        for item in approved_rectifier_identities
    )
    if pilot_is_approved:
        raw_pilot = next(
            item
            for item in approved_rectifiers
            if item.get("implementation_id") == "pilot100-compat-rectifier"
        )
        scope = raw_pilot.get("approval_scope")
        expected_scope = {
            "stage": "native30_rectification_only",
            "width": 832,
            "height": 480,
            "output_hfov": 90,
            "native_fps": 30,
            "shared_utils_sha256": baseline["utils_py_sha256"],
            "does_not_approve": [
                "canonical_16fps_physical81",
                "qa",
                "caption",
                "cache",
                "full_scale_production",
            ],
        }
        if scope != expected_scope:
            raise RuntimeError("approved pilot rectifier has an invalid scoped approval")
        completed_gates = rectification_lock.get("completed_equivalence_gates")
        if not isinstance(completed_gates, list):
            raise RuntimeError("approved pilot rectifier has no completed gate history")
        matching_gates = [
            item
            for item in completed_gates
            if item.get("implementation_id") == "pilot100-compat-rectifier"
            and item.get("code_revision") == pilot_candidate["code_revision"]
            and item.get("script_sha256") == pilot_candidate["script_sha256"]
        ]
        if len(matching_gates) != 1:
            raise RuntimeError("approved pilot rectifier must bind one completed gate")
        gate = matching_gates[0]
        if gate.get("status") != "passed_and_owner_approved_scoped":
            raise RuntimeError("approved pilot rectifier gate status is not scoped PASS")
        for field in (
            "generation_receipt_sha256",
            "comparison_report_sha256",
            "final_envelope_sha256",
        ):
            validate_sha256(gate.get(field), f"completed_equivalence_gate.{field}")
        if (
            gate.get("cohort_clip_count") != 10
            or gate.get("generated_mp4_count") != 80
            or gate.get("verified_final_mp4_count") != 40
            or gate.get("verified_eye_pair_count") != 20
        ):
            raise RuntimeError("approved pilot rectifier gate counts are not fixed-10 evidence")
    caption_lock = lock.get("caption", {})
    validate_git_sha1(caption_lock.get("model_revision"), "caption.model_revision")
    protected_roots = []
    for index, item in enumerate(contract.get("protected_roots", [])):
        raw = item.get("path") if isinstance(item, dict) else None
        if not isinstance(raw, str) or not raw:
            raise RuntimeError(f"invalid protected_roots[{index}]")
        protected = Path(raw)
        if not (protected.is_absolute() or PurePosixPath(raw).is_absolute()):
            raise RuntimeError(f"protected root must be absolute: {protected}")
        protected_roots.append(protected.resolve(strict=False))
    if not protected_roots:
        raise RuntimeError("pipeline contract must declare at least one protected root")
    expected_rectification = {
        "output_hfov": 90,
        "width": 832,
        "height": 480,
        "run_in_fresh_clip_directory": True,
        "retry_from_raw_and_npz": True,
        "reuse_lossy_rectified_equirect_on_retry": False,
    }
    expected_canonical = {
        "fps": 16,
        "physical_frames": 81,
        "width": 832,
        "height": 480,
        "codec": "libx264",
        "crf": 18,
        "preset": "veryfast",
        "pixel_format": "yuv420p",
        "output_directory_name": "canonical_832x480_16fps_81f",
    }
    if contract.get("rectification") != expected_rectification:
        raise RuntimeError("pipeline rectification contract is not the frozen prod-v1 spec")
    if contract.get("canonical") != expected_canonical:
        raise RuntimeError("pipeline canonical contract is not the frozen physical-81 spec")
    caption = contract.get("caption", {})
    expected_caption = {
        "input_eye": "left",
        "sampled_frames": 30,
        "require_final_canonical_input": True,
        "grid_width": 5,
        "grid_height": 6,
        "grid_image_width": 800,
        "grid_image_height": 600,
        "hd_num": 16,
        "dtype": "float16",
        "max_new_tokens": 512,
        "do_sample": False,
        "temperature": 1.0,
        "top_p": 0.8,
        "repetition_penalty": 1.005,
        "prompt": "Here are a few key frames of a video, discribe this video in detail.",
        "decode_mode": "in_memory_ffmpeg_mjpeg_q2_equivalent_to_legacy_frame_folder",
    }
    if caption != expected_caption:
        raise RuntimeError("pipeline caption contract is not final-81-frame left-eye input")
    for field, expected in (
        ("input_eye", caption["input_eye"]),
        ("sampled_frames", caption["sampled_frames"]),
    ):
        if caption_lock.get(field) != expected:
            raise RuntimeError(f"caption source lock differs from contract for {field}")
    release = contract.get("release", {})
    release_values = [
        release.get("minimum_accepted_clips"),
        release.get("target_accepted_clips"),
        release.get("maximum_accepted_clips"),
    ]
    if (
        any(isinstance(value, bool) or not isinstance(value, int) for value in release_values)
        or not (0 < release_values[0] <= release_values[1] <= release_values[2])
    ):
        raise RuntimeError("invalid release-size contract")
    sharding = contract.get("sharding", {})
    for field in ("max_clips", "max_sources", "max_predicted_work_bytes"):
        value = sharding.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise RuntimeError(f"invalid sharding.{field}: {value!r}")
    storage = contract.get("storage", {})
    free_floor = storage.get("free_floor_gib")
    if (
        isinstance(free_floor, bool)
        or not isinstance(free_floor, (int, float))
        or not math.isfinite(float(free_floor))
        or float(free_floor) <= 0
    ):
        raise RuntimeError(f"invalid storage.free_floor_gib: {free_floor!r}")
    if storage.get("cleanup_policy") != "explicit-owner-approval-after-archive-verified":
        raise RuntimeError("cleanup policy is not fail-closed")
    if storage.get("cloud_transfer_policy") != "explicit-owner-approval":
        raise RuntimeError("cloud transfer policy is not fail-closed")
    if contract.get("publish", {}).get("mode") != "disabled":
        raise RuntimeError("publish mode must remain disabled")
    if contract.get("cleanup", {}).get("mode") != "disabled":
        raise RuntimeError("cleanup mode must remain disabled")
    return {
        "pipeline_release": pipeline_release,
        "contract": contract,
        "contract_path": str(contract_path.resolve()),
        "contract_sha256": hashlib.sha256(contract_bytes).hexdigest(),
        "official_lock": lock,
        "official_lock_path": str(lock_path.resolve()),
        "official_lock_sha256": hashlib.sha256(lock_bytes).hexdigest(),
        "approved_rectifiers": approved_rectifier_identities,
        "pending_rectifiers": pending_rectifier_identities,
        "protected_roots": protected_roots,
    }


def assert_run_workspace(workspace: Path, protected_roots: list[Path]) -> Path:
    reject_existing_symlink_ancestry(workspace, "run workspace")
    resolved = workspace.resolve(strict=False)
    for protected in protected_roots:
        if is_within(resolved, protected) or is_within(protected, resolved):
            raise RuntimeError(
                f"run workspace overlaps protected evidence/data root: {resolved}"
            )
    return resolved


def resolve_release_profile(
    pipeline_contract: dict[str, Any], profile_id: Any
) -> dict[str, Any]:
    """Resolve a frozen release/acceptance profile and validate its limits."""

    if profile_id is None:
        profile_id = "production"
    profile_id = validate_identifier(profile_id, "acceptance_profile")
    release = pipeline_contract.get("release", {})
    sharding = pipeline_contract.get("sharding", {})
    if profile_id == "production":
        raw = {
            "target_accepted_clips": release.get("target_accepted_clips"),
            "minimum_accepted_clips": release.get("minimum_accepted_clips"),
            "maximum_accepted_clips": release.get("maximum_accepted_clips"),
            "max_clips": sharding.get("max_clips"),
            "max_sources": sharding.get("max_sources"),
            "max_predicted_work_bytes": sharding.get("max_predicted_work_bytes"),
        }
    else:
        profiles = pipeline_contract.get("acceptance_profiles", {})
        raw = profiles.get(profile_id)
        if not isinstance(raw, dict):
            raise RuntimeError(f"unknown frozen acceptance profile: {profile_id}")

    integer_fields = (
        "target_accepted_clips",
        "minimum_accepted_clips",
        "maximum_accepted_clips",
        "max_clips",
        "max_sources",
        "max_predicted_work_bytes",
    )
    values: dict[str, int] = {}
    for field in integer_fields:
        value = raw.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise RuntimeError(f"acceptance profile {profile_id} has invalid {field}")
        values[field] = value
    if not (
        values["minimum_accepted_clips"]
        <= values["target_accepted_clips"]
        <= values["maximum_accepted_clips"]
    ):
        raise RuntimeError(f"acceptance profile {profile_id} has an invalid clip window")
    for field in ("max_clips", "max_sources", "max_predicted_work_bytes"):
        production_cap = sharding.get(field)
        if (
            isinstance(production_cap, bool)
            or not isinstance(production_cap, int)
            or values[field] > production_cap
        ):
            raise RuntimeError(
                f"acceptance profile {profile_id} exceeds production cap {field}"
            )
    if profile_id == "rectifier_compare10":
        selection_sha256 = validate_sha256(
            raw.get("fixed_selection_sha256"),
            "acceptance_profiles.rectifier_compare10.fixed_selection_sha256",
        )
        raw_clip_ids = raw.get("fixed_selection_clip_ids")
        raw_video_ids = raw.get("fixed_selection_video_ids")
        expected_count = values["target_accepted_clips"]
        if (
            not isinstance(raw_clip_ids, list)
            or not isinstance(raw_video_ids, list)
            or len(raw_clip_ids) != expected_count
            or len(raw_video_ids) != expected_count
        ):
            raise RuntimeError("rectifier_compare10 fixed cohort lists are invalid")
        clip_ids = [
            validate_identifier(value, f"rectifier_compare10.clip_ids[{index}]")
            for index, value in enumerate(raw_clip_ids)
        ]
        video_ids = [
            validate_identifier(value, f"rectifier_compare10.video_ids[{index}]")
            for index, value in enumerate(raw_video_ids)
        ]
        if len(set(clip_ids)) != expected_count or len(set(video_ids)) != expected_count:
            raise RuntimeError("rectifier_compare10 fixed cohort IDs must be unique")
        values.update(
            {
                "fixed_selection_sha256": selection_sha256,
                "fixed_selection_clip_ids": clip_ids,
                "fixed_selection_video_ids": video_ids,
            }
        )
    return {"profile_id": profile_id, **values}


def validate_release_plan(
    plan_path: Path,
    shard_manifest: Path,
    pipeline_release: str,
    release_id: str,
    shard_id: str,
    pipeline_contract_sha256: str,
    official_sources_lock_sha256: str,
    pipeline_contract: dict[str, Any],
) -> dict[str, Any]:
    plan, plan_sha256 = read_json_snapshot(plan_path)
    if plan.get("schema_version") != 1 or plan.get("status") != "planned":
        raise RuntimeError("release plan schema/status mismatch")
    if plan.get("pipeline_release") != pipeline_release:
        raise RuntimeError("release plan pipeline identity mismatch")
    if plan.get("release_id") != release_id:
        raise RuntimeError("release plan release_id mismatch")
    if plan.get("pipeline_contract_sha256") != pipeline_contract_sha256:
        raise RuntimeError("release plan pipeline-contract hash mismatch")
    if plan.get("official_sources_lock_sha256") != official_sources_lock_sha256:
        raise RuntimeError("release plan official-source lock hash mismatch")
    if plan.get("publish_mode") != "disabled" or plan.get("cleanup_mode") != "disabled":
        raise RuntimeError("release plan does not keep publish/cleanup disabled")
    if plan.get("payload_operations") != []:
        raise RuntimeError("release plan unexpectedly declares payload operations")
    validate_identifier(shard_id, "shard_id")
    shards = plan.get("shards")
    if not isinstance(shards, list) or not shards:
        raise RuntimeError("release plan has no shards")
    shard_ids = [validate_identifier(item.get("shard_id"), "plan.shard_id") for item in shards]
    if len(set(shard_ids)) != len(shard_ids):
        raise RuntimeError("release plan contains duplicate shard_id values")
    if plan.get("shard_count") != len(shards):
        raise RuntimeError("release plan shard_count mismatch")
    profile = resolve_release_profile(
        pipeline_contract, plan.get("acceptance_profile", "production")
    )
    expected_release = {
        "target_clips": profile["target_accepted_clips"],
        "minimum_clips": profile["minimum_accepted_clips"],
        "maximum_clips": profile["maximum_accepted_clips"],
    }
    for field, expected in expected_release.items():
        if plan.get(field) != expected:
            raise RuntimeError(f"release plan {field} differs from pipeline contract")
    selected = plan.get("selected_clip_count")
    if not isinstance(selected, int) or not (
        expected_release["minimum_clips"]
        <= selected
        <= expected_release["maximum_clips"]
    ):
        raise RuntimeError("release plan selected_clip_count is outside its contract")
    policy = plan.get("shard_policy", {})
    caps = profile
    for field in ("max_clips", "max_sources", "max_predicted_work_bytes"):
        value = policy.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or not (0 < value <= caps[field]):
            raise RuntimeError(f"release plan shard policy exceeds contract: {field}")

    plan_root = plan_path.parent.resolve(strict=False)
    ledger_role = plan.get("prior_source_ledger")
    prior_clip_ids: set[str] = set()
    prior_video_ids: set[str] = set()
    if ledger_role is None:
        # Backward-compatible validation for already-created schema-v1 plans.
        # New plans always carry an explicit (possibly empty) ledger.
        if plan.get("prior_release_plan_count", 0) != 0 or plan.get(
            "prior_release_plans", []
        ) != []:
            raise RuntimeError("release plan claims prior releases without a ledger")
    else:
        ledger_role_path = PurePosixPath(str(ledger_role))
        if ledger_role_path.is_absolute() or ".." in ledger_role_path.parts:
            raise RuntimeError("release plan prior-source ledger role is unsafe")
        ledger_path = plan_root / Path(*ledger_role_path.parts)
        if ledger_path.is_symlink() or not ledger_path.is_file():
            raise RuntimeError("release plan prior-source ledger is missing or symlinked")
        ledger, ledger_sha256 = read_json_snapshot(ledger_path)
        if plan.get("prior_source_ledger_sha256") != ledger_sha256:
            raise RuntimeError("live prior-source ledger hash differs from release plan")
        if (
            ledger.get("schema_version") != 1
            or ledger.get("pipeline_release") != pipeline_release
            or ledger.get("current_release_id") != release_id
        ):
            raise RuntimeError("prior-source ledger identity mismatch")
        prior_clip_values = ledger.get("clip_ids")
        prior_video_values = ledger.get("video_ids")
        if not isinstance(prior_clip_values, list) or not isinstance(
            prior_video_values, list
        ):
            raise RuntimeError("prior-source ledger ID lists are missing")
        prior_clip_ids = {
            validate_identifier(value, "prior_source_ledger.clip_id")
            for value in prior_clip_values
        }
        prior_video_ids = {
            validate_identifier(value, "prior_source_ledger.video_id")
            for value in prior_video_values
        }
        if len(prior_clip_ids) != len(prior_clip_values) or len(
            prior_video_ids
        ) != len(prior_video_values):
            raise RuntimeError("prior-source ledger contains duplicate IDs")
        if ledger.get("clip_count") != len(prior_clip_ids) or ledger.get(
            "source_count"
        ) != len(prior_video_ids):
            raise RuntimeError("prior-source ledger counts mismatch")
        prior_plan_entries = ledger.get("prior_release_plans")
        if not isinstance(prior_plan_entries, list) or plan.get(
            "prior_release_plan_count"
        ) != len(prior_plan_entries):
            raise RuntimeError("prior-source ledger plan count mismatch")
        if plan.get("prior_release_plans") != prior_plan_entries:
            raise RuntimeError("release plan and prior-source ledger identities differ")
        for index, identity in enumerate(prior_plan_entries):
            if not isinstance(identity, dict):
                raise RuntimeError("prior-source ledger plan identity is invalid")
            validate_identifier(
                identity.get("release_id"), f"prior_plan[{index}].release_id"
            )
            validate_sha256(identity.get("sha256"), f"prior_plan[{index}].sha256")
    declared_manifest_roles: set[str] = set()
    global_clip_ids: set[str] = set()
    global_video_ids: set[str] = set()
    selected_manifest_sha256: str | None = None
    declared_total = 0
    ordered_rows: list[dict[str, Any]] = []
    for shard_index, shard in enumerate(shards):
        current_shard_id = shard_ids[shard_index]
        manifest_role_value = shard.get("manifest")
        if not isinstance(manifest_role_value, str) or manifest_role_value in declared_manifest_roles:
            raise RuntimeError("release plan has missing or duplicate shard manifest roles")
        declared_manifest_roles.add(manifest_role_value)
        role_path = PurePosixPath(manifest_role_value)
        if role_path.is_absolute() or ".." in role_path.parts:
            raise RuntimeError("release-plan shard manifest role is unsafe")
        raw_manifest_path = plan_root / Path(*role_path.parts)
        if raw_manifest_path.is_symlink():
            raise RuntimeError("release-plan shard manifest may not be a symlink")
        reject_existing_symlink_ancestry(raw_manifest_path.parent, "release-plan shard manifest")
        manifest_path = raw_manifest_path.resolve(strict=False)
        if not is_within(manifest_path, plan_root):
            raise RuntimeError("release-plan shard manifest escapes or aliases plan root")
        if not manifest_path.is_file():
            raise RuntimeError(f"release-plan shard manifest is missing: {manifest_role_value}")
        rows, manifest_sha = read_jsonl_snapshot(manifest_path)
        if shard.get("manifest_sha256") != manifest_sha:
            raise RuntimeError("live shard manifest hash differs from immutable release plan")
        if current_shard_id == shard_id:
            if manifest_path != shard_manifest.resolve(strict=False):
                raise RuntimeError("live shard manifest path differs from release plan role")
            selected_manifest_sha256 = manifest_sha
        clip_count = shard.get("clip_count")
        if clip_count != len(rows) or not rows:
            raise RuntimeError(f"release-plan shard clip_count mismatch: {current_shard_id}")
        declared_total += len(rows)
        shard_clip_ids: set[str] = set()
        shard_video_ids: set[str] = set()
        predicted_total = 0
        for row_index, row in enumerate(rows):
            clip = validate_identifier(
                row.get("clip_id"), f"{current_shard_id}[{row_index}].clip_id"
            )
            video = validate_identifier(
                row.get("video_id"), f"{current_shard_id}[{row_index}].video_id"
            )
            if clip in shard_clip_ids or clip in global_clip_ids:
                raise RuntimeError("release plan contains a duplicate clip_id")
            shard_clip_ids.add(clip)
            global_clip_ids.add(clip)
            shard_video_ids.add(video)
            predicted = row.get("predicted_work_bytes")
            if isinstance(predicted, bool) or not isinstance(predicted, int) or predicted <= 0:
                raise RuntimeError("shard manifest has invalid predicted_work_bytes")
            predicted_total += predicted
            for field, expected in (
                ("pipeline_release", pipeline_release),
                ("release_id", release_id),
                ("shard_id", current_shard_id),
            ):
                if row.get(field) != expected:
                    raise RuntimeError(f"shard row identity mismatch for {field}")
            ordered_rows.append(row)
            if row.get("release_order") != len(ordered_rows):
                raise RuntimeError("release-plan rows have a non-contiguous release_order")
        if global_video_ids & shard_video_ids:
            raise RuntimeError("one video_id is split across release-plan shards")
        global_video_ids.update(shard_video_ids)
        declared_video_ids = shard.get("video_ids")
        if not isinstance(declared_video_ids, list) or set(declared_video_ids) != shard_video_ids:
            raise RuntimeError("release-plan shard video_id scope mismatch")
        if shard.get("source_count") != len(shard_video_ids):
            raise RuntimeError("release-plan shard source_count mismatch")
        if shard.get("predicted_work_bytes") != predicted_total:
            raise RuntimeError("release-plan shard predicted byte count mismatch")
        if (
            len(rows) > policy["max_clips"]
            or len(shard_video_ids) > policy["max_sources"]
            or predicted_total > policy["max_predicted_work_bytes"]
        ):
            raise RuntimeError("actual shard contents exceed release-plan policy")
    if plan.get("selected_clip_count") != declared_total:
        raise RuntimeError("release plan selected count differs from shard contents")
    if plan.get("selected_source_count") != len(global_video_ids):
        raise RuntimeError("release plan selected source count differs from shard contents")
    if profile["profile_id"] == "rectifier_compare10":
        if plan.get("inventory_order_policy") != "fixed_selection_order":
            raise RuntimeError("rectifier_compare10 inventory-order policy mismatch")
        observed_pairs = [(row.get("clip_id"), row.get("video_id")) for row in ordered_rows]
        expected_pairs = list(
            zip(
                profile["fixed_selection_clip_ids"],
                profile["fixed_selection_video_ids"],
                strict=True,
            )
        )
        if observed_pairs != expected_pairs:
            raise RuntimeError("rectifier_compare10 release plan is not the frozen fixed cohort")
        if plan.get("fixed_selection_sha256") != profile["fixed_selection_sha256"]:
            raise RuntimeError("rectifier_compare10 fixed-selection identity mismatch")
    if global_clip_ids & prior_clip_ids or global_video_ids & prior_video_ids:
        raise RuntimeError("release plan overlaps its immutable prior-source ledger")
    matches = [item for item in shards if item.get("shard_id") == shard_id]
    if len(matches) != 1:
        raise RuntimeError(f"release plan must contain exactly one {shard_id}")
    if selected_manifest_sha256 is None:
        raise RuntimeError(f"release plan must contain exactly one {shard_id}")
    return {
        "release_plan_sha256": plan_sha256,
        "shard_manifest_sha256": selected_manifest_sha256,
        "acceptance_profile": profile["profile_id"],
    }


def rectification_record_identity(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "clip_id": validate_identifier(record.get("clip_id"), "rectification.clip_id"),
        "video_id": validate_identifier(record.get("video_id"), "rectification.video_id"),
        "status": record.get("status"),
        "official_code_revision": validate_git_sha1(
            record.get("official_code_revision"), "rectification.official_code_revision"
        ),
        "rectifier_sha256": validate_sha256(
            record.get("rectifier_sha256"), "rectification.rectifier_sha256"
        ),
        "npz": {
            key: record.get("npz", {}).get(key)
            for key in (
                "raw_video_id",
                "timestamp_count",
                "first_timestamp_us",
                "last_timestamp_us",
                "timestamp_span_us",
                "sha256",
                "size",
            )
        },
        "left": {
            key: record.get("left", {}).get(key)
            for key in (
                "sha256",
                "size",
                "decoded_frames",
                "pts_sha256",
                "first_pts",
                "last_pts",
            )
        },
        "right": {
            key: record.get("right", {}).get(key)
            for key in (
                "sha256",
                "size",
                "decoded_frames",
                "pts_sha256",
                "first_pts",
                "last_pts",
            )
        },
    }


def semantic_rectification_manifest_sha256(rows: list[dict[str, Any]]) -> str:
    identities = sorted(
        (rectification_record_identity(row) for row in rows),
        key=lambda row: row["clip_id"],
    )
    encoded = json.dumps(
        identities, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def bind_workspace_identity(workspace: Path, identity: dict[str, Any]) -> None:
    marker = workspace / "workspace_identity.json"
    require_safe_output_path(marker, workspace, "workspace identity marker")
    if marker.is_file():
        observed, _ = read_json_snapshot(marker)
        if observed != identity:
            raise RuntimeError("workspace identity differs from requested run")
        return
    if workspace.exists():
        visible_entries = [item for item in workspace.iterdir() if item.name != ".immutable_staging"]
        if visible_entries:
            raise RuntimeError(
                f"unbound run workspace is not empty: {workspace}; entries={visible_entries[:5]}"
            )
    else:
        workspace.mkdir(parents=True, exist_ok=False)
    atomic_publish_json(marker, identity)


def verify_workspace_identity(workspace: Path, identity: dict[str, Any]) -> None:
    marker = workspace / "workspace_identity.json"
    require_safe_output_path(marker, workspace, "workspace identity marker")
    if not marker.is_file():
        raise RuntimeError(f"workspace identity marker is missing: {marker}")
    observed, _ = read_json_snapshot(marker)
    if observed != identity:
        raise RuntimeError("workspace identity differs from requested run")
