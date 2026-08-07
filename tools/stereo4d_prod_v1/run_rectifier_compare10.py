#!/usr/bin/env python3
"""Fail-closed executor for the fixed-10 rectifier equivalence gate.

The executor intentionally has no cleanup, move, transfer, overwrite, or
resume behavior.  A run owns one previously nonexistent directory.  If any
command or identity check fails, execution stops and the partial directory is
left in place as evidence.
"""

from __future__ import annotations

import sys

# ``--preflight-only`` must not create bytecode as a side effect of importing
# the local contract helpers.
sys.dont_write_bytecode = True

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from contract_utils import (
    assert_run_workspace,
    atomic_publish_json,
    is_within,
    load_pipeline_bundle,
    read_stable_bytes,
    reject_existing_symlink_ancestry,
    sha256_file,
    validate_identifier,
)


MODULE_ROOT = Path(__file__).resolve().parent
DEFAULT_SELECTION = MODULE_ROOT / "config" / "rectifier_compare10_selection.json"
DEFAULT_OFFICIAL_SOURCES_LOCK = MODULE_ROOT / "config" / "official_sources.lock.json"
COMPARE_SCRIPT = MODULE_ROOT / "compare_rectifier_outputs.py"
CONTRACT_UTILS_FILE = MODULE_ROOT / "contract_utils.py"
GIB = 1024**3
HARD_MINIMUM_FREE_GIB = 80.0
RESERVED_OUTPUT_GIB = 1.0
RECTIFIER_TIMEOUT_SECONDS = 7200
COMPARISON_TIMEOUT_SECONDS = 3600

NPZ_INSPECTOR_SOURCE = r'''
import hashlib
import json
import math
import sys
import numpy as np

def normalize_scalar(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)

def normalize_value(value):
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        result = float(value)
        if not math.isfinite(result):
            raise RuntimeError("timestamps contain a non-finite value")
        return format(result, ".17g")
    return normalize_scalar(value)

rows = []
for encoded in sys.argv[1:]:
    clip_id, expected_video_id, path = json.loads(encoded)
    with np.load(path, allow_pickle=True) as payload:
        if "video_id" not in payload.files or "timestamps" not in payload.files:
            raise RuntimeError(f"NPZ is missing video_id/timestamps: {clip_id}")
        video_array = np.asarray(payload["video_id"])
        if video_array.size != 1:
            raise RuntimeError(f"NPZ video_id is not scalar: {clip_id}")
        video_id = normalize_scalar(video_array.reshape(-1)[0])
        timestamps = np.asarray(payload["timestamps"])
    if video_id != expected_video_id:
        raise RuntimeError(
            f"NPZ video_id mismatch for {clip_id}: {video_id!r} != {expected_video_id!r}"
        )
    if timestamps.ndim != 1 or timestamps.size != 199:
        raise RuntimeError(
            f"NPZ timestamps must be one-dimensional with 199 values: {clip_id}/{timestamps.shape}"
        )
    contiguous = np.ascontiguousarray(timestamps)
    values = [normalize_value(value) for value in contiguous.tolist()]
    canonical = json.dumps(values, ensure_ascii=False, separators=(",", ":"))
    rows.append({
        "clip_id": clip_id,
        "normalized_video_id": video_id,
        "timestamp_count": int(contiguous.size),
        "timestamps_dtype": str(contiguous.dtype),
        "timestamps_shape": list(contiguous.shape),
        "timestamps_bytes_sha256": hashlib.sha256(contiguous.tobytes(order="C")).hexdigest(),
        "timestamps_values_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "first_timestamp": values[0],
        "last_timestamp": values[-1],
    })
print(json.dumps(rows, ensure_ascii=False, separators=(",", ":")))
'''

REFERENCE_IMPLEMENTATION_ID = "official-stereopilot-rectify-832"
CANDIDATE_IMPLEMENTATION_ID = "pilot100-compat-rectifier"

FIXED_SELECTION: tuple[dict[str, str], ...] = (
    {"clip_id": "CMwZrkhQ0ck_69969970", "video_id": "CMwZrkhQ0ck", "selection_class": "clean"},
    {"clip_id": "NylbhD8pIqU_15081748", "video_id": "NylbhD8pIqU", "selection_class": "clean"},
    {"clip_id": "4ECOoYl2Lvw_41775108", "video_id": "4ECOoYl2Lvw", "selection_class": "clean"},
    {"clip_id": "3ncuRH1QTgU_121855189", "video_id": "3ncuRH1QTgU", "selection_class": "clean"},
    {"clip_id": "vnTSRgwoVSQ_225959293", "video_id": "vnTSRgwoVSQ", "selection_class": "clean"},
    {"clip_id": "90NsQhRPsI0_15081748", "video_id": "90NsQhRPsI0", "selection_class": "edge_vertical_residual"},
    {"clip_id": "I5RWZsReTMA_494961628", "video_id": "I5RWZsReTMA", "selection_class": "edge_near_black"},
    {"clip_id": "LNiKk86_T1I_46433333", "video_id": "LNiKk86_T1I", "selection_class": "edge_long_freeze_60fps_source"},
    {"clip_id": "ijS0fweYcXE_248648649", "video_id": "ijS0fweYcXE", "selection_class": "edge_near_black_border_freeze"},
    {"clip_id": "qToBDcuuw-s_630764097", "video_id": "qToBDcuuw-s", "selection_class": "edge_freeze_low_black"},
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def existing_file(path: Path, label: str) -> Path:
    resolved = path.resolve(strict=True)
    if not resolved.is_file():
        raise RuntimeError(f"{label} must be a regular file: {resolved}")
    return resolved


def existing_directory(path: Path, label: str) -> Path:
    resolved = path.resolve(strict=True)
    if not resolved.is_dir():
        raise RuntimeError(f"{label} must be a directory: {resolved}")
    return resolved


def _stat_payload(stat_result: os.stat_result) -> dict[str, int]:
    return {
        "device": int(stat_result.st_dev),
        "inode": int(stat_result.st_ino),
        "size": int(stat_result.st_size),
        "mtime_ns": int(stat_result.st_mtime_ns),
    }


def stable_alias_identity(
    path: Path,
    role: str,
    *,
    known_content: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Hash a file while also binding the caller-visible alias itself.

    ``known_content`` avoids hashing a second alias that was already proven to
    be the same inode.  Alias lstat fields are still checked independently, so
    a symlink retarget during the snapshot is detected.
    """

    if not path.exists():
        raise RuntimeError(f"missing {role}: {path}")
    alias_before = path.lstat()
    resolved = path.resolve(strict=True)
    if not resolved.is_file():
        raise RuntimeError(f"{role} must resolve to a regular file: {path}")
    content_before = resolved.stat()
    if known_content is not None:
        expected_stat = known_content["content_stat"]
        if _stat_payload(content_before) != expected_stat:
            raise RuntimeError(f"{role} does not resolve to the locked source inode")
        digest = str(known_content["sha256"])
    else:
        digest = sha256_file(resolved)
    content_after = resolved.stat()
    alias_after = path.lstat()
    if _stat_payload(content_before) != _stat_payload(content_after):
        raise RuntimeError(f"{role} changed while hashing: {path}")
    if _stat_payload(alias_before) != _stat_payload(alias_after):
        raise RuntimeError(f"{role} alias changed while hashing: {path}")
    return {
        "role": role,
        "path": str(path.absolute()),
        "resolved_path": str(resolved),
        "is_symlink": path.is_symlink(),
        "symlink_target": os.readlink(path) if path.is_symlink() else None,
        "alias_stat": _stat_payload(alias_after),
        "content_stat": _stat_payload(content_after),
        "size": int(content_after.st_size),
        "sha256": digest,
    }


def require_same_identity(observed: dict[str, Any], expected: dict[str, Any], label: str) -> None:
    if observed != expected:
        raise RuntimeError(f"{label} identity changed")


def read_fixed_selection(path: Path) -> tuple[list[dict[str, str]], dict[str, Any]]:
    payload_bytes = read_stable_bytes(path)
    payload = json.loads(payload_bytes.decode("utf-8"))
    expected_metadata = {
        "schema_version": 1,
        "purpose": "fixed 10-source fresh-run rectifier equivalence cohort",
        "required_native_frames_per_eye": 199,
        "required_native_fps": 30,
        "required_shape": [480, 832, 3],
        "primary_acceptance": "all 3980 decoded RGB24 frames are np.array_equal and all PTS equal i/30",
    }
    if not isinstance(payload, dict):
        raise RuntimeError("fixed-10 selection must be one JSON object")
    for field, expected in expected_metadata.items():
        if payload.get(field) != expected:
            raise RuntimeError(f"fixed-10 selection metadata mismatch: {field}")
    clips = payload.get("clips")
    if clips != list(FIXED_SELECTION):
        raise RuntimeError("selection differs from the frozen ordered 10-clip cohort")
    for row in clips:
        if set(row) != {"clip_id", "video_id", "selection_class"}:
            raise RuntimeError("fixed-10 rows may contain only the three frozen fields")
        validate_identifier(row["clip_id"], "clip_id")
        validate_identifier(row["video_id"], "video_id")
        validate_identifier(row["selection_class"], "selection_class")
    return clips, {
        "role": "fixed_10_selection",
        "path": str(path.resolve(strict=True)),
        "resolved_path": str(path.resolve(strict=True)),
        "is_symlink": path.is_symlink(),
        "symlink_target": os.readlink(path) if path.is_symlink() else None,
        "alias_stat": _stat_payload(path.lstat()),
        "content_stat": _stat_payload(path.resolve(strict=True).stat()),
        "size": len(payload_bytes),
        "sha256": hashlib.sha256(payload_bytes).hexdigest(),
        "metadata": expected_metadata,
    }


def inspect_npz_semantics(
    rows: list[dict[str, str]],
    npz_root: Path,
    *,
    python: Path,
    shared_cwd: Path,
    environment: dict[str, str],
) -> dict[str, dict[str, Any]]:
    argv = [str(python), "-c", NPZ_INSPECTOR_SOURCE]
    argv.extend(
        json.dumps(
            [row["clip_id"], row["video_id"], str(npz_root / f"{row['clip_id']}.npz")],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        for row in rows
    )
    completed = subprocess.run(
        argv,
        cwd=shared_cwd,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "read-only NPZ semantic inspection failed: "
            + completed.stderr[-2000:]
            + completed.stdout[-2000:]
        )
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError("NPZ semantic inspector returned invalid JSON") from error
    if not isinstance(payload, list) or len(payload) != len(rows):
        raise RuntimeError("NPZ semantic inspector did not return the fixed cohort")
    indexed: dict[str, dict[str, Any]] = {}
    for expected, item in zip(rows, payload, strict=True):
        if not isinstance(item, dict) or item.get("clip_id") != expected["clip_id"]:
            raise RuntimeError("NPZ semantic inspector order/identity mismatch")
        if (
            item.get("normalized_video_id") != expected["video_id"]
            or item.get("timestamp_count") != 199
            or item.get("timestamps_shape") != [199]
        ):
            raise RuntimeError(f"NPZ semantic contract mismatch: {expected['clip_id']}")
        for field in ("timestamps_bytes_sha256", "timestamps_values_sha256"):
            value = item.get(field)
            if not isinstance(value, str) or len(value) != 64:
                raise RuntimeError(f"NPZ semantic inspector omitted {field}")
        indexed[expected["clip_id"]] = item
    return indexed


def snapshot_inputs(
    rows: list[dict[str, str]],
    npz_root: Path,
    reference_raw_root: Path,
    candidate_raw_root: Path,
    *,
    python: Path,
    shared_cwd: Path,
    environment: dict[str, str],
) -> list[dict[str, Any]]:
    npz_semantics = inspect_npz_semantics(
        rows,
        npz_root,
        python=python,
        shared_cwd=shared_cwd,
        environment=environment,
    )
    snapshot: list[dict[str, Any]] = []
    for row in rows:
        clip_id = row["clip_id"]
        video_id = row["video_id"]
        npz = stable_alias_identity(
            npz_root / f"{clip_id}.npz", f"npz:{clip_id}"
        )
        reference_path = reference_raw_root / f"{video_id}.webm"
        candidate_path = candidate_raw_root / f"{video_id}.mp4"
        if not reference_path.exists() or not candidate_path.exists():
            raise RuntimeError(f"missing fixed-10 raw aliases for {video_id}")
        if not os.path.samefile(reference_path, candidate_path):
            raise RuntimeError(
                f"reference .webm and candidate .mp4 are not the same source file: {video_id}"
            )
        reference_raw = stable_alias_identity(
            reference_path, f"reference_raw:{video_id}"
        )
        candidate_raw = stable_alias_identity(
            candidate_path,
            f"candidate_raw:{video_id}",
            known_content=reference_raw,
        )
        if (
            reference_raw["content_stat"] != candidate_raw["content_stat"]
            or reference_raw["sha256"] != candidate_raw["sha256"]
        ):
            raise RuntimeError(f"raw alias content identity mismatch: {video_id}")
        snapshot.append(
            {
                "clip_id": clip_id,
                "video_id": video_id,
                "npz": npz,
                "npz_semantics": npz_semantics[clip_id],
                "reference_raw": reference_raw,
                "candidate_raw": candidate_raw,
            }
        )
    return snapshot


def file_identity(path: Path, role: str) -> dict[str, Any]:
    return stable_alias_identity(path, role)


def locked_rectifier_identities(
    bundle: dict[str, Any], reference_code: Path, candidate_code: Path, shared_utils: Path
) -> dict[str, Any]:
    lock = bundle["official_lock"]
    approved = [
        item
        for item in lock["rectification"]["approved_implementations"]
        if item.get("implementation_id") == REFERENCE_IMPLEMENTATION_ID
    ]
    candidate_entries = [
        item
        for item in (
            *lock["rectification"]["approved_implementations"],
            *lock["rectification"]["pending_equivalence_implementations"],
        )
        if item.get("implementation_id") == CANDIDATE_IMPLEMENTATION_ID
    ]
    if len(approved) != 1 or len(candidate_entries) != 1:
        raise RuntimeError("official lock does not contain the unique fixed-10 rectifier pair")
    reference_identity = file_identity(reference_code, "reference_rectifier_code")
    candidate_identity = file_identity(candidate_code, "candidate_rectifier_code")
    utils_identity = file_identity(shared_utils, "shared_utils_py")
    if reference_identity["sha256"] != approved[0].get("script_sha256"):
        raise RuntimeError("reference rectifier SHA-256 differs from official lock")
    if candidate_identity["sha256"] != candidate_entries[0].get("script_sha256"):
        raise RuntimeError("candidate rectifier SHA-256 differs from official lock")
    if reference_identity["sha256"] == candidate_identity["sha256"]:
        raise RuntimeError("reference and candidate roles may not use identical code")
    if utils_identity["sha256"] != lock["pilot_baseline"].get("utils_py_sha256"):
        raise RuntimeError("shared utils.py SHA-256 differs from official lock")
    return {
        "reference": {**reference_identity, "lock_entry": approved[0]},
        "candidate": {**candidate_identity, "lock_entry": candidate_entries[0]},
        "shared_utils": utils_identity,
    }


def build_environment(
    python: Path, ffmpeg: Path, ffprobe: Path, shared_cwd: Path
) -> tuple[dict[str, str], dict[str, Any]]:
    environment = dict(os.environ)
    path_entries: list[str] = []
    for entry in (python.parent, ffmpeg.parent, ffprobe.parent):
        rendered = str(entry)
        if rendered not in path_entries:
            path_entries.append(rendered)
    for rendered in environment.get("PATH", "").split(os.pathsep):
        if rendered and rendered not in path_entries:
            path_entries.append(rendered)
    environment["PATH"] = os.pathsep.join(path_entries)
    environment["PYTHONPATH"] = str(shared_cwd)
    environment["PYTHONNOUSERSITE"] = "1"
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["JAX_PLATFORMS"] = "cpu"
    environment["PYTHONHASHSEED"] = "0"
    environment["OMP_NUM_THREADS"] = "1"
    environment["MKL_NUM_THREADS"] = "1"
    environment["OPENBLAS_NUM_THREADS"] = "1"
    # One immutable environment dictionary is supplied to every subprocess.
    public_context = {
        "cwd": str(shared_cwd),
        "path": environment["PATH"],
        "pythonpath": environment["PYTHONPATH"],
        "python_no_user_site": environment["PYTHONNOUSERSITE"],
        "python_dont_write_bytecode": environment["PYTHONDONTWRITEBYTECODE"],
        "jax_platforms": environment["JAX_PLATFORMS"],
        "python_hash_seed": environment["PYTHONHASHSEED"],
        "omp_num_threads": environment["OMP_NUM_THREADS"],
        "mkl_num_threads": environment["MKL_NUM_THREADS"],
        "openblas_num_threads": environment["OPENBLAS_NUM_THREADS"],
        "full_environment_sha256": canonical_json_sha256(environment),
    }
    return environment, public_context


def disk_status(parent: Path, minimum_free_gib: float) -> dict[str, Any]:
    usage = shutil.disk_usage(parent)
    minimum_bytes = int(minimum_free_gib * GIB)
    status = {
        "filesystem_probe": str(parent),
        "total_bytes": int(usage.total),
        "used_bytes": int(usage.used),
        "free_bytes": int(usage.free),
        "minimum_free_gib": minimum_free_gib,
        "minimum_free_bytes": minimum_bytes,
    }
    if usage.free < minimum_bytes:
        raise RuntimeError(
            f"free-space floor violated: {usage.free / GIB:.2f} GiB < {minimum_free_gib:.2f} GiB"
        )
    return status


def _relative_to_run(path: Path, run_root: Path) -> str:
    return path.relative_to(run_root).as_posix()


def make_commands(
    rows: list[dict[str, str]],
    *,
    python: Path,
    reference_code: Path,
    candidate_code: Path,
    npz_root: Path,
    reference_raw_root: Path,
    candidate_raw_root: Path,
    reference_root: Path,
    candidate_root: Path,
    log_root: Path,
    report: Path,
    generation_receipt: Path,
    shared_utils: Path,
    selection: Path,
    pipeline_contract: Path,
    official_sources_lock: Path,
    ffmpeg: Path,
    ffprobe: Path,
    run_root: Path,
) -> list[dict[str, Any]]:
    commands: list[dict[str, Any]] = []
    sequence = 0
    for arm in ("reference", "candidate"):
        for row in rows:
            sequence += 1
            clip_id = row["clip_id"]
            if arm == "reference":
                argv = [
                    str(python),
                    str(reference_code),
                    "--vid",
                    clip_id,
                    "--npz_folder",
                    str(npz_root),
                    "--raw_video_folder",
                    str(reference_raw_root),
                    "--output_folder",
                    str(reference_root),
                    "--output_hfov",
                    "90",
                ]
            else:
                argv = [
                    str(python),
                    str(candidate_code),
                    "--vid",
                    clip_id,
                    "--npz_folder",
                    str(npz_root),
                    "--raw_video_folder",
                    str(candidate_raw_root),
                    "--output_folder",
                    str(candidate_root),
                    "--output_hfov",
                    "90",
                    "--output_height",
                    "480",
                    "--output_width",
                    "832",
                ]
            log_path = log_root / f"{sequence:02d}_{arm}_{clip_id}.log"
            commands.append(
                {
                    "sequence": sequence,
                    "kind": "rectifier",
                    "arm": arm,
                    "clip_id": clip_id,
                    "argv": argv,
                    "shell_command_for_audit_only": shlex.join(argv),
                    "log": _relative_to_run(log_path, run_root),
                    "timeout_seconds": RECTIFIER_TIMEOUT_SECONDS,
                }
            )

    sequence += 1
    compare_argv = [
        str(python),
        str(COMPARE_SCRIPT.resolve(strict=True)),
        "--manifest",
        str(selection),
        "--reference-root",
        str(reference_root),
        "--candidate-root",
        str(candidate_root),
        "--output",
        str(report),
        "--reference-left-template",
        "{clip_id}/{clip_id}-left_rectified_832_480_hfov90.mp4",
        "--reference-right-template",
        "{clip_id}/{clip_id}-right_rectified_832_480_hfov90.mp4",
        "--candidate-left-template",
        "{clip_id}/{clip_id}-left_rectified.mp4",
        "--candidate-right-template",
        "{clip_id}/{clip_id}-right_rectified.mp4",
        "--expected-clips",
        "10",
        "--expected-frames",
        "199",
        "--expected-fps",
        "30",
        "--expected-width",
        "832",
        "--expected-height",
        "480",
        "--reference-code",
        str(reference_code),
        "--candidate-code",
        str(candidate_code),
        "--generation-evidence",
        str(generation_receipt),
        "--shared-utils",
        str(shared_utils),
        "--pipeline-contract",
        str(pipeline_contract),
        "--official-sources-lock",
        str(official_sources_lock),
        "--ffmpeg",
        str(ffmpeg),
        "--ffprobe",
        str(ffprobe),
    ]
    commands.append(
        {
            "sequence": sequence,
            "kind": "exact_comparison",
            "arm": "comparison",
            "clip_id": None,
            "argv": compare_argv,
            "shell_command_for_audit_only": shlex.join(compare_argv),
            "log": _relative_to_run(log_root / f"{sequence:02d}_exact_comparison.log", run_root),
            "timeout_seconds": COMPARISON_TIMEOUT_SECONDS,
        }
    )
    return commands


def expected_arm_outputs(command: dict[str, Any], root: Path) -> list[Path]:
    clip_id = str(command["clip_id"])
    clip_root = root / clip_id
    if command["arm"] == "reference":
        return [
            clip_root / f"{clip_id}-left_rectified_832_480_hfov90.mp4",
            clip_root / f"{clip_id}-right_rectified_832_480_hfov90.mp4",
        ]
    return [
        clip_root / f"{clip_id}-left_rectified.mp4",
        clip_root / f"{clip_id}-right_rectified.mp4",
    ]


def check_output_pair(command: dict[str, Any], root: Path) -> list[dict[str, Any]]:
    identities = []
    for index, path in enumerate(expected_arm_outputs(command, root)):
        identities.append(file_identity(path, f"{command['arm']}_output_eye_{index}"))
    return identities


def run_logged_command(
    command: dict[str, Any],
    *,
    run_root: Path,
    shared_cwd: Path,
    environment: dict[str, str],
    minimum_free_gib: float,
) -> dict[str, Any]:
    log_path = run_root / command["log"]
    if log_path.exists() or log_path.is_symlink():
        raise RuntimeError(f"immutable command log already exists: {log_path}")
    disk_before = disk_status(run_root.parent, minimum_free_gib)
    started_at = utc_now()
    started = time.monotonic()
    completed: subprocess.CompletedProcess[Any] | None = None
    timeout_error: subprocess.TimeoutExpired | None = None
    with log_path.open("xb") as log_handle:
        try:
            completed = subprocess.run(
                command["argv"],
                cwd=shared_cwd,
                env=environment,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                check=False,
                timeout=int(command["timeout_seconds"]),
            )
        except subprocess.TimeoutExpired as error:
            timeout_error = error
        log_handle.flush()
        os.fsync(log_handle.fileno())
    elapsed = time.monotonic() - started
    receipt = {
        "schema_version": 1,
        "sequence": command["sequence"],
        "kind": command["kind"],
        "arm": command["arm"],
        "clip_id": command["clip_id"],
        "argv": command["argv"],
        "cwd": str(shared_cwd),
        "environment_sha256": canonical_json_sha256(environment),
        "timeout_seconds": int(command["timeout_seconds"]),
        "started_at": started_at,
        "finished_at": utc_now(),
        "elapsed_seconds": elapsed,
        "exit_code": int(completed.returncode) if completed is not None else None,
        "timed_out": timeout_error is not None,
        "log": _relative_to_run(log_path, run_root),
        "log_size": log_path.stat().st_size,
        "log_sha256": sha256_file(log_path),
        "disk_before": disk_before,
    }
    try:
        receipt["disk_after"] = disk_status(run_root.parent, minimum_free_gib)
    except BaseException as disk_error:
        receipt["disk_after_error"] = str(disk_error)
        if timeout_error is None and completed is not None and completed.returncode == 0:
            receipt["failure_reason"] = "post-command free-space floor violated"
            raise CommandFailure(receipt)
    if timeout_error is not None:
        receipt["failure_reason"] = "command timeout"
        raise CommandFailure(receipt)
    if completed is None:
        receipt["failure_reason"] = "command produced no completion status"
        raise CommandFailure(receipt)
    if completed.returncode != 0:
        receipt["failure_reason"] = "nonzero exit"
        raise CommandFailure(receipt)
    return receipt


class CommandFailure(RuntimeError):
    def __init__(self, receipt: dict[str, Any]):
        self.receipt = receipt
        reason = receipt.get("failure_reason", "command failure")
        exit_code = receipt.get("exit_code")
        super().__init__(
            f"command {receipt['sequence']} failed: {reason}; exit code {exit_code}"
        )


def ensure_fresh_run_paths(run_root: Path) -> dict[str, Path]:
    if run_root.exists() or run_root.is_symlink():
        raise RuntimeError(f"run root must not exist: {run_root}")
    if not run_root.parent.exists() or not run_root.parent.is_dir():
        raise RuntimeError(f"run-root parent must already exist: {run_root.parent}")
    reject_existing_symlink_ancestry(run_root.parent, "run-root parent")
    paths = {
        "run_root": run_root,
        "reference_root": run_root / "reference",
        "candidate_root": run_root / "candidate",
        "log_root": run_root / "logs",
        "receipt_root": run_root / "receipts",
        "provenance": run_root / "preflight_plan.json",
        "generation_receipt": run_root / "generation_receipt.json",
        "report": run_root / "exact_comparison_report.json",
        "final_envelope": run_root / "final_envelope.json",
        "result": run_root / "run_result.json",
        "failure": run_root / "failure.json",
    }
    if any(path.exists() or path.is_symlink() for path in paths.values()):
        raise RuntimeError("one or more immutable run outputs already exist")
    return paths


def prepare(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    selection = existing_file(args.selection, "fixed-10 selection")
    pipeline_contract = existing_file(args.pipeline_contract, "pipeline contract")
    official_sources_lock = existing_file(args.official_sources_lock, "official sources lock")
    reference_code = existing_file(args.reference_code, "reference rectifier")
    candidate_code = existing_file(args.candidate_code, "candidate rectifier")
    shared_utils = existing_file(args.shared_utils, "shared utils.py")
    if shared_utils.name != "utils.py":
        raise RuntimeError("shared utility must be named utils.py")
    npz_root = existing_directory(args.npz_root, "NPZ root")
    reference_raw_root = existing_directory(args.reference_raw_root, "reference raw root")
    candidate_raw_root = existing_directory(args.candidate_raw_root, "candidate raw root")
    python = existing_file(args.python, "Python interpreter")
    ffmpeg = existing_file(args.ffmpeg, "FFmpeg")
    ffprobe = existing_file(args.ffprobe, "FFprobe")
    compare_script = existing_file(COMPARE_SCRIPT, "exact comparison script")
    contract_utils_file = existing_file(CONTRACT_UTILS_FILE, "contract utilities")

    bundle = load_pipeline_bundle(pipeline_contract, official_sources_lock)
    run_root = args.run_root.resolve(strict=False)
    assert_run_workspace(run_root, bundle["protected_roots"])
    paths = ensure_fresh_run_paths(run_root)
    for label, input_root in (
        ("NPZ root", npz_root),
        ("reference raw root", reference_raw_root),
        ("candidate raw root", candidate_raw_root),
        ("shared code root", shared_utils.parent.resolve()),
    ):
        if is_within(run_root, input_root) or is_within(input_root, run_root):
            raise RuntimeError(f"run root overlaps {label}")

    shared_cwd = shared_utils.parent.resolve(strict=True)
    if candidate_code.parent.resolve(strict=True) != shared_cwd:
        raise RuntimeError("candidate rectifier and locked utils.py must share one code directory")
    candidate_adjacent_utils = candidate_code.parent / "utils.py"
    if not candidate_adjacent_utils.exists() or not os.path.samefile(
        candidate_adjacent_utils, shared_utils
    ):
        raise RuntimeError("candidate import path does not resolve to the locked shared utils.py")
    reference_adjacent_utils = reference_code.parent / "utils.py"
    if reference_adjacent_utils.exists() and not os.path.samefile(
        reference_adjacent_utils, shared_utils
    ):
        raise RuntimeError("reference script directory shadows the locked shared utils.py")

    rows, selection_identity = read_fixed_selection(selection)
    rectifier_identities = locked_rectifier_identities(
        bundle, reference_code, candidate_code, shared_utils
    )
    identities = {
        "selection": selection_identity,
        "pipeline_contract": file_identity(pipeline_contract, "pipeline_contract"),
        "official_sources_lock": file_identity(official_sources_lock, "official_sources_lock"),
        "rectifiers": rectifier_identities,
        "python": file_identity(python, "python_interpreter"),
        "ffmpeg": file_identity(ffmpeg, "ffmpeg"),
        "ffprobe": file_identity(ffprobe, "ffprobe"),
        "runner": file_identity(Path(__file__), "fixed_10_runner"),
        "contract_utils": file_identity(contract_utils_file, "contract_utils"),
        "compare_script": file_identity(compare_script, "exact_compare_script"),
    }
    if identities["pipeline_contract"]["sha256"] != bundle["contract_sha256"]:
        raise RuntimeError("pipeline contract changed during preflight")
    if identities["official_sources_lock"]["sha256"] != bundle["official_lock_sha256"]:
        raise RuntimeError("official-source lock changed during preflight")

    environment, environment_context = build_environment(
        python, ffmpeg, ffprobe, shared_cwd
    )
    inputs = snapshot_inputs(
        rows,
        npz_root,
        reference_raw_root,
        candidate_raw_root,
        python=python,
        shared_cwd=shared_cwd,
        environment=environment,
    )
    contract_floor = float(bundle["contract"]["storage"]["free_floor_gib"])
    minimum_free_gib = max(HARD_MINIMUM_FREE_GIB, contract_floor)
    preflight_required_gib = minimum_free_gib + RESERVED_OUTPUT_GIB
    disk = disk_status(run_root.parent, preflight_required_gib)
    commands = make_commands(
        rows,
        python=python,
        reference_code=reference_code,
        candidate_code=candidate_code,
        npz_root=npz_root,
        reference_raw_root=reference_raw_root,
        candidate_raw_root=candidate_raw_root,
        reference_root=paths["reference_root"],
        candidate_root=paths["candidate_root"],
        log_root=paths["log_root"],
        report=paths["report"],
        generation_receipt=paths["generation_receipt"],
        shared_utils=shared_utils,
        selection=selection,
        pipeline_contract=pipeline_contract,
        official_sources_lock=official_sources_lock,
        ffmpeg=ffmpeg,
        ffprobe=ffprobe,
        run_root=run_root,
    )
    plan = {
        "schema_version": 1,
        "status": "preflight_passed",
        "created_at": utc_now(),
        "pipeline_release": bundle["pipeline_release"],
        "fixed_cohort_clip_count": len(rows),
        "arm_order": ["reference", "candidate", "exact_comparison"],
        "minimum_free_gib": minimum_free_gib,
        "reserved_output_gib": RESERVED_OUTPUT_GIB,
        "preflight_required_free_gib": preflight_required_gib,
        "disk_preflight": disk,
        "identities": identities,
        "input_snapshot_before": inputs,
        "execution_context": environment_context,
        "outputs": {key: str(value) for key, value in paths.items()},
        "commands": commands,
        "safety": {
            "preexisting_output_allowed": False,
            "overwrite_allowed": False,
            "resume_allowed": False,
            "delete_allowed": False,
            "move_allowed": False,
            "cloud_transfer_allowed": False,
            "failure_policy": "stop immediately and preserve the entire run root",
        },
    }
    plan["run_id"] = canonical_json_sha256(
        {
            "created_at": plan["created_at"],
            "run_root": str(run_root),
            "pipeline_release": plan["pipeline_release"],
            "selection_sha256": identities["selection"]["sha256"],
            "reference_code_sha256": rectifier_identities["reference"]["sha256"],
            "candidate_code_sha256": rectifier_identities["candidate"]["sha256"],
            "input_snapshot_sha256": canonical_json_sha256(inputs),
            "environment_sha256": environment_context["full_environment_sha256"],
        }
    )[:32]
    runtime = {
        "environment": environment,
        "shared_cwd": str(shared_cwd),
        "npz_root": str(npz_root),
        "reference_raw_root": str(reference_raw_root),
        "candidate_raw_root": str(candidate_raw_root),
        "python": str(python),
    }
    return plan, runtime


def _publish_command_receipt(
    receipt: dict[str, Any], paths: dict[str, Path]
) -> None:
    destination = paths["receipt_root"] / f"command_{receipt['sequence']:02d}.json"
    atomic_publish_json(destination, receipt)


def _identity_core(identity: dict[str, Any]) -> dict[str, Any]:
    return {"size": int(identity["size"]), "sha256": str(identity["sha256"])}


def _build_final_pairs(rectifier_receipts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    indexed: dict[tuple[str, str], dict[str, Any]] = {}
    for receipt in rectifier_receipts:
        clip_id = str(receipt["clip_id"])
        arm = str(receipt["arm"])
        outputs = receipt.get("outputs")
        if not isinstance(outputs, list) or len(outputs) != 2:
            raise RuntimeError(f"rectifier receipt has no two-eye outputs: {clip_id}/{arm}")
        for eye, identity in zip(("left", "right"), outputs, strict=True):
            indexed.setdefault((clip_id, eye), {})[arm] = identity
    pairs: list[dict[str, Any]] = []
    for row in FIXED_SELECTION:
        for eye in ("left", "right"):
            arms = indexed.get((row["clip_id"], eye), {})
            if set(arms) != {"reference", "candidate"}:
                raise RuntimeError(
                    f"incomplete generated pair: {row['clip_id']}/{eye}"
                )
            pairs.append(
                {
                    "clip_id": row["clip_id"],
                    "video_id": row["video_id"],
                    "eye": eye,
                    "reference": arms["reference"],
                    "candidate": arms["candidate"],
                }
            )
    if len(pairs) != 20:
        raise RuntimeError("generation evidence must contain exactly 20 stereo eye pairs")
    return pairs


def build_generation_receipt(
    plan: dict[str, Any],
    rectifier_receipts: list[dict[str, Any]],
    input_post_by_arm: dict[str, list[dict[str, Any]]],
    paths: dict[str, Path],
) -> dict[str, Any]:
    if len(rectifier_receipts) != 20:
        raise RuntimeError("generation receipt requires all 20 rectifier commands")
    if set(input_post_by_arm) != {"reference", "candidate"}:
        raise RuntimeError("generation receipt requires both post-arm input snapshots")
    if any(receipt.get("exit_code") != 0 for receipt in rectifier_receipts):
        raise RuntimeError("generation receipt cannot include a failed rectifier command")
    if any(
        receipt.get("environment_sha256")
        != rectifier_receipts[0].get("environment_sha256")
        for receipt in rectifier_receipts
    ):
        raise RuntimeError("rectifier arms did not use one identical environment")
    if any(
        receipt.get("cwd") != rectifier_receipts[0].get("cwd")
        for receipt in rectifier_receipts
    ):
        raise RuntimeError("rectifier arms did not use one identical working directory")
    return {
        "schema_version": 1,
        "status": "generated",
        "run_id": plan["run_id"],
        "generated_at": utc_now(),
        "pipeline_release": plan["pipeline_release"],
        "fixed_cohort": [dict(row) for row in FIXED_SELECTION],
        "preflight_plan": file_identity(paths["provenance"], "preflight_plan"),
        "runner": plan["identities"]["runner"],
        "comparator": plan["identities"]["compare_script"],
        "contract_utils": plan["identities"]["contract_utils"],
        "selection": plan["identities"]["selection"],
        "pipeline_contract": plan["identities"]["pipeline_contract"],
        "official_sources_lock": plan["identities"]["official_sources_lock"],
        "reference_rectifier": plan["identities"]["rectifiers"]["reference"],
        "candidate_rectifier": plan["identities"]["rectifiers"]["candidate"],
        "shared_utils": plan["identities"]["rectifiers"]["shared_utils"],
        "python": plan["identities"]["python"],
        "ffmpeg": plan["identities"]["ffmpeg"],
        "ffprobe": plan["identities"]["ffprobe"],
        "execution_context": plan["execution_context"],
        "input_snapshot_before": plan["input_snapshot_before"],
        "input_snapshot_after_reference": input_post_by_arm["reference"],
        "input_snapshot_after_candidate": input_post_by_arm["candidate"],
        "rectifier_commands": rectifier_receipts,
        # Twenty clip/eye entries, each binding both arm files (40 MP4s).
        "final_eye_pairs": _build_final_pairs(rectifier_receipts),
        "final_eye_pair_count": 20,
        "generated_file_count": 40,
    }


def _require_report_identity(
    observed: Any,
    expected: dict[str, Any],
    *,
    expected_role: str,
    label: str,
) -> None:
    if not isinstance(observed, dict):
        raise RuntimeError(f"comparison report has no {label} identity")
    if observed.get("role") != expected_role or _identity_core(observed) != _identity_core(
        expected
    ):
        raise RuntimeError(f"comparison report {label} identity differs from generation evidence")


def validate_comparison_report(
    report: dict[str, Any],
    generation: dict[str, Any],
    generation_identity: dict[str, Any],
) -> dict[str, Any]:
    if (
        report.get("schema_version") != 3
        or report.get("status") != "pass"
        or report.get("decoded_exact_clip_count") != 10
        or report.get("generation_run_id") != generation["run_id"]
        or report.get("pipeline_release") != generation["pipeline_release"]
    ):
        raise RuntimeError("exact PTS/RGB24 comparison report did not pass the bound run")
    for field, source_field, role in (
        ("manifest", "selection", "comparison_manifest"),
        ("pipeline_contract", "pipeline_contract", "pipeline_contract"),
        ("official_sources_lock", "official_sources_lock", "official_sources_lock"),
        ("reference_code", "reference_rectifier", "reference_rectifier_code"),
        ("candidate_code", "candidate_rectifier", "candidate_rectifier_code"),
        ("shared_utils", "shared_utils", "shared_rectifier_utils"),
        ("ffmpeg", "ffmpeg", "ffmpeg_decoder"),
        ("ffprobe", "ffprobe", "ffprobe_structure_probe"),
    ):
        _require_report_identity(
            report.get(field),
            generation[source_field],
            expected_role=role,
            label=field,
        )
    _require_report_identity(
        report.get("generation_evidence"),
        generation_identity,
        expected_role="rectifier_generation_evidence",
        label="generation_evidence",
    )

    # Bind the report to the complete lock entries.  The candidate may be either
    # pending or scoped-approved; requiring a pending-only ``required_gate`` key
    # would make a successfully promoted implementation impossible to re-audit.
    expected_reference = generation["reference_rectifier"]["lock_entry"]
    expected_candidate = generation["candidate_rectifier"]["lock_entry"]
    if report.get("matched_reference_implementation") != expected_reference:
        raise RuntimeError("comparison report matched the wrong reference implementation")
    if report.get("matched_candidate_implementation") != expected_candidate:
        raise RuntimeError("comparison report matched the wrong candidate implementation")

    results = report.get("results")
    if not isinstance(results, list) or len(results) != 10:
        raise RuntimeError("comparison report must contain exactly 10 ordered results")
    generated_pairs = {
        (item["clip_id"], item["eye"]): item for item in generation["final_eye_pairs"]
    }
    verified_pairs = 0
    for row, result in zip(FIXED_SELECTION, results, strict=True):
        if not isinstance(result, dict) or any(
            result.get(field) != row[field]
            for field in ("clip_id", "video_id", "selection_class")
        ):
            raise RuntimeError("comparison report cohort order/identity mismatch")
        if result.get("decoded_exact") is not True:
            raise RuntimeError(f"comparison result is not exact: {row['clip_id']}")
        eyes = result.get("eyes")
        if not isinstance(eyes, dict) or set(eyes) != {"left", "right"}:
            raise RuntimeError("comparison result does not contain exactly two eyes")
        for eye in ("left", "right"):
            eye_result = eyes[eye]
            if not isinstance(eye_result, dict) or eye_result.get("decoded_exact") is not True:
                raise RuntimeError(f"comparison eye is not exact: {row['clip_id']}/{eye}")
            generated = generated_pairs[(row["clip_id"], eye)]
            _require_report_identity(
                eye_result.get("reference_input"),
                generated["reference"],
                expected_role="reference_rectifier_output",
                label=f"{row['clip_id']}/{eye}/reference",
            )
            _require_report_identity(
                eye_result.get("candidate_input"),
                generated["candidate"],
                expected_role="candidate_rectifier_output",
                label=f"{row['clip_id']}/{eye}/candidate",
            )
            # Close the time-of-check gap after comparator completion.
            for arm in ("reference", "candidate"):
                expected_identity = generated[arm]
                current = file_identity(
                    Path(expected_identity["path"]), f"final_{arm}_{row['clip_id']}_{eye}"
                )
                if _identity_core(current) != _identity_core(expected_identity):
                    raise RuntimeError(
                        f"generated output changed after comparison: {row['clip_id']}/{eye}/{arm}"
                    )
            verified_pairs += 1
    if verified_pairs != 20:
        raise RuntimeError("final-envelope verification did not cover all 20 eye pairs")
    return {
        "report_schema_version": 3,
        "verified_clip_count": 10,
        "verified_eye_pair_count": 20,
        "verified_generated_file_count": 40,
        "exact_pts_and_rgb24": True,
        "all_bound_identities_match": True,
    }


def _assert_preflight_identities(plan: dict[str, Any]) -> None:
    identities = plan["identities"]
    for key in (
        "selection",
        "pipeline_contract",
        "official_sources_lock",
        "python",
        "ffmpeg",
        "ffprobe",
        "runner",
        "contract_utils",
        "compare_script",
    ):
        expected = identities[key]
        stable_expected = {
            name: value for name, value in expected.items() if name != "metadata"
        }
        observed = file_identity(
            Path(stable_expected["path"]), str(stable_expected["role"])
        )
        require_same_identity(observed, stable_expected, key)
    for key in ("reference", "candidate", "shared_utils"):
        expected = identities["rectifiers"][key]
        stable_expected = {name: value for name, value in expected.items() if name != "lock_entry"}
        observed = file_identity(Path(stable_expected["path"]), str(stable_expected["role"]))
        require_same_identity(observed, stable_expected, key)


def execute(plan: dict[str, Any], runtime: dict[str, Any]) -> dict[str, Any]:
    paths = {key: Path(value) for key, value in plan["outputs"].items()}
    run_root = paths["run_root"]
    # One no-replace directory creation is the commit point.  A concurrent or
    # repeated invocation fails here and cannot overwrite an earlier run.
    run_root.mkdir(mode=0o750)
    paths["reference_root"].mkdir()
    paths["candidate_root"].mkdir()
    paths["log_root"].mkdir()
    paths["receipt_root"].mkdir()
    atomic_publish_json(paths["provenance"], plan)

    environment = runtime["environment"]
    if not isinstance(environment, dict):
        raise RuntimeError("internal execution environment is invalid")
    shared_cwd = Path(runtime["shared_cwd"])
    rows = [dict(row) for row in FIXED_SELECTION]
    minimum_free_gib = float(plan["minimum_free_gib"])
    completed_sequences: list[int] = []
    rectifier_receipts: list[dict[str, Any]] = []
    input_post_by_arm: dict[str, list[dict[str, Any]]] = {}
    try:
        _assert_preflight_identities(plan)
        current_arm: str | None = None
        for command in plan["commands"]:
            if command["kind"] == "rectifier":
                arm = str(command["arm"])
                arm_root = paths[f"{arm}_root"]
                clip_root = arm_root / str(command["clip_id"])
                if clip_root.exists() or clip_root.is_symlink():
                    raise RuntimeError(f"rectifier clip output already exists: {clip_root}")
                if current_arm is not None and arm != current_arm:
                    checkpoint = snapshot_inputs(
                        rows,
                        Path(runtime["npz_root"]),
                        Path(runtime["reference_raw_root"]),
                        Path(runtime["candidate_raw_root"]),
                        python=Path(runtime["python"]),
                        shared_cwd=shared_cwd,
                        environment=environment,
                    )
                    require_same_identity(
                        {"inputs": checkpoint},
                        {"inputs": plan["input_snapshot_before"]},
                        f"inputs after {current_arm} arm",
                    )
                    atomic_publish_json(
                        paths["receipt_root"] / f"inputs_after_{current_arm}.json",
                        {"schema_version": 1, "arm": current_arm, "inputs": checkpoint},
                    )
                    input_post_by_arm[current_arm] = checkpoint
                    _assert_preflight_identities(plan)
                current_arm = arm

                receipt = run_logged_command(
                    command,
                    run_root=run_root,
                    shared_cwd=shared_cwd,
                    environment=environment,
                    minimum_free_gib=minimum_free_gib,
                )
                try:
                    receipt["outputs"] = check_output_pair(command, arm_root)
                except BaseException as output_error:
                    receipt["output_validation_error"] = str(output_error)
                    _publish_command_receipt(receipt, paths)
                    raise
                _publish_command_receipt(receipt, paths)
                completed_sequences.append(int(command["sequence"]))
                rectifier_receipts.append(receipt)
                continue

            if current_arm is not None:
                checkpoint = snapshot_inputs(
                    rows,
                    Path(runtime["npz_root"]),
                    Path(runtime["reference_raw_root"]),
                    Path(runtime["candidate_raw_root"]),
                    python=Path(runtime["python"]),
                    shared_cwd=shared_cwd,
                    environment=environment,
                )
                require_same_identity(
                    {"inputs": checkpoint},
                    {"inputs": plan["input_snapshot_before"]},
                    f"inputs after {current_arm} arm",
                )
                atomic_publish_json(
                    paths["receipt_root"] / f"inputs_after_{current_arm}.json",
                    {"schema_version": 1, "arm": current_arm, "inputs": checkpoint},
                )
                input_post_by_arm[current_arm] = checkpoint
                _assert_preflight_identities(plan)
                current_arm = None

            generation = build_generation_receipt(
                plan, rectifier_receipts, input_post_by_arm, paths
            )
            atomic_publish_json(paths["generation_receipt"], generation)
            generation_identity = file_identity(
                paths["generation_receipt"], "generation_receipt"
            )

            receipt = run_logged_command(
                command,
                run_root=run_root,
                shared_cwd=shared_cwd,
                environment=environment,
                minimum_free_gib=minimum_free_gib,
            )
            if not paths["report"].is_file():
                receipt["output_validation_error"] = (
                    "exact comparison command did not create its report"
                )
                _publish_command_receipt(receipt, paths)
                raise RuntimeError("exact comparison command did not create its report")
            comparison = json.loads(read_stable_bytes(paths["report"]).decode("utf-8"))
            receipt["comparison_report"] = file_identity(
                paths["report"], "exact_comparison_report"
            )
            _publish_command_receipt(receipt, paths)
            completed_sequences.append(int(command["sequence"]))

            verification = validate_comparison_report(
                comparison, generation, generation_identity
            )
            _assert_preflight_identities(plan)
            comparison_receipt_path = (
                paths["receipt_root"] / f"command_{int(command['sequence']):02d}.json"
            )
            final_envelope = {
                "schema_version": 1,
                "status": "pass",
                "authority": "sole_promotion_authority",
                "promotion_authorized": False,
                "promotion_eligible_for_owner_review": True,
                "promotion_policy": (
                    "candidate lock promotion still requires human review and explicit owner approval"
                ),
                "run_id": plan["run_id"],
                "finished_at": utc_now(),
                "generation_receipt": generation_identity,
                "comparison_report": file_identity(
                    paths["report"], "exact_comparison_report"
                ),
                "comparison_command_receipt": file_identity(
                    comparison_receipt_path, "comparison_command_receipt"
                ),
                "compare_exit_code": receipt["exit_code"],
                "runner": plan["identities"]["runner"],
                "comparator": plan["identities"]["compare_script"],
                "contract_utils": plan["identities"]["contract_utils"],
                "reference_rectifier": plan["identities"]["rectifiers"]["reference"],
                "candidate_rectifier": plan["identities"]["rectifiers"]["candidate"],
                "shared_utils": plan["identities"]["rectifiers"]["shared_utils"],
                "verification": verification,
                "safety": {
                    "cleanup_attempted": False,
                    "move_attempted": False,
                    "cloud_transfer_attempted": False,
                },
            }
            atomic_publish_json(paths["final_envelope"], final_envelope)

        _assert_preflight_identities(plan)
        result = {
            "schema_version": 1,
            "status": "pass",
            "promotion_authority": False,
            "sole_promotion_authority": file_identity(
                paths["final_envelope"], "final_envelope"
            ),
            "run_id": plan["run_id"],
            "finished_at": utc_now(),
            "completed_sequences": completed_sequences,
            "comparison_report": file_identity(paths["report"], "exact_comparison_report"),
            "run_plan_sha256": sha256_file(paths["provenance"]),
            "final_disk": disk_status(run_root.parent, minimum_free_gib),
        }
        atomic_publish_json(paths["result"], result)
        return result
    except BaseException as error:
        if isinstance(error, CommandFailure):
            _publish_command_receipt(error.receipt, paths)
        failure = {
            "schema_version": 1,
            "status": "failed_preserved",
            "failed_at": utc_now(),
            "error_type": type(error).__name__,
            "error": str(error),
            "completed_sequences": completed_sequences,
            "run_root_preserved": str(run_root),
            "cleanup_attempted": False,
            "move_attempted": False,
            "cloud_transfer_attempted": False,
        }
        try:
            atomic_publish_json(paths["failure"], failure)
        except BaseException:
            # Never mask the original failure and never attempt cleanup.
            pass
        raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--reference-code", type=Path, required=True)
    parser.add_argument("--candidate-code", type=Path, required=True)
    parser.add_argument("--shared-utils", type=Path, required=True)
    parser.add_argument("--npz-root", type=Path, required=True)
    parser.add_argument("--reference-raw-root", type=Path, required=True)
    parser.add_argument("--candidate-raw-root", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path, required=True)
    parser.add_argument("--ffprobe", type=Path, required=True)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--pipeline-contract", type=Path, required=True)
    parser.add_argument(
        "--official-sources-lock", type=Path, default=DEFAULT_OFFICIAL_SOURCES_LOCK
    )
    parser.add_argument("--preflight-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    plan, runtime = prepare(args)
    if args.preflight_only:
        print(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    result = execute(plan, runtime)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
