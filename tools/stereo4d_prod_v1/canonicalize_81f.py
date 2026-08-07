#!/usr/bin/env python3
"""Create physical 81-frame canonical stereo pairs with atomic receipts.

The completed pilot100 workspace is an input/evidence root, never an output.
This program has no delete, move-between-workspaces, archive, or upload action.
Failed staging directories are retained for inspection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable

from contract_utils import (
    assert_run_workspace,
    atomic_publish_text,
    bind_workspace_identity,
    fsync_directory,
    fsync_file,
    load_pipeline_bundle,
    read_json_snapshot,
    read_jsonl_snapshot,
    rectification_record_identity,
    rename_directory_noreplace,
    require_safe_output_path,
    semantic_rectification_manifest_sha256,
    validate_identifier,
    validate_release_plan,
)
from state_store import ItemKey, StateStore


CHUNK_SIZE = 8 * 1024**2
GIB = 1024**3
FPS = 16
FRAMES = 81
WIDTH = 832
HEIGHT = 480


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_write_text(path: Path, text: str, *, allow_identical: bool = False) -> None:
    atomic_publish_text(path, text, allow_identical=allow_identical)


def atomic_write_json(path: Path, payload: dict[str, Any], *, allow_identical: bool = False) -> None:
    atomic_write_text(
        path,
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        allow_identical=allow_identical,
    )


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]], *, allow_identical: bool = False) -> None:
    text = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    )
    atomic_write_text(path, text, allow_identical=allow_identical)


def assert_unique_manifest(rows: list[dict[str, Any]], expected_clips: int) -> None:
    if not rows:
        raise RuntimeError("manifest is empty")
    clip_ids = [
        validate_identifier(row.get("clip_id"), f"manifest[{index}].clip_id")
        for index, row in enumerate(rows)
    ]
    if len(set(clip_ids)) != len(clip_ids):
        raise RuntimeError("manifest contains duplicate clip_id values")
    for index, row in enumerate(rows):
        validate_identifier(row.get("video_id"), f"manifest[{index}].video_id")
    if expected_clips > 0 and len(rows) != expected_clips:
        raise RuntimeError(f"expected {expected_clips} clips, got {len(rows)}")


def tool_identity(binary: str) -> dict[str, Any]:
    resolved_text = shutil.which(binary) or binary
    resolved = Path(resolved_text).resolve(strict=True)
    completed = subprocess.run(
        [binary, "-version"], check=True, capture_output=True, text=True
    )
    first_line = completed.stdout.splitlines()[0] if completed.stdout else ""
    return {
        "size": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
        "version_first_line": first_line,
    }


def ffprobe_video(path: Path, ffprobe: str) -> dict[str, Any]:
    command = [
        ffprobe,
        "-v",
        "error",
        "-count_frames",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,pix_fmt,width,height,r_frame_rate,avg_frame_rate,nb_frames,nb_read_frames,duration",
        "-show_entries",
        "format=duration,size,nb_streams",
        "-of",
        "json",
        str(path),
    ]
    return json.loads(
        subprocess.run(command, check=True, capture_output=True, text=True).stdout
    )


def pts_list(path: Path, ffprobe: str) -> list[str]:
    command = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_frames",
        "-show_entries",
        "stream=time_base",
        "-show_entries",
        "frame=best_effort_timestamp",
        "-of",
        "json",
        str(path),
    ]
    payload = json.loads(
        subprocess.run(command, check=True, capture_output=True, text=True).stdout
    )
    streams = payload.get("streams", [])
    if len(streams) != 1:
        raise RuntimeError(f"expected one video stream for PTS probe: {path}")
    time_base = Fraction(streams[0].get("time_base") or "0/1")
    if time_base <= 0:
        raise RuntimeError(f"invalid video time_base for PTS probe: {path}")

    def integer_timestamp(value: Any) -> int:
        if isinstance(value, bool):
            raise RuntimeError(f"invalid integer video PTS: {value!r}")
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.lstrip("-").isdigit():
            return int(value)
        raise RuntimeError(f"invalid integer video PTS: {value!r}")

    return [
        str(Fraction(integer_timestamp(frame.get("best_effort_timestamp"))) * time_base)
        for frame in payload.get("frames", [])
    ]


def strict_validate(path: Path, ffprobe: str, ffmpeg: str) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"missing or empty canonical video: {path}")
    probe = ffprobe_video(path, ffprobe)
    streams = probe.get("streams", [])
    if len(streams) != 1:
        raise RuntimeError(f"expected one video stream for {path}: {probe}")
    stream = streams[0]
    actual = {
        "codec_name": stream.get("codec_name"),
        "pix_fmt": stream.get("pix_fmt"),
        "width": int(stream.get("width") or 0),
        "height": int(stream.get("height") or 0),
        "fps": str(Fraction(stream.get("avg_frame_rate") or "0/1")),
        "frames": int(stream.get("nb_read_frames") or stream.get("nb_frames") or 0),
        "duration": float(probe.get("format", {}).get("duration") or 0),
    }
    expected = {
        "codec_name": "h264",
        "pix_fmt": "yuv420p",
        "width": WIDTH,
        "height": HEIGHT,
        "fps": str(FPS),
        "frames": FRAMES,
    }
    mismatches = {
        key: (actual[key], value)
        for key, value in expected.items()
        if actual[key] != value
    }
    expected_duration = FRAMES / FPS
    if abs(actual["duration"] - expected_duration) > 0.002:
        mismatches["duration"] = (actual["duration"], expected_duration)
    if mismatches:
        raise RuntimeError(f"canonical spec mismatch for {path}: {mismatches}")

    decode = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(path), "-map", "0:v:0", "-f", "null", "-"],
        check=False,
        capture_output=True,
        text=True,
    )
    if decode.returncode != 0 or decode.stderr.strip():
        raise RuntimeError(f"full decode failed for {path}: {decode.stderr[-4000:]}")
    pts = pts_list(path, ffprobe)
    if len(pts) != FRAMES:
        raise RuntimeError(f"PTS count mismatch for {path}: {len(pts)} != {FRAMES}")
    actual_pts = [Fraction(value) for value in pts]
    expected_pts = [Fraction(index, FPS) for index in range(FRAMES)]
    if actual_pts != expected_pts:
        mismatch = next(
            (index, str(actual_pts[index]), str(expected_pts[index]))
            for index in range(FRAMES)
            if actual_pts[index] != expected_pts[index]
        )
        raise RuntimeError(
            f"canonical PTS grid mismatch for {path}: index/actual/expected={mismatch}"
        )
    return {
        "path": str(path),
        "size": path.stat().st_size,
        "sha256": sha256_file(path),
        "spec": actual,
        "pts_sha256": hashlib.sha256(
            "\n".join(str(value) for value in actual_pts).encode("ascii")
        ).hexdigest(),
        "first_pts": pts[0],
        "last_pts": pts[-1],
    }


def encode_command(ffmpeg: str, source: Path, destination: Path) -> list[str]:
    return [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-vf",
        f"fps={FPS},scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,crop={WIDTH}:{HEIGHT}",
        "-frames:v",
        str(FRAMES),
        "-r",
        str(FPS),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(destination),
    ]


def input_provenance(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"missing or empty rectified input: {path}")
    before = path.stat()
    digest = sha256_file(path)
    after = path.stat()
    stable_fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns")
    if any(getattr(before, field) != getattr(after, field) for field in stable_fields):
        raise RuntimeError(f"rectified input changed while hashing: {path}")
    return {"size": after.st_size, "sha256": digest}


def source_paths(
    native_root: Path,
    row: dict[str, Any],
    rectification_record: dict[str, Any],
) -> dict[str, Path]:
    clip_id = row["clip_id"]
    if all(rectification_record.get(eye, {}).get("path") for eye in ("left", "right")):
        return {
            eye: Path(rectification_record[eye]["path"])
            for eye in ("left", "right")
        }
    if row.get("left_rectified_path") and row.get("right_rectified_path"):
        return {
            "left": Path(row["left_rectified_path"]),
            "right": Path(row["right_rectified_path"]),
        }
    clip_root = native_root / clip_id
    return {
        eye: clip_root / f"{clip_id}-{eye}_rectified.mp4"
        for eye in ("left", "right")
    }


def validate_native_pair_sync(
    paths: dict[str, Path], ffprobe: str
) -> dict[str, Any]:
    probes = {eye: ffprobe_video(path, ffprobe) for eye, path in paths.items()}
    pts = {eye: pts_list(path, ffprobe) for eye, path in paths.items()}
    compact: dict[str, dict[str, Any]] = {}
    for eye in ("left", "right"):
        streams = probes[eye].get("streams", [])
        if len(streams) != 1:
            raise RuntimeError(f"native {eye} must have exactly one video stream")
        stream = streams[0]
        compact[eye] = {
            "width": int(stream.get("width") or 0),
            "height": int(stream.get("height") or 0),
            "fps": str(Fraction(stream.get("avg_frame_rate") or "0/1")),
            "frames": int(stream.get("nb_read_frames") or stream.get("nb_frames") or 0),
            "pts_count": len(pts[eye]),
            "pts_sha256": hashlib.sha256(
                "\n".join(pts[eye]).encode("ascii")
            ).hexdigest(),
            "first_pts": pts[eye][0] if pts[eye] else None,
            "last_pts": pts[eye][-1] if pts[eye] else None,
        }
        if compact[eye]["frames"] != compact[eye]["pts_count"]:
            raise RuntimeError(f"native {eye} frame/PTS count mismatch")
        if (
            compact[eye]["width"] != WIDTH
            or compact[eye]["height"] != HEIGHT
            or compact[eye]["fps"] != "30"
            or compact[eye]["frames"] < FRAMES
        ):
            raise RuntimeError(f"native rectification contract mismatch for {eye}: {compact[eye]}")
    if compact["left"] != compact["right"]:
        raise RuntimeError(f"native left/right timing or shape mismatch: {compact}")
    return {"left": compact["left"], "right": compact["right"], "match": True}


def disk_guard(workspace: Path, free_floor_gib: float, pair_reserve_gib: float, stage: str) -> None:
    free_bytes = shutil.disk_usage(workspace).free
    required = round((free_floor_gib + pair_reserve_gib) * GIB)
    state = {"stage": stage, "free_bytes": free_bytes, "required_bytes": required}
    print("DISK_GUARD " + json.dumps(state, sort_keys=True), flush=True)
    if free_bytes < required:
        raise RuntimeError(f"disk guard failed: {state}")


def materialize_view(source: Path, view: Path, workspace: Path) -> None:
    require_safe_output_path(source, workspace, "canonical pair")
    require_safe_output_path(view, workspace, "canonical dataset view")
    view.parent.mkdir(parents=True, exist_ok=True)
    if view.exists():
        if not view.is_file() or not os.path.samefile(source, view):
            raise RuntimeError(f"dataset view conflicts with canonical pair: {view}")
        return
    try:
        os.link(source, view)
    except FileExistsError:
        if not view.is_file() or not os.path.samefile(source, view):
            raise RuntimeError(f"concurrent dataset-view conflict: {view}")
    fsync_directory(view.parent)


def validate_receipt(
    receipt: dict[str, Any],
    row: dict[str, Any],
    pipeline_release: str,
    release_id: str,
    shard_id: str,
    source_inputs: dict[str, dict[str, Any]],
    config_sha256: str,
    contract_hash: str,
    candidate_manifest_sha256: str,
    rectification_manifest_sha256: str,
    rectification_record_sha256: str,
    native_sync: dict[str, Any],
    ffprobe: str,
    ffmpeg: str,
    pair_dir: Path,
    views: dict[str, Path],
    workspace: Path,
) -> dict[str, Any]:
    expected_bindings = {
        "config_sha256": config_sha256,
        "contract_hash": contract_hash,
        "candidate_manifest_sha256": candidate_manifest_sha256,
        "rectification_manifest_sha256": rectification_manifest_sha256,
        "rectification_record_sha256": rectification_record_sha256,
    }
    for key, value in expected_bindings.items():
        if receipt.get(key) != value:
            raise RuntimeError(f"receipt binding mismatch for {key}")
    expected_identity = {
        "pipeline_release": pipeline_release,
        "release_id": release_id,
        "shard_id": shard_id,
        "clip_id": row["clip_id"],
        "video_id": row["video_id"],
        "status": "canonicalized",
    }
    for key, value in expected_identity.items():
        if receipt.get(key) != value:
            raise RuntimeError(f"receipt identity mismatch for {key}")
    for eye in ("left", "right"):
        if receipt.get("source_inputs", {}).get(eye, {}).get("sha256") != source_inputs[eye]["sha256"]:
            raise RuntimeError(f"receipt source hash mismatch for {eye}")
    if receipt.get("native_sync") != native_sync:
        raise RuntimeError("receipt native left/right synchronization mismatch")
    live: dict[str, Any] = {}
    for eye in ("left", "right"):
        pair_path = pair_dir / f"{eye}.mp4"
        view_path = views[eye]
        declared = receipt.get("outputs", {}).get(eye, {})
        expected_pair_role = pair_path.relative_to(workspace).as_posix()
        expected_view_role = view_path.relative_to(workspace).as_posix()
        if declared.get("pair_path") != expected_pair_role:
            raise RuntimeError(f"receipt pair path mismatch for {eye}")
        if declared.get("dataset_view_path") != expected_view_role:
            raise RuntimeError(f"receipt dataset-view path mismatch for {eye}")
        result = strict_validate(pair_path, ffprobe, ffmpeg)
        if result["sha256"] != declared.get("sha256") or result["size"] != declared.get("size"):
            raise RuntimeError(f"receipt output hash mismatch for {eye}")
        materialize_view(pair_path, view_path, workspace)
        live[eye] = {
            **result,
            "pair_path": str(pair_path),
            "dataset_view_path": str(view_path),
        }
    if live["left"]["pts_sha256"] != live["right"]["pts_sha256"]:
        raise RuntimeError("live left/right PTS mismatch")
    # The live validation above is intentionally independent, but the
    # immutable receipt remains the canonical aggregate-manifest record.  Do
    # not inject run-local timing/action fields: a complete rerun must produce
    # the same manifest bytes.
    return dict(receipt)


def canonicalize_one(
    args: argparse.Namespace,
    row: dict[str, Any],
    candidate_manifest_sha256: str,
    rectification_manifest_sha256: str,
    config: dict[str, Any],
    config_sha256: str,
    contract_hash: str,
    rectification_record: dict[str, Any],
) -> dict[str, Any]:
    clip_id = row["clip_id"]
    sources = source_paths(args.native_root, row, rectification_record)
    source_inputs = {eye: input_provenance(path) for eye, path in sources.items()}
    if os.path.samefile(sources["left"], sources["right"]):
        raise RuntimeError(f"left/right rectified inputs are the same file: {clip_id}")
    if source_inputs["left"]["sha256"] == source_inputs["right"]["sha256"]:
        raise RuntimeError(f"left/right rectified inputs are byte-identical: {clip_id}")
    for eye in ("left", "right"):
        declared = rectification_record.get(eye, {})
        if (
            declared.get("size") != source_inputs[eye]["size"]
            or declared.get("sha256") != source_inputs[eye]["sha256"]
        ):
            raise RuntimeError(f"live native {eye} differs from rectification record")
    native_sync = validate_native_pair_sync(sources, args.ffprobe)
    for eye in ("left", "right"):
        declared = rectification_record.get(eye, {})
        observed = native_sync[eye]
        for declared_field, observed_field in (
            ("decoded_frames", "frames"),
            ("pts_sha256", "pts_sha256"),
            ("first_pts", "first_pts"),
            ("last_pts", "last_pts"),
        ):
            if declared.get(declared_field) != observed[observed_field]:
                raise RuntimeError(
                    f"live native {eye} differs from rectification timing record: {declared_field}"
                )
    rectification_record_sha256 = canonical_json_sha256(
        rectification_record_identity(rectification_record)
    )
    receipt_path = args.receipts_root / f"{clip_id}.json"
    pair_dir = args.output_root / "pairs" / clip_id
    views = {
        eye: args.output_root / eye / f"{clip_id}.mp4" for eye in ("left", "right")
    }
    require_safe_output_path(receipt_path, args.workspace, "canonical receipt")
    require_safe_output_path(pair_dir, args.workspace, "canonical pair directory")
    for eye, view in views.items():
        require_safe_output_path(view, args.workspace, f"canonical {eye} dataset view")

    if receipt_path.is_file():
        return validate_receipt(
            read_json_snapshot(receipt_path)[0],
            row,
            args.pipeline_release,
            args.release_id,
            args.shard_id,
            source_inputs,
            config_sha256,
            contract_hash,
            candidate_manifest_sha256,
            rectification_manifest_sha256,
            rectification_record_sha256,
            native_sync,
            args.ffprobe,
            args.ffmpeg,
            pair_dir,
            views,
            args.workspace,
        )

    precommit_path = pair_dir / "receipt.precommit.json"
    if pair_dir.exists():
        if not precommit_path.is_file():
            raise RuntimeError(f"unreceipted canonical pair directory exists: {pair_dir}")
        prepared, _ = read_json_snapshot(precommit_path)
        recovered = validate_receipt(
            prepared,
            row,
            args.pipeline_release,
            args.release_id,
            args.shard_id,
            source_inputs,
            config_sha256,
            contract_hash,
            candidate_manifest_sha256,
            rectification_manifest_sha256,
            rectification_record_sha256,
            native_sync,
            args.ffprobe,
            args.ffmpeg,
            pair_dir,
            views,
            args.workspace,
        )
        atomic_write_json(receipt_path, recovered, allow_identical=True)
        return recovered

    disk_guard(args.workspace, args.free_floor_gib, args.pair_reserve_gib, clip_id)
    attempt_dir = (
        args.workspace
        / "staging"
        / "canonical"
        / clip_id
        / f"attempt-{uuid.uuid4().hex}"
    )
    require_safe_output_path(attempt_dir, args.workspace, "canonical staging attempt")
    attempt_dir.mkdir(parents=True, exist_ok=False)
    temporary = {eye: attempt_dir / f"{eye}.mp4" for eye in ("left", "right")}
    for eye in ("left", "right"):
        command = encode_command(args.ffmpeg, sources[eye], temporary[eye])
        completed = subprocess.run(command, check=False, capture_output=True, text=True)
        if completed.returncode != 0:
            raise RuntimeError(
                f"ffmpeg failed for {clip_id}/{eye}: {completed.stderr[-4000:]}"
            )
    post_encode_inputs = {
        eye: input_provenance(path) for eye, path in sources.items()
    }
    if post_encode_inputs != source_inputs:
        raise RuntimeError(f"rectified source changed during canonical encoding: {clip_id}")
    staged = {
        eye: strict_validate(temporary[eye], args.ffprobe, args.ffmpeg)
        for eye in ("left", "right")
    }
    for path in temporary.values():
        fsync_file(path)
    fsync_directory(attempt_dir)
    if staged["left"]["pts_sha256"] != staged["right"]["pts_sha256"]:
        raise RuntimeError(f"staged left/right PTS mismatch for {clip_id}")
    if staged["left"]["sha256"] == staged["right"]["sha256"]:
        raise RuntimeError(f"canonical left/right outputs are byte-identical: {clip_id}")
    if {eye: input_provenance(path) for eye, path in sources.items()} != source_inputs:
        raise RuntimeError(f"rectified source changed before canonical commit: {clip_id}")

    final_outputs: dict[str, dict[str, Any]] = {}
    for eye in ("left", "right"):
        pair_path = pair_dir / f"{eye}.mp4"
        final_outputs[eye] = {
            **staged[eye],
            "path": pair_path.relative_to(args.workspace).as_posix(),
            "pair_path": pair_path.relative_to(args.workspace).as_posix(),
            "dataset_view_path": views[eye].relative_to(args.workspace).as_posix(),
        }
    prepared = {
        "schema_version": 1,
        "pipeline_release": args.pipeline_release,
        "release_id": args.release_id,
        "shard_id": args.shard_id,
        "clip_id": clip_id,
        "video_id": row["video_id"],
        "status": "canonicalized",
        "config": config,
        "config_sha256": config_sha256,
        "contract_hash": contract_hash,
        "candidate_manifest_sha256": candidate_manifest_sha256,
        "rectification_manifest_sha256": rectification_manifest_sha256,
        "rectification_record_sha256": rectification_record_sha256,
        "source_inputs": source_inputs,
        "native_sync": native_sync,
        "outputs": final_outputs,
        "lr_pts_match": True,
    }
    atomic_write_json(attempt_dir / "receipt.precommit.json", prepared)
    pair_dir.parent.mkdir(parents=True, exist_ok=True)
    require_safe_output_path(pair_dir, args.workspace, "canonical pair commit")
    rename_directory_noreplace(attempt_dir, pair_dir)
    fsync_directory(pair_dir)
    fsync_directory(pair_dir.parent)
    for eye in ("left", "right"):
        materialize_view(pair_dir / f"{eye}.mp4", views[eye], args.workspace)
    atomic_write_json(receipt_path, prepared, allow_identical=True)
    return prepared


def record_failure(args: argparse.Namespace, row: dict[str, Any], exc: Exception) -> None:
    failure = {
        "schema_version": 1,
        "pipeline_release": args.pipeline_release,
        "release_id": args.release_id,
        "shard_id": args.shard_id,
        "clip_id": row.get("clip_id"),
        "video_id": row.get("video_id"),
        "status": "failed",
        "error_type": type(exc).__name__,
        "error": str(exc),
        "observed_unix_time": time.time(),
    }
    path = (
        args.workspace
        / "receipts"
        / "canonical_failures"
        / str(row.get("clip_id", "unknown"))
        / f"attempt-{uuid.uuid4().hex}.json"
    )
    atomic_write_json(path, failure)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--rectification-manifest", type=Path, required=True)
    parser.add_argument("--release-plan", type=Path, required=True)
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
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--release-id", required=True)
    parser.add_argument("--shard-id", required=True)
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--expected-clips", type=int, default=0)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    args = parser.parse_args()

    bundle = load_pipeline_bundle(args.pipeline_contract, args.official_sources_lock)
    args.pipeline_release = bundle["pipeline_release"]
    args.release_id = validate_identifier(args.release_id, "release_id")
    args.shard_id = validate_identifier(args.shard_id, "shard_id")
    args.worker_id = validate_identifier(args.worker_id, "worker_id")
    plan_identity = validate_release_plan(
        args.release_plan,
        args.manifest,
        args.pipeline_release,
        args.release_id,
        args.shard_id,
        bundle["contract_sha256"],
        bundle["official_lock_sha256"],
        bundle["contract"],
    )
    args.workspace = assert_run_workspace(args.workspace, bundle["protected_roots"])
    args.native_root = args.native_root.resolve(strict=False)
    args.output_root = args.workspace / "artifacts" / "canonical_832x480_16fps_81f"
    args.receipts_root = args.workspace / "receipts" / "canonical_81f"
    args.output_manifest = args.workspace / "manifests" / "canonical_manifest.jsonl"
    args.summary = args.workspace / "manifests" / "canonical_summary.json"
    args.state_db = args.workspace / "state.sqlite3"
    for label, path in (
        ("output_root", args.output_root),
        ("receipts_root", args.receipts_root),
        ("output_manifest", args.output_manifest),
        ("summary", args.summary),
        ("state_db", args.state_db),
    ):
        require_safe_output_path(path, args.workspace, label)
    workspace_identity = {
        "schema_version": 1,
        "pipeline_release": args.pipeline_release,
        "release_id": args.release_id,
        "shard_id": args.shard_id,
        "pipeline_contract_sha256": bundle["contract_sha256"],
        "official_sources_lock_sha256": bundle["official_lock_sha256"],
        **plan_identity,
    }
    bind_workspace_identity(args.workspace, workspace_identity)
    storage_contract = bundle["contract"].get("storage", {})
    args.free_floor_gib = float(storage_contract["free_floor_gib"])
    args.pair_reserve_gib = 0.5

    rows, candidate_manifest_sha256 = read_jsonl_snapshot(args.manifest)
    if candidate_manifest_sha256 != plan_identity["shard_manifest_sha256"]:
        raise RuntimeError("candidate shard changed after release-plan validation")
    assert_unique_manifest(rows, args.expected_clips)
    rectification_rows, _ = read_jsonl_snapshot(args.rectification_manifest)
    rectification_by_id = {
        row.get("clip_id"): row for row in rectification_rows
    }
    candidates_by_id = {row["clip_id"]: row for row in rows}
    candidate_ids = set(candidates_by_id)
    if len(rectification_by_id) != len(rectification_rows):
        raise RuntimeError("rectification manifest contains duplicate clip_id values")
    if not candidate_ids <= set(rectification_by_id):
        raise RuntimeError("rectification manifest is missing candidate clips")
    approved_identities = {
        (item["code_revision"], item["script_sha256"])
        for item in bundle["approved_rectifiers"]
    }
    for clip_id in candidate_ids:
        record = rectification_by_id[clip_id]
        if record.get("status") not in {
            "rectified",
            "verified_existing",
        }:
            raise RuntimeError(f"rectification record is not successful: {clip_id}")
        candidate = candidates_by_id[clip_id]
        if record.get("video_id") != candidate["video_id"]:
            raise RuntimeError(f"rectification video_id differs from candidate: {clip_id}")
        if record.get("npz", {}).get("raw_video_id") != candidate["video_id"]:
            raise RuntimeError(f"rectification NPZ raw_video_id differs from candidate: {clip_id}")
        implementation_identity = (
            record.get("official_code_revision"),
            record.get("rectifier_sha256"),
        )
        if implementation_identity not in approved_identities:
            raise RuntimeError(f"rectification implementation is not approved by lock: {clip_id}")
    rectification_manifest_sha256 = semantic_rectification_manifest_sha256(
        rectification_rows
    )
    config = {
        "physical_contract": {
            "width": WIDTH,
            "height": HEIGHT,
            "fps": FPS,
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
        "canonicalizer_script_sha256": sha256_file(Path(__file__)),
        "pipeline_contract_sha256": bundle["contract_sha256"],
        "official_sources_lock_sha256": bundle["official_lock_sha256"],
        "ffmpeg": tool_identity(args.ffmpeg),
        "ffprobe": tool_identity(args.ffprobe),
    }
    config_sha256 = canonical_json_sha256(config)
    contract_hash = hashlib.sha256(
        "\0".join(
            (
                config_sha256,
                candidate_manifest_sha256,
                rectification_manifest_sha256,
            )
        ).encode("ascii")
    ).hexdigest()

    records: list[dict[str, Any]] = []
    failures = 0
    with StateStore(args.state_db) as state_store:
        for index, row in enumerate(rows, start=1):
            print(f"CANONICAL_81F {index}/{len(rows)} {row['clip_id']}", flush=True)
            key = ItemKey(
                pipeline_release=args.pipeline_release,
                release_id=args.release_id,
                shard_id=args.shard_id,
                stage="canonical_81f",
                item_id=row["clip_id"],
                contract_hash=contract_hash,
            )
            claim = state_store.claim(
                key, args.worker_id, retry_failed=args.retry_failed
            )
            if claim["outcome"] == "blocked":
                receipt_path = args.receipts_root / f"{row['clip_id']}.json"
                pair_dir = args.output_root / "pairs" / row["clip_id"]
                if receipt_path.is_file() or pair_dir.is_dir():
                    try:
                        record = canonicalize_one(
                            args,
                            row,
                            candidate_manifest_sha256,
                            rectification_manifest_sha256,
                            config,
                            config_sha256,
                            contract_hash,
                            rectification_by_id[row["clip_id"]],
                        )
                        receipt_role = receipt_path.relative_to(args.workspace).as_posix()
                        state_store.complete(key, claim["attempt_id"], receipt_role)
                        records.append(record)
                        continue
                    except Exception as recovery_error:
                        print(
                            f"RECOVERY_FAILED {row['clip_id']}: {recovery_error}",
                            file=sys.stderr,
                            flush=True,
                        )
                failures += 1
                exc = RuntimeError(f"item is already claimed without a valid receipt: {claim}")
                record_failure(args, row, exc)
                print(f"BLOCKED {row['clip_id']}: {claim}", file=sys.stderr, flush=True)
                continue
            try:
                expected_receipt_path = (
                    args.receipts_root / f"{row['clip_id']}.json"
                ).relative_to(args.workspace).as_posix()
                if (
                    claim["outcome"] == "already_complete"
                    and claim.get("receipt_path") != expected_receipt_path
                ):
                    raise RuntimeError(
                        "completed state points to a different receipt path"
                    )
                record = canonicalize_one(
                    args,
                    row,
                    candidate_manifest_sha256,
                    rectification_manifest_sha256,
                    config,
                    config_sha256,
                    contract_hash,
                    rectification_by_id[row["clip_id"]],
                )
                records.append(record)
                if claim["outcome"] != "already_complete":
                    state_store.complete(
                        key,
                        claim["attempt_id"],
                        expected_receipt_path,
                    )
            except Exception as exc:
                failures += 1
                record_failure(args, row, exc)
                if claim["outcome"] == "already_complete":
                    state_store.invalidate_complete(
                        key,
                        claim.get("receipt_path"),
                        {"error_type": type(exc).__name__, "error": str(exc)},
                    )
                else:
                    state_store.fail(
                        key,
                        claim["attempt_id"],
                        {"error_type": type(exc).__name__, "error": str(exc)},
                    )
                print(
                    f"FAILED {row['clip_id']}: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )

    summary = {
        "schema_version": 1,
        "pipeline_release": args.pipeline_release,
        "release_id": args.release_id,
        "shard_id": args.shard_id,
        "selected_count": len(rows),
        "successful_count": len(records),
        "failed_count": failures,
        "physical_contract": {"width": WIDTH, "height": HEIGHT, "fps": FPS, "frames": FRAMES},
        "caption_input_contract": "sample final left-eye frames 0..80 only",
        "candidate_manifest_sha256": candidate_manifest_sha256,
        "rectification_manifest_sha256": rectification_manifest_sha256,
        "config_sha256": config_sha256,
        "contract_hash": contract_hash,
        "pipeline_contract_sha256": bundle["contract_sha256"],
        "official_sources_lock_sha256": bundle["official_lock_sha256"],
        "release_plan_sha256": plan_identity["release_plan_sha256"],
        "shard_manifest_sha256": plan_identity["shard_manifest_sha256"],
        "status": "complete" if failures == 0 and len(records) == len(rows) else "partial_or_failed",
    }
    if summary["status"] != "complete":
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
        return 1

    write_jsonl(args.output_manifest, records, allow_identical=True)
    summary["canonical_manifest_sha256"] = sha256_file(args.output_manifest)
    atomic_write_json(args.summary, summary, allow_identical=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
