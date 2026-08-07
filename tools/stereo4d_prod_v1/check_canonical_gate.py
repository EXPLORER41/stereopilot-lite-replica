#!/usr/bin/env python3
"""Independent fail-closed gate for a physical-81-frame canonical shard."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

from contract_utils import (
    assert_run_workspace,
    load_pipeline_bundle,
    read_json_snapshot,
    read_jsonl_snapshot,
    require_safe_output_path,
    semantic_rectification_manifest_sha256,
    validate_identifier,
    validate_release_plan,
    verify_workspace_identity,
)


FRAMES = 81
FPS = 16
WIDTH = 832
HEIGHT = 480


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024**2):
            digest.update(chunk)
    return digest.hexdigest()


def probe(path: Path, ffprobe: str) -> tuple[dict[str, Any], list[Fraction]]:
    stream_payload = json.loads(
        subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_frames,nb_read_frames,time_base",
                "-show_entries",
                "format=duration,nb_streams",
                "-of",
                "json",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    pts_payload = json.loads(
        subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_frames",
                "-show_entries",
                "frame=best_effort_timestamp",
                "-of",
                "json",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    streams = stream_payload.get("streams", [])
    if len(streams) != 1:
        raise RuntimeError(f"expected exactly one video stream: {path}")
    time_base = Fraction(streams[0].get("time_base") or "0/1")
    if time_base <= 0:
        raise RuntimeError(f"invalid video time_base: {path}")

    def integer_timestamp(value: Any) -> int:
        if isinstance(value, bool):
            raise RuntimeError(f"invalid integer video PTS: {value!r}")
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.lstrip("-").isdigit():
            return int(value)
        raise RuntimeError(f"invalid integer video PTS: {value!r}")

    pts = [
        Fraction(integer_timestamp(frame.get("best_effort_timestamp"))) * time_base
        for frame in pts_payload.get("frames", [])
    ]
    return stream_payload, pts


def validate_video(path: Path, ffprobe: str, ffmpeg: str) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"missing or empty canonical video: {path}")
    payload, pts = probe(path, ffprobe)
    streams = payload.get("streams", [])
    if len(streams) != 1:
        raise RuntimeError(f"expected exactly one video stream: {path}")
    stream = streams[0]
    observed = {
        "codec_name": stream.get("codec_name"),
        "pix_fmt": stream.get("pix_fmt"),
        "width": int(stream.get("width") or 0),
        "height": int(stream.get("height") or 0),
        "fps": str(Fraction(stream.get("avg_frame_rate") or "0/1")),
        "frames": int(stream.get("nb_read_frames") or stream.get("nb_frames") or 0),
    }
    expected = {
        "codec_name": "h264",
        "pix_fmt": "yuv420p",
        "width": WIDTH,
        "height": HEIGHT,
        "fps": str(FPS),
        "frames": FRAMES,
    }
    if observed != expected:
        raise RuntimeError(f"canonical contract mismatch for {path}: {observed}")
    expected_pts = [Fraction(index, FPS) for index in range(FRAMES)]
    if pts != expected_pts:
        raise RuntimeError(f"canonical PTS mismatch for {path}")
    completed = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(path), "-map", "0:v:0", "-f", "null", "-"],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0 or completed.stderr.strip():
        raise RuntimeError(f"full decode failed for {path}: {completed.stderr[-4000:]}")
    return {
        "size": path.stat().st_size,
        "sha256": sha256_file(path),
        "pts_sha256": hashlib.sha256(
            "\n".join(str(item) for item in pts).encode("ascii")
        ).hexdigest(),
    }


def exact_mp4_stems(path: Path, workspace: Path) -> set[str]:
    require_safe_output_path(path, workspace, "canonical view directory")
    if not path.is_dir():
        raise RuntimeError(f"required directory is missing: {path}")
    extras = [
        item
        for item in path.iterdir()
        if item.is_symlink() or not item.is_file() or item.suffix != ".mp4"
    ]
    if extras:
        raise RuntimeError(f"unexpected canonical-view entries under {path}: {extras[:5]}")
    for item in path.iterdir():
        require_safe_output_path(item, workspace, "canonical view file")
    return {item.stem for item in path.iterdir()}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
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
    parser.add_argument("--release-id", required=True)
    parser.add_argument("--shard-id", required=True)
    parser.add_argument("--expected-clips", type=int, default=0)
    parser.add_argument("--status-file", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    args = parser.parse_args()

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
    workspace_identity = {
        "schema_version": 1,
        "pipeline_release": bundle["pipeline_release"],
        "release_id": args.release_id,
        "shard_id": args.shard_id,
        "pipeline_contract_sha256": bundle["contract_sha256"],
        "official_sources_lock_sha256": bundle["official_lock_sha256"],
        **plan_identity,
    }
    verify_workspace_identity(args.workspace, workspace_identity)
    args.summary = args.workspace / "manifests" / "canonical_summary.json"
    args.manifest = args.workspace / "manifests" / "canonical_manifest.jsonl"
    args.canonical_root = args.workspace / "artifacts" / "canonical_832x480_16fps_81f"
    args.receipts_root = args.workspace / "receipts" / "canonical_81f"
    for label, path in (
        ("canonical summary", args.summary),
        ("canonical manifest", args.manifest),
        ("canonical root", args.canonical_root),
        ("canonical receipts", args.receipts_root),
    ):
        require_safe_output_path(path, args.workspace, label)

    required = [
        args.summary,
        args.manifest,
        args.candidates,
        args.rectification_manifest,
    ]
    if args.status_file is not None:
        required.append(args.status_file)
    for path in required:
        if not path.is_file():
            raise RuntimeError(f"required artifact is missing: {path}")
    if args.status_file is not None and args.status_file.read_text(encoding="utf-8").strip() != "0":
        raise RuntimeError(f"canonical stage did not exit zero: {args.status_file}")

    candidates, candidate_sha = read_jsonl_snapshot(args.candidates)
    if candidate_sha != plan_identity["shard_manifest_sha256"]:
        raise RuntimeError("candidate shard changed after release-plan validation")
    records, manifest_sha = read_jsonl_snapshot(args.manifest)
    candidate_ids = [
        validate_identifier(row.get("clip_id"), f"candidate[{index}].clip_id")
        for index, row in enumerate(candidates)
    ]
    for index, row in enumerate(candidates):
        validate_identifier(row.get("video_id"), f"candidate[{index}].video_id")
    if len(set(candidate_ids)) != len(candidate_ids):
        raise RuntimeError("candidate manifest contains duplicate clip_id")
    expected_count = args.expected_clips or len(candidates)
    if len(candidates) != expected_count:
        raise RuntimeError(f"expected {expected_count} candidates, got {len(candidates)}")
    if len(records) != expected_count:
        raise RuntimeError(f"expected {expected_count} canonical records, got {len(records)}")
    record_by_id = {row.get("clip_id"): row for row in records}
    if set(record_by_id) != set(candidate_ids) or len(record_by_id) != len(records):
        raise RuntimeError("canonical manifest scope does not exactly match candidates")

    summary, _ = read_json_snapshot(args.summary)
    rectification_rows, _ = read_jsonl_snapshot(args.rectification_manifest)
    rectification_sha = semantic_rectification_manifest_sha256(
        rectification_rows
    )
    rectification_by_id = {row.get("clip_id"): row for row in rectification_rows}
    if len(rectification_by_id) != len(rectification_rows):
        raise RuntimeError("rectification manifest contains duplicate clip_id values")
    approved_rectifiers = {
        (item["code_revision"], item["script_sha256"])
        for item in bundle["approved_rectifiers"]
    }
    candidate_by_id = {row["clip_id"]: row for row in candidates}
    for clip_id, candidate in candidate_by_id.items():
        rectification = rectification_by_id.get(clip_id)
        if rectification is None:
            raise RuntimeError(f"missing rectification record: {clip_id}")
        if rectification.get("status") not in {"rectified", "verified_existing"}:
            raise RuntimeError(f"rectification record is not successful: {clip_id}")
        if (
            rectification.get("video_id") != candidate["video_id"]
            or rectification.get("npz", {}).get("raw_video_id") != candidate["video_id"]
        ):
            raise RuntimeError(f"rectification source identity mismatch: {clip_id}")
        if (
            rectification.get("official_code_revision"),
            rectification.get("rectifier_sha256"),
        ) not in approved_rectifiers:
            raise RuntimeError(f"rectification implementation is not approved: {clip_id}")
        rectified_paths: dict[str, Path] = {}
        rectified_hashes: dict[str, str] = {}
        for eye in ("left", "right"):
            declared = rectification.get(eye, {})
            source_path = Path(declared.get("path", ""))
            if source_path.is_symlink() or not source_path.is_file():
                raise RuntimeError(f"rectification source is missing or symlinked: {clip_id}/{eye}")
            source_hash = sha256_file(source_path)
            if declared.get("size") != source_path.stat().st_size or declared.get("sha256") != source_hash:
                raise RuntimeError(f"rectification source hash/size mismatch: {clip_id}/{eye}")
            rectified_paths[eye] = source_path
            rectified_hashes[eye] = source_hash
        if os.path.samefile(rectified_paths["left"], rectified_paths["right"]):
            raise RuntimeError(f"rectification eyes are one file: {clip_id}")
        if rectified_hashes["left"] == rectified_hashes["right"]:
            raise RuntimeError(f"rectification eyes are byte-identical: {clip_id}")
    expected_summary = {
        "pipeline_release": bundle["pipeline_release"],
        "release_id": args.release_id,
        "shard_id": args.shard_id,
        "selected_count": expected_count,
        "successful_count": expected_count,
        "failed_count": 0,
        "status": "complete",
        "candidate_manifest_sha256": candidate_sha,
        "rectification_manifest_sha256": rectification_sha,
        "canonical_manifest_sha256": manifest_sha,
        "pipeline_contract_sha256": bundle["contract_sha256"],
        "official_sources_lock_sha256": bundle["official_lock_sha256"],
        "release_plan_sha256": plan_identity["release_plan_sha256"],
        "shard_manifest_sha256": plan_identity["shard_manifest_sha256"],
    }
    for key, value in expected_summary.items():
        if summary.get(key) != value:
            raise RuntimeError(f"summary mismatch for {key}: {summary.get(key)!r} != {value!r}")
    if summary.get("physical_contract") != {
        "width": WIDTH,
        "height": HEIGHT,
        "fps": FPS,
        "frames": FRAMES,
    }:
        raise RuntimeError("summary does not declare the physical 81-frame contract")

    expected_stems = set(candidate_ids)
    if exact_mp4_stems(args.canonical_root / "left", args.workspace) != expected_stems:
        raise RuntimeError("left dataset-view scope mismatch")
    if exact_mp4_stems(args.canonical_root / "right", args.workspace) != expected_stems:
        raise RuntimeError("right dataset-view scope mismatch")
    pairs_root = args.canonical_root / "pairs"
    require_safe_output_path(pairs_root, args.workspace, "canonical pairs root")
    if not pairs_root.is_dir():
        raise RuntimeError("canonical pairs root is missing")
    pair_entries = list(pairs_root.iterdir())
    if any(item.is_symlink() or not item.is_dir() for item in pair_entries):
        raise RuntimeError("canonical pairs root has unexpected non-directory entries")
    for item in pair_entries:
        require_safe_output_path(item, args.workspace, "canonical pair directory")
    pair_stems = {item.name for item in pair_entries}
    if pair_stems != expected_stems:
        raise RuntimeError("canonical pair-directory scope mismatch")

    config_sha = summary.get("config_sha256")
    contract_hash = summary.get("contract_hash")
    if not isinstance(config_sha, str) or len(config_sha) != 64:
        raise RuntimeError("summary has no valid config_sha256")
    if not isinstance(contract_hash, str) or len(contract_hash) != 64:
        raise RuntimeError("summary has no valid contract_hash")
    for clip_id in candidate_ids:
        record = record_by_id[clip_id]
        receipt_path = args.receipts_root / f"{clip_id}.json"
        require_safe_output_path(receipt_path, args.workspace, "canonical receipt")
        if not receipt_path.is_file():
            raise RuntimeError(f"missing canonical receipt: {receipt_path}")
        receipt, _ = read_json_snapshot(receipt_path)
        if receipt != record:
            raise RuntimeError(f"canonical manifest record differs from receipt: {clip_id}")
        expected_identity = {
            "pipeline_release": summary.get("pipeline_release"),
            "release_id": summary.get("release_id"),
            "shard_id": summary.get("shard_id"),
            "clip_id": clip_id,
            "video_id": next(
                row["video_id"] for row in candidates if row["clip_id"] == clip_id
            ),
            "status": "canonicalized",
        }
        for payload_name, payload in (("record", record), ("receipt", receipt)):
            for key, value in expected_identity.items():
                if payload.get(key) != value:
                    raise RuntimeError(
                        f"{payload_name} {clip_id} identity mismatch for {key}"
                    )
        for payload_name, payload in (("record", record), ("receipt", receipt)):
            for key, value in (
                ("candidate_manifest_sha256", candidate_sha),
                ("rectification_manifest_sha256", rectification_sha),
                ("config_sha256", config_sha),
                ("contract_hash", contract_hash),
            ):
                if payload.get(key) != value:
                    raise RuntimeError(f"{payload_name} {clip_id} binding mismatch for {key}")
        live_eyes: dict[str, dict[str, Any]] = {}
        pair_paths: dict[str, Path] = {}
        for eye in ("left", "right"):
            pair_path = args.canonical_root / "pairs" / clip_id / f"{eye}.mp4"
            view_path = args.canonical_root / eye / f"{clip_id}.mp4"
            require_safe_output_path(pair_path, args.workspace, "canonical pair video")
            require_safe_output_path(view_path, args.workspace, "canonical view video")
            if pair_path.is_symlink() or view_path.is_symlink():
                raise RuntimeError(f"canonical output may not be a symlink: {clip_id}/{eye}")
            if not pair_path.is_file() or not view_path.is_file():
                raise RuntimeError(f"missing {eye} canonical output for {clip_id}")
            if not os.path.samefile(pair_path, view_path):
                raise RuntimeError(f"dataset view is not the canonical pair inode: {view_path}")
            live = validate_video(pair_path, args.ffprobe, args.ffmpeg)
            live_eyes[eye] = live
            pair_paths[eye] = pair_path
            declared = record.get("outputs", {}).get(eye, {})
            receipt_declared = receipt.get("outputs", {}).get(eye, {})
            expected_pair_role = pair_path.relative_to(args.workspace).as_posix()
            expected_view_role = view_path.relative_to(args.workspace).as_posix()
            if declared.get("pair_path") != expected_pair_role:
                raise RuntimeError(f"record pair path mismatch for {clip_id}/{eye}")
            if declared.get("dataset_view_path") != expected_view_role:
                raise RuntimeError(f"record view path mismatch for {clip_id}/{eye}")
            if receipt_declared != declared:
                raise RuntimeError(f"receipt/record output mismatch for {clip_id}/{eye}")
            if live["sha256"] != declared.get("sha256") or live["size"] != declared.get("size"):
                raise RuntimeError(f"live {eye} hash/size mismatch for {clip_id}")
            if live["pts_sha256"] != declared.get("pts_sha256"):
                raise RuntimeError(f"live {eye} PTS identity mismatch for {clip_id}")
        if os.path.samefile(pair_paths["left"], pair_paths["right"]):
            raise RuntimeError(f"canonical eyes are one file: {clip_id}")
        if live_eyes["left"]["sha256"] == live_eyes["right"]["sha256"]:
            raise RuntimeError(f"canonical eyes are byte-identical: {clip_id}")
        if live_eyes["left"]["pts_sha256"] != live_eyes["right"]["pts_sha256"]:
            raise RuntimeError(f"canonical live left/right PTS mismatch for {clip_id}")

    result = {
        "status": "pass",
        "clip_count": expected_count,
        "physical_contract": {"width": WIDTH, "height": HEIGHT, "fps": FPS, "frames": FRAMES},
        "candidate_manifest_sha256": candidate_sha,
        "rectification_manifest_sha256": rectification_sha,
        "canonical_manifest_sha256": manifest_sha,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
