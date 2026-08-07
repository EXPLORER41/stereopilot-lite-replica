#!/usr/bin/env python3
"""Receipt-backed technical QA for physical 81-frame stereo pairs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from contract_utils import (
    assert_run_workspace,
    atomic_publish_bytes,
    atomic_publish_text,
    bind_workspace_identity,
    load_pipeline_bundle,
    read_json_snapshot,
    read_jsonl_snapshot,
    require_safe_output_path,
    validate_identifier,
    validate_release_plan,
)
from state_store import ItemKey, StateStore


FRAMES = 81
WIDTH = 832
HEIGHT = 480
SAMPLE_FRAMES = (0, 40, 80)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024**2):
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


def atomic_write_bytes(path: Path, payload: bytes, *, allow_identical: bool = False) -> None:
    atomic_publish_bytes(path, payload, allow_identical=allow_identical)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]], *, allow_identical: bool = False) -> None:
    atomic_write_text(
        path,
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
        ),
        allow_identical=allow_identical,
    )


def decode_all(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV cannot open {path}")
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        capture.release()
    if len(frames) != FRAMES:
        raise RuntimeError(f"decoded frame count for {path}: {len(frames)} != {FRAMES}")
    if any(frame.shape != (HEIGHT, WIDTH, 3) for frame in frames):
        raise RuntimeError(f"decoded frame shapes for {path}: {sorted({frame.shape for frame in frames})}")
    return frames


def longest_true_run(values: list[bool]) -> int:
    longest = current = 0
    for value in values:
        current = current + 1 if value else 0
        longest = max(longest, current)
    return longest


def eye_metrics(frames: list[np.ndarray]) -> dict[str, Any]:
    grays = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in frames]
    near_black = [float(np.mean(gray <= 10)) for gray in grays]
    border_near_black = []
    for gray in grays:
        border = np.concatenate(
            [
                gray[:8, :].reshape(-1),
                gray[-8:, :].reshape(-1),
                gray[:, :8].reshape(-1),
                gray[:, -8:].reshape(-1),
            ]
        )
        border_near_black.append(float(np.mean(border <= 10)))
    frame_mad = [
        float(np.mean(cv2.absdiff(grays[index - 1], grays[index])))
        for index in range(1, len(grays))
    ]
    frozen = [value < 1.0 for value in frame_mad]
    return {
        "mean_near_black_fraction": float(np.mean(near_black)),
        "max_near_black_fraction": float(np.max(near_black)),
        "mean_border_near_black_fraction": float(np.mean(border_near_black)),
        "max_border_near_black_fraction": float(np.max(border_near_black)),
        "frame_delta_mad_min": float(np.min(frame_mad)),
        "frame_delta_mad_median": float(np.median(frame_mad)),
        "low_change_pair_count_mad_lt_1": int(sum(frozen)),
        "low_change_pair_fraction_mad_lt_1": float(np.mean(frozen)),
        "longest_low_change_run_mad_lt_1": longest_true_run(frozen),
    }


def vertical_disparity(left: np.ndarray, right: np.ndarray) -> dict[str, Any]:
    left_gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    detector = cv2.ORB_create(nfeatures=2500)
    left_kp, left_desc = detector.detectAndCompute(left_gray, None)
    right_kp, right_desc = detector.detectAndCompute(right_gray, None)
    if left_desc is None or right_desc is None:
        return {"match_count": 0, "status": "insufficient_features"}
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(
        matcher.match(left_desc, right_desc), key=lambda match: match.distance
    )
    kept = [match for match in matches[:300] if match.distance <= 64]
    if not kept:
        return {"match_count": 0, "status": "insufficient_matches"}
    vertical = np.asarray(
        [
            abs(left_kp[match.queryIdx].pt[1] - right_kp[match.trainIdx].pt[1])
            for match in kept
        ],
        dtype=np.float64,
    )
    return {
        "status": "measured",
        "match_count": len(kept),
        "median_abs_vertical_px": float(np.median(vertical)),
        "p95_abs_vertical_px": float(np.percentile(vertical, 95)),
        "max_abs_vertical_px": float(np.max(vertical)),
    }


def create_contact_sheet(
    clip_id: str,
    left: list[np.ndarray],
    right: list[np.ndarray],
    output: Path,
    workspace: Path,
) -> dict[str, Any]:
    rows = []
    for index in SAMPLE_FRAMES:
        left_frame = left[index].copy()
        right_frame = right[index].copy()
        cv2.putText(
            left_frame,
            f"{clip_id} frame {index} LEFT",
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            right_frame,
            f"frame {index} RIGHT",
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        rows.append(np.hstack([left_frame, right_frame]))
    sheet = np.vstack(rows)
    encoded_ok, encoded = cv2.imencode(
        ".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 90]
    )
    if not encoded_ok:
        raise RuntimeError(f"failed to encode contact sheet for {clip_id}")
    atomic_write_bytes(output, encoded.tobytes(), allow_identical=True)
    return {
        "path": output.relative_to(workspace).as_posix(),
        "size": output.stat().st_size,
        "sha256": sha256_file(output),
    }


def canonical_paths(record: dict[str, Any], workspace: Path) -> dict[str, Path]:
    paths = {
        eye: workspace / record["outputs"][eye]["pair_path"]
        for eye in ("left", "right")
    }
    for eye, path in paths.items():
        require_safe_output_path(path, workspace, f"canonical_{eye}")
        if path.is_symlink():
            raise RuntimeError(f"canonical input may not be a symlink: {path}")
    return paths


def validate_canonical_record(
    record: dict[str, Any],
    candidate: dict[str, Any],
    workspace: Path,
    pipeline_release: str,
    release_id: str,
    shard_id: str,
    candidate_manifest_sha256: str,
) -> dict[str, Path]:
    expected_identity = {
        "pipeline_release": pipeline_release,
        "release_id": release_id,
        "shard_id": shard_id,
        "clip_id": candidate["clip_id"],
        "video_id": candidate["video_id"],
        "status": "canonicalized",
        "candidate_manifest_sha256": candidate_manifest_sha256,
    }
    for field, expected in expected_identity.items():
        if record.get(field) != expected:
            raise RuntimeError(f"canonical record identity mismatch for {field}")
    paths = canonical_paths(record, workspace)
    pts_hashes: list[str] = []
    for eye, path in paths.items():
        clip_id = candidate["clip_id"]
        expected_pair_role = (
            Path("artifacts")
            / "canonical_832x480_16fps_81f"
            / "pairs"
            / clip_id
            / f"{eye}.mp4"
        ).as_posix()
        expected_view_role = (
            Path("artifacts")
            / "canonical_832x480_16fps_81f"
            / eye
            / f"{clip_id}.mp4"
        ).as_posix()
        declared = record.get("outputs", {}).get(eye, {})
        if declared.get("pair_path") != expected_pair_role or declared.get("path") != expected_pair_role:
            raise RuntimeError(f"canonical pair role mismatch for {clip_id}/{eye}")
        if declared.get("dataset_view_path") != expected_view_role:
            raise RuntimeError(f"canonical view role mismatch for {clip_id}/{eye}")
        view = workspace / expected_view_role
        require_safe_output_path(view, workspace, "canonical dataset view")
        if path.is_symlink() or view.is_symlink() or not path.is_file() or not view.is_file():
            raise RuntimeError(f"canonical pair/view is missing or symlinked: {clip_id}/{eye}")
        if not os.path.samefile(path, view):
            raise RuntimeError(f"canonical pair/view inode mismatch: {clip_id}/{eye}")
        if declared.get("size") != path.stat().st_size or declared.get("sha256") != sha256_file(path):
            raise RuntimeError(f"canonical record hash/size mismatch: {clip_id}/{eye}")
        spec = declared.get("spec", {})
        for field, expected in (
            ("codec_name", "h264"),
            ("pix_fmt", "yuv420p"),
            ("width", WIDTH),
            ("height", HEIGHT),
            ("fps", "16"),
            ("frames", FRAMES),
        ):
            if spec.get(field) != expected:
                raise RuntimeError(f"canonical declared spec mismatch: {clip_id}/{eye}/{field}")
        pts_hash = declared.get("pts_sha256")
        if not isinstance(pts_hash, str) or len(pts_hash) != 64:
            raise RuntimeError(f"canonical PTS identity is invalid: {clip_id}/{eye}")
        pts_hashes.append(pts_hash)
    if len(set(pts_hashes)) != 1 or record.get("lr_pts_match") is not True:
        raise RuntimeError(f"canonical left/right PTS declaration mismatch: {candidate['clip_id']}")
    if os.path.samefile(paths["left"], paths["right"]):
        raise RuntimeError(f"canonical left/right eyes resolve to one file: {candidate['clip_id']}")
    return paths


def validate_existing_receipt(
    receipt: dict[str, Any],
    canonical_record: dict[str, Any],
    candidate: dict[str, Any],
    workspace: Path,
    pipeline_release: str,
    release_id: str,
    shard_id: str,
    contract_hash: str,
    candidate_manifest_sha256: str,
    canonical_manifest_sha256: str,
) -> dict[str, Any]:
    expected = {
        "contract_hash": contract_hash,
        "candidate_manifest_sha256": candidate_manifest_sha256,
        "canonical_manifest_sha256": canonical_manifest_sha256,
    }
    for key, value in expected.items():
        if receipt.get(key) != value:
            raise RuntimeError(f"QA receipt binding mismatch for {key}")
    expected_identity = {
        "pipeline_release": pipeline_release,
        "release_id": release_id,
        "shard_id": shard_id,
        "clip_id": candidate["clip_id"],
        "video_id": candidate["video_id"],
        "status": "hard_pass",
    }
    for key, value in expected_identity.items():
        if receipt.get(key) != value:
            raise RuntimeError(f"QA receipt identity mismatch for {key}")
    for eye, path in canonical_paths(canonical_record, workspace).items():
        declared = receipt.get("canonical_inputs", {}).get(eye, {})
        if not path.is_file():
            raise RuntimeError(f"missing canonical input: {path}")
        if declared.get("size") != path.stat().st_size or declared.get("sha256") != sha256_file(path):
            raise RuntimeError(f"QA receipt canonical input mismatch for {eye}")
    contact = receipt.get("contact_sheet", {})
    contact_path = workspace / contact.get("path", "")
    require_safe_output_path(contact_path, workspace, "contact_sheet")
    if contact_path.is_symlink():
        raise RuntimeError("QA contact sheet may not be a symlink")
    if (
        not contact_path.is_file()
        or contact.get("size") != contact_path.stat().st_size
        or contact.get("sha256") != sha256_file(contact_path)
    ):
        raise RuntimeError("QA receipt contact-sheet mismatch")
    return dict(receipt)


def qa_one(
    args: argparse.Namespace,
    candidate: dict[str, Any],
    canonical_record: dict[str, Any],
    contract_hash: str,
    config: dict[str, Any],
    config_sha256: str,
    candidate_manifest_sha256: str,
    canonical_manifest_sha256: str,
) -> dict[str, Any]:
    clip_id = candidate["clip_id"]
    paths = validate_canonical_record(
        canonical_record,
        candidate,
        args.workspace,
        args.pipeline_release,
        args.release_id,
        args.shard_id,
        candidate_manifest_sha256,
    )
    receipt_path = args.receipts_root / f"{clip_id}.json"
    require_safe_output_path(receipt_path, args.workspace, "QA receipt")
    if receipt_path.is_file():
        return validate_existing_receipt(
            read_json_snapshot(receipt_path)[0],
            canonical_record,
            candidate,
            args.workspace,
            args.pipeline_release,
            args.release_id,
            args.shard_id,
            contract_hash,
            candidate_manifest_sha256,
            canonical_manifest_sha256,
        )

    canonical_inputs = {
        eye: {"size": path.stat().st_size, "sha256": sha256_file(path)}
        for eye, path in paths.items()
    }
    left_frames = decode_all(paths["left"])
    right_frames = decode_all(paths["right"])
    left_metrics = eye_metrics(left_frames)
    right_metrics = eye_metrics(right_frames)
    geometry = {
        str(index): vertical_disparity(left_frames[index], right_frames[index])
        for index in SAMPLE_FRAMES
    }
    sampled_lr_mad = {
        str(index): float(
            np.mean(cv2.absdiff(left_frames[index], right_frames[index]))
        )
        for index in SAMPLE_FRAMES
    }

    review_flags: list[str] = []
    if max(left_metrics["max_near_black_fraction"], right_metrics["max_near_black_fraction"]) > 0.25:
        review_flags.append("high_near_black_fraction")
    if max(
        left_metrics["max_border_near_black_fraction"],
        right_metrics["max_border_near_black_fraction"],
    ) > 0.50:
        review_flags.append("high_near_black_border")
    if max(
        left_metrics["low_change_pair_fraction_mad_lt_1"],
        right_metrics["low_change_pair_fraction_mad_lt_1"],
    ) > 0.25:
        review_flags.append("possible_freeze")
    measured = [item for item in geometry.values() if item["status"] == "measured"]
    if len(measured) < len(SAMPLE_FRAMES):
        review_flags.append("insufficient_stereo_feature_matches")
    elif max(item["p95_abs_vertical_px"] for item in measured) > 5.0:
        review_flags.append("high_vertical_residual_review")
    if max(sampled_lr_mad.values()) < 1.0:
        review_flags.append("possible_identical_or_near_identical_eyes")

    contact = create_contact_sheet(
        clip_id,
        left_frames,
        right_frames,
        args.contact_sheets_root / f"{clip_id}.jpg",
        args.workspace,
    )
    receipt = {
        "schema_version": 1,
        "pipeline_release": args.pipeline_release,
        "release_id": args.release_id,
        "shard_id": args.shard_id,
        "clip_id": clip_id,
        "video_id": candidate["video_id"],
        "status": "hard_pass",
        "acceptance_scope": "technical_decode_pass_visual_flags_require_review",
        "review_flags": review_flags,
        "sample_frames": list(SAMPLE_FRAMES),
        "decoded_frames_per_eye": FRAMES,
        "left_metrics": left_metrics,
        "right_metrics": right_metrics,
        "vertical_disparity_orb": geometry,
        "sampled_left_right_mad": sampled_lr_mad,
        "canonical_inputs": canonical_inputs,
        "contact_sheet": contact,
        "config": config,
        "config_sha256": config_sha256,
        "contract_hash": contract_hash,
        "candidate_manifest_sha256": candidate_manifest_sha256,
        "canonical_manifest_sha256": canonical_manifest_sha256,
    }
    atomic_write_json(receipt_path, receipt, allow_identical=True)
    return receipt


def record_failure(args: argparse.Namespace, row: dict[str, Any], exc: Exception) -> None:
    payload = {
        "schema_version": 1,
        "clip_id": row.get("clip_id"),
        "video_id": row.get("video_id"),
        "stage": "strict_qa_81f",
        "status": "failed",
        "error_type": type(exc).__name__,
        "error": str(exc),
        "observed_unix_time": time.time(),
    }
    path = (
        args.workspace
        / "receipts"
        / "strict_qa_failures"
        / str(row.get("clip_id", "unknown"))
        / f"attempt-{uuid.uuid4().hex}.json"
    )
    atomic_write_json(path, payload)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--canonical-manifest", type=Path, required=True)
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
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--expected-clips", type=int, default=0)
    args = parser.parse_args()

    bundle = load_pipeline_bundle(args.pipeline_contract, args.official_sources_lock)
    args.pipeline_release = bundle["pipeline_release"]
    args.release_id = validate_identifier(args.release_id, "release_id")
    args.shard_id = validate_identifier(args.shard_id, "shard_id")
    args.worker_id = validate_identifier(args.worker_id, "worker_id")
    plan_identity = validate_release_plan(
        args.release_plan,
        args.candidates,
        args.pipeline_release,
        args.release_id,
        args.shard_id,
        bundle["contract_sha256"],
        bundle["official_lock_sha256"],
        bundle["contract"],
    )
    args.workspace = assert_run_workspace(args.workspace, bundle["protected_roots"])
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
    expected_canonical_manifest_raw = (
        args.workspace / "manifests" / "canonical_manifest.jsonl"
    )
    require_safe_output_path(
        expected_canonical_manifest_raw,
        args.workspace,
        "canonical manifest",
    )
    if expected_canonical_manifest_raw.is_symlink() or args.canonical_manifest.is_symlink():
        raise RuntimeError("canonical manifest may not be a symlink")
    expected_canonical_manifest = expected_canonical_manifest_raw.resolve(strict=False)
    if args.canonical_manifest.resolve(strict=False) != expected_canonical_manifest:
        raise RuntimeError("canonical manifest must be the current shard workspace artifact")
    args.canonical_manifest = expected_canonical_manifest
    args.receipts_root = args.workspace / "receipts" / "strict_qa_81f"
    args.contact_sheets_root = args.workspace / "qa" / "contact_sheets"
    args.output_manifest = args.workspace / "qa" / "strict_stereo_qa.jsonl"
    args.summary = args.workspace / "qa" / "strict_stereo_qa_summary.json"
    args.state_db = args.workspace / "state.sqlite3"
    for label, path in (
        ("receipts_root", args.receipts_root),
        ("contact_sheets_root", args.contact_sheets_root),
        ("output_manifest", args.output_manifest),
        ("summary", args.summary),
        ("state_db", args.state_db),
    ):
        require_safe_output_path(path, args.workspace, label)

    candidates, candidate_sha = read_jsonl_snapshot(args.candidates)
    if candidate_sha != plan_identity["shard_manifest_sha256"]:
        raise RuntimeError("candidate shard changed after release-plan validation")
    canonical_records, canonical_sha = read_jsonl_snapshot(args.canonical_manifest)
    candidate_ids = [
        validate_identifier(row.get("clip_id"), f"candidate[{index}].clip_id")
        for index, row in enumerate(candidates)
    ]
    for index, row in enumerate(candidates):
        validate_identifier(row.get("video_id"), f"candidate[{index}].video_id")
    expected_count = args.expected_clips or len(candidates)
    if len(canonical_records) != expected_count:
        raise RuntimeError("canonical manifest row count differs from candidate scope")
    if (
        len(candidates) != expected_count
        or len(set(candidate_ids)) != expected_count
        or any(not isinstance(item, str) or not item for item in candidate_ids)
    ):
        raise RuntimeError("candidate manifest count/identity mismatch")
    canonical_by_id = {row.get("clip_id"): row for row in canonical_records}
    if len(canonical_by_id) != expected_count or set(canonical_by_id) != set(candidate_ids):
        raise RuntimeError("canonical manifest does not exactly match candidate scope")

    config = {
        "physical_frames": FRAMES,
        "shape": [HEIGHT, WIDTH, 3],
        "sample_frames": list(SAMPLE_FRAMES),
        "near_black_threshold": 10,
        "review_thresholds": {
            "max_near_black_fraction": 0.25,
            "max_border_near_black_fraction": 0.50,
            "low_change_pair_fraction_mad_lt_1": 0.25,
            "p95_abs_vertical_px": 5.0,
        },
        "opencv_version": cv2.__version__,
        "script_sha256": sha256_file(Path(__file__)),
        "pipeline_identity": workspace_identity,
        "pipeline_contract_sha256": bundle["contract_sha256"],
        "official_sources_lock_sha256": bundle["official_lock_sha256"],
    }
    config_sha = canonical_json_sha256(config)
    contract_hash = hashlib.sha256(
        "\0".join((config_sha, candidate_sha, canonical_sha)).encode("ascii")
    ).hexdigest()

    results: list[dict[str, Any]] = []
    failures = 0
    with StateStore(args.state_db) as state_store:
        for index, candidate in enumerate(candidates, start=1):
            clip_id = candidate["clip_id"]
            print(f"STRICT_QA_81F {index}/{expected_count} {clip_id}", flush=True)
            key = ItemKey(
                args.pipeline_release,
                args.release_id,
                args.shard_id,
                "strict_qa_81f",
                clip_id,
                contract_hash,
            )
            claim = state_store.claim(key, args.worker_id, retry_failed=args.retry_failed)
            if claim["outcome"] == "blocked":
                receipt_path = args.receipts_root / f"{clip_id}.json"
                if receipt_path.is_file():
                    try:
                        result = qa_one(
                            args,
                            candidate,
                            canonical_by_id[clip_id],
                            contract_hash,
                            config,
                            config_sha,
                            candidate_sha,
                            canonical_sha,
                        )
                        receipt_role = receipt_path.relative_to(args.workspace).as_posix()
                        state_store.complete(key, claim["attempt_id"], receipt_role)
                        results.append(result)
                        continue
                    except Exception as recovery_error:
                        print(
                            f"RECOVERY_FAILED {clip_id}: {recovery_error}",
                            file=sys.stderr,
                            flush=True,
                        )
                failures += 1
                exc = RuntimeError(f"item is already claimed without a valid receipt: {claim}")
                record_failure(args, candidate, exc)
                continue
            try:
                expected_receipt_path = (
                    args.receipts_root / f"{clip_id}.json"
                ).relative_to(args.workspace).as_posix()
                if (
                    claim["outcome"] == "already_complete"
                    and claim.get("receipt_path") != expected_receipt_path
                ):
                    raise RuntimeError("completed state points to a different QA receipt")
                result = qa_one(
                    args,
                    candidate,
                    canonical_by_id[clip_id],
                    contract_hash,
                    config,
                    config_sha,
                    candidate_sha,
                    canonical_sha,
                )
                results.append(result)
                if claim["outcome"] != "already_complete":
                    state_store.complete(
                        key,
                        claim["attempt_id"],
                        expected_receipt_path,
                    )
            except Exception as exc:
                failures += 1
                record_failure(args, candidate, exc)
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
                    f"FAILED {clip_id}: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )

    summary = {
        "schema_version": 1,
        "pipeline_release": args.pipeline_release,
        "release_id": args.release_id,
        "shard_id": args.shard_id,
        "selected_count": expected_count,
        "hard_pass_count": len(results),
        "hard_fail_count": failures,
        "review_flagged_count": sum(bool(row.get("review_flags")) for row in results),
        "review_flags_are_not_automatic_rejections": True,
        "sample_frames": list(SAMPLE_FRAMES),
        "physical_frames": FRAMES,
        "candidate_manifest_sha256": candidate_sha,
        "canonical_manifest_sha256": canonical_sha,
        "config_sha256": config_sha,
        "contract_hash": contract_hash,
        "pipeline_contract_sha256": bundle["contract_sha256"],
        "official_sources_lock_sha256": bundle["official_lock_sha256"],
        "release_plan_sha256": plan_identity["release_plan_sha256"],
        "shard_manifest_sha256": plan_identity["shard_manifest_sha256"],
        "status": "complete" if failures == 0 and len(results) == expected_count else "partial_or_failed",
    }
    if summary["status"] != "complete":
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
        return 1
    write_jsonl(args.output_manifest, results, allow_identical=True)
    summary["qa_manifest_sha256"] = sha256_file(args.output_manifest)
    atomic_write_json(args.summary, summary, allow_identical=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
