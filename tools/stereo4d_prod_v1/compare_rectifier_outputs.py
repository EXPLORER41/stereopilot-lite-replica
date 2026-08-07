#!/usr/bin/env python3
"""Strict decoded-RGB comparison of two fresh rectifier runs.

Container hashes are recorded but are not the equivalence criterion.  Both
arms are decoded by the same FFmpeg binary to RGB24.  The primary acceptance
criterion is exact PTS plus ``np.array_equal`` for every decoded frame.
Diagnostic error metrics are emitted only to localize a failure; they never
turn a pixel mismatch into a pass.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any, BinaryIO

import cv2
import numpy as np

from contract_utils import (
    atomic_publish_json,
    is_within,
    load_pipeline_bundle,
    read_stable_bytes,
    require_contained,
    sha256_file,
    validate_identifier,
)


MODULE_ROOT = Path(__file__).resolve().parent
DEFAULT_OFFICIAL_SOURCES_LOCK = MODULE_ROOT / "config" / "official_sources.lock.json"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if any(not isinstance(row, dict) for row in rows):
        raise RuntimeError("every comparison-manifest row must be a JSON object")
    return rows


def read_selection_manifest(
    path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    """Read either JSONL rows or the locked JSON fixed-cohort document."""

    payload_bytes = read_stable_bytes(path)
    text = payload_bytes.decode("utf-8")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        metadata = {}
    else:
        if isinstance(payload, dict) and isinstance(payload.get("clips"), list):
            rows = payload["clips"]
            metadata = {key: value for key, value in payload.items() if key != "clips"}
        elif isinstance(payload, dict) and "clip_id" in payload:
            rows = [payload]
            metadata = {}
        elif isinstance(payload, list):
            rows = payload
            metadata = {}
        else:
            raise RuntimeError("JSON comparison manifest must contain clip rows")
    if any(not isinstance(row, dict) for row in rows):
        raise RuntimeError("every comparison-manifest row must be a JSON object")
    return rows, metadata, hashlib.sha256(payload_bytes).hexdigest()


def existing_file(path: Path, label: str) -> Path:
    resolved = path.resolve(strict=True)
    if not resolved.is_file():
        raise RuntimeError(f"{label} must be a regular file: {resolved}")
    return resolved


def existing_root(path: Path, label: str) -> Path:
    resolved = path.resolve(strict=True)
    if not resolved.is_dir():
        raise RuntimeError(f"{label} must be a directory: {resolved}")
    return resolved


def file_identity(path: Path, role: str) -> dict[str, Any]:
    resolved = existing_file(path, role)
    return {
        "role": role,
        "size": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }


def require_unchanged_file(path: Path, identity: dict[str, Any]) -> None:
    observed = file_identity(path, str(identity["role"]))
    if observed != identity:
        raise RuntimeError(f"{identity['role']} changed during comparison")


def resolve_tool(binary: str, role: str) -> tuple[Path, dict[str, Any]]:
    resolved = existing_file(Path(shutil.which(binary) or binary), role)
    completed = subprocess.run(
        [str(resolved), "-version"], check=True, capture_output=True, text=True
    )
    identity = {
        "role": role,
        "version_first_line": completed.stdout.splitlines()[0],
        "size": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }
    return resolved, identity


def video_info(path: Path, ffprobe: str) -> dict[str, Any]:
    payload = json.loads(
        subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,avg_frame_rate,nb_frames,nb_read_frames,pix_fmt,codec_name,time_base",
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
    streams = payload.get("streams", [])
    if len(streams) != 1:
        raise RuntimeError(f"expected one video stream: {path}")
    stream = streams[0]
    time_base = Fraction(stream.get("time_base") or "0/1")
    pts = [
        str(Fraction(int(frame["best_effort_timestamp"])) * time_base)
        for frame in payload.get("frames", [])
    ]
    return {
        "width": int(stream.get("width") or 0),
        "height": int(stream.get("height") or 0),
        "fps": str(Fraction(stream.get("avg_frame_rate") or "0/1")),
        "frames": int(stream.get("nb_read_frames") or stream.get("nb_frames") or 0),
        "pix_fmt": stream.get("pix_fmt"),
        "codec_name": stream.get("codec_name"),
        "time_base": str(time_base),
        "pts": pts,
    }


def resolve_path(
    row: dict[str, Any], role: str, eye: str, root: Path, template: str
) -> Path:
    clip_id = validate_identifier(row.get("clip_id"), "clip_id")
    video_id = validate_identifier(row.get("video_id"), "video_id")
    explicit = row.get(f"{role}_{eye}_path")
    if explicit is not None:
        if not isinstance(explicit, str) or not explicit:
            raise RuntimeError(f"{role}_{eye}_path must be a non-empty string")
        rendered = Path(explicit)
    else:
        try:
            rendered = Path(
                template.format(
                    clip_id=clip_id, video_id=video_id, eye=eye
                )
            )
        except (KeyError, IndexError, ValueError) as error:
            raise RuntimeError(
                f"invalid {role}-{eye} template: {template!r}"
            ) from error
    unresolved = rendered if rendered.is_absolute() else root / rendered
    try:
        resolved = unresolved.resolve(strict=True)
    except FileNotFoundError as error:
        raise RuntimeError(f"missing {role} {eye} input: {unresolved}") from error
    require_contained(resolved, root, f"{role} {eye} input")
    if not resolved.is_file():
        raise RuntimeError(f"{role} {eye} input must be a file: {resolved}")
    return resolved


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


def start_rgb_decoder(path: Path, ffmpeg: str) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [
            ffmpeg,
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


def windowed_ssim_rgb(first: np.ndarray, second: np.ndarray) -> float:
    if np.array_equal(first, second):
        return 1.0
    first_float = first.astype(np.float64)
    second_float = second.astype(np.float64)
    mu_first = cv2.GaussianBlur(first_float, (11, 11), 1.5)
    mu_second = cv2.GaussianBlur(second_float, (11, 11), 1.5)
    mu_first_sq = mu_first * mu_first
    mu_second_sq = mu_second * mu_second
    mu_product = mu_first * mu_second
    sigma_first_sq = cv2.GaussianBlur(first_float * first_float, (11, 11), 1.5) - mu_first_sq
    sigma_second_sq = cv2.GaussianBlur(second_float * second_float, (11, 11), 1.5) - mu_second_sq
    sigma_cross = cv2.GaussianBlur(first_float * second_float, (11, 11), 1.5) - mu_product
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    numerator = (2.0 * mu_product + c1) * (2.0 * sigma_cross + c2)
    denominator = (mu_first_sq + mu_second_sq + c1) * (
        sigma_first_sq + sigma_second_sq + c2
    )
    score = numerator / np.maximum(denominator, np.finfo(np.float64).eps)
    return float(np.mean(score[5:-5, 5:-5]))


def expected_pts(frame_count: int, fps: Fraction) -> list[Fraction]:
    return [Fraction(index, 1) / fps for index in range(frame_count)]


def compare_video_pair(
    reference: Path,
    candidate: Path,
    ffmpeg: str,
    ffprobe: str,
    expected_width: int,
    expected_height: int,
    expected_frame_count: int,
    expected_fps: Fraction,
) -> dict[str, Any]:
    if not reference.is_file() or not candidate.is_file():
        raise RuntimeError(f"missing comparison input: {reference} / {candidate}")
    reference_identity = file_identity(reference, "reference_rectifier_output")
    candidate_identity = file_identity(candidate, "candidate_rectifier_output")
    ref_info = video_info(reference, ffprobe)
    cand_info = video_info(candidate, ffprobe)
    structural_fields = ("width", "height", "fps", "frames")
    if any(ref_info[field] != cand_info[field] for field in structural_fields):
        raise RuntimeError(f"rectifier output structures differ: {ref_info} / {cand_info}")
    expected_structure = {
        "width": expected_width,
        "height": expected_height,
        "fps": str(expected_fps),
        "frames": expected_frame_count,
    }
    for key, value in expected_structure.items():
        if ref_info[key] != value:
            raise RuntimeError(
                f"unexpected rectifier structure for {reference}: {key}={ref_info[key]!r}, expected {value!r}"
            )
    ref_pts = [Fraction(value) for value in ref_info["pts"]]
    cand_pts = [Fraction(value) for value in cand_info["pts"]]
    required_pts = expected_pts(expected_frame_count, expected_fps)
    pts_equal = ref_pts == cand_pts == required_pts
    if not pts_equal:
        raise RuntimeError(f"PTS grid mismatch: {reference} / {candidate}")

    frame_bytes = expected_width * expected_height * 3
    ref_process = start_rgb_decoder(reference, ffmpeg)
    cand_process = start_rgb_decoder(candidate, ffmpeg)
    if ref_process.stdout is None or cand_process.stdout is None:
        raise AssertionError("decoder stdout pipe was not created")

    exact_frames = 0
    total_abs = 0
    total_squared = 0.0
    total_values = 0
    max_abs = 0
    ssim_sum = 0.0
    worst_frame = {"index": -1, "mae": -1.0, "max_abs": -1}
    ref_hashes: list[str] = []
    cand_hashes: list[str] = []
    for frame_index in range(expected_frame_count):
        ref_bytes = read_exact(ref_process.stdout, frame_bytes)
        cand_bytes = read_exact(cand_process.stdout, frame_bytes)
        if len(ref_bytes) != frame_bytes or len(cand_bytes) != frame_bytes:
            raise RuntimeError(f"short RGB24 decode at frame {frame_index}")
        ref_hash = hashlib.sha256(ref_bytes).hexdigest()
        cand_hash = hashlib.sha256(cand_bytes).hexdigest()
        ref_hashes.append(ref_hash)
        cand_hashes.append(cand_hash)
        ref_frame = np.frombuffer(ref_bytes, dtype=np.uint8).reshape(
            expected_height, expected_width, 3
        )
        cand_frame = np.frombuffer(cand_bytes, dtype=np.uint8).reshape(
            expected_height, expected_width, 3
        )
        # The hash is evidence only.  The pass/fail decision uses an actual
        # element-wise RGB24 equality check, not collision assumptions.
        frame_exact = bool(np.array_equal(ref_frame, cand_frame))
        exact_frames += int(frame_exact)
        if frame_exact:
            ssim_sum += 1.0
            continue

        difference = np.abs(ref_frame.astype(np.int16) - cand_frame.astype(np.int16))
        frame_abs = int(difference.sum(dtype=np.int64))
        frame_values = int(difference.size)
        frame_mae = frame_abs / frame_values
        frame_max = int(difference.max(initial=0))
        total_abs += frame_abs
        total_squared += float(np.square(difference, dtype=np.float64).sum())
        total_values += frame_values
        max_abs = max(max_abs, frame_max)
        ssim_sum += windowed_ssim_rgb(ref_frame, cand_frame)
        if frame_mae > worst_frame["mae"]:
            worst_frame = {
                "index": frame_index,
                "mae": frame_mae,
                "max_abs": frame_max,
            }

    if read_exact(ref_process.stdout, 1) or read_exact(cand_process.stdout, 1):
        raise RuntimeError("decoder produced more frames than expected")
    ref_stderr = (ref_process.stderr.read() if ref_process.stderr else b"").decode(
        "utf-8", errors="replace"
    )
    cand_stderr = (cand_process.stderr.read() if cand_process.stderr else b"").decode(
        "utf-8", errors="replace"
    )
    ref_code = ref_process.wait()
    cand_code = cand_process.wait()
    if ref_code != 0 or cand_code != 0 or ref_stderr.strip() or cand_stderr.strip():
        raise RuntimeError(
            f"FFmpeg decode failure: ref={ref_code}/{ref_stderr[-1000:]}, cand={cand_code}/{cand_stderr[-1000:]}"
        )

    decoded_exact = exact_frames == expected_frame_count
    if decoded_exact:
        mae = 0.0
        rmse = 0.0
        psnr_db: float | None = None
        psnr_is_infinite = True
        worst_frame = {"index": -1, "mae": 0.0, "max_abs": 0}
    else:
        # Exact frames contribute zero and need not be added to the numerator,
        # but they do contribute to the total denominator.
        full_value_count = expected_frame_count * frame_bytes
        mae = total_abs / full_value_count
        mse = total_squared / full_value_count
        rmse = math.sqrt(mse)
        psnr_db = 10.0 * math.log10((255.0**2) / mse) if mse else None
        psnr_is_infinite = mse == 0

    require_unchanged_file(reference, reference_identity)
    require_unchanged_file(candidate, candidate_identity)
    return {
        "reference_input": reference_identity,
        "candidate_input": candidate_identity,
        "structure": expected_structure,
        "pts_equal_and_expected": pts_equal,
        "pts_sha256": hashlib.sha256(
            "\n".join(ref_info["pts"]).encode("ascii")
        ).hexdigest(),
        "exact_frame_count": exact_frames,
        "decoded_exact": decoded_exact,
        "mae": mae,
        "rmse": rmse,
        "psnr_db": psnr_db,
        "psnr_is_infinite": psnr_is_infinite,
        "windowed_ssim_mean": ssim_sum / expected_frame_count,
        "max_abs_diff": max_abs,
        "worst_frame": worst_frame,
        "reference_decoded_sequence_sha256": hashlib.sha256(
            "\n".join(ref_hashes).encode("ascii")
        ).hexdigest(),
        "candidate_decoded_sequence_sha256": hashlib.sha256(
            "\n".join(cand_hashes).encode("ascii")
        ).hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--reference-left-template",
        default="{clip_id}/{clip_id}-left_rectified.mp4",
    )
    parser.add_argument(
        "--reference-right-template",
        default="{clip_id}/{clip_id}-right_rectified.mp4",
    )
    parser.add_argument(
        "--candidate-left-template",
        default="{clip_id}/{clip_id}-left_rectified.mp4",
    )
    parser.add_argument(
        "--candidate-right-template",
        default="{clip_id}/{clip_id}-right_rectified.mp4",
    )
    parser.add_argument("--expected-clips", type=int, default=10)
    parser.add_argument("--expected-frames", type=int, default=199)
    parser.add_argument("--expected-fps", default="30")
    parser.add_argument("--expected-width", type=int, default=832)
    parser.add_argument("--expected-height", type=int, default=480)
    parser.add_argument("--reference-code", type=Path, required=True)
    parser.add_argument("--candidate-code", type=Path, required=True)
    parser.add_argument("--shared-utils", type=Path, required=True)
    parser.add_argument("--generation-evidence", type=Path, required=True)
    parser.add_argument("--pipeline-contract", type=Path, required=True)
    parser.add_argument(
        "--official-sources-lock", type=Path, default=DEFAULT_OFFICIAL_SOURCES_LOCK
    )
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    args = parser.parse_args()

    if (
        args.expected_clips <= 0
        or args.expected_frames <= 0
        or args.expected_width <= 0
        or args.expected_height <= 0
    ):
        raise RuntimeError("expected clip/frame/dimension values must be positive")
    expected_fps = Fraction(args.expected_fps)
    if expected_fps <= 0:
        raise RuntimeError("expected FPS must be positive")

    manifest = existing_file(args.manifest, "comparison_manifest")
    manifest_identity = file_identity(manifest, "comparison_manifest")
    reference_root = existing_root(args.reference_root, "reference_root")
    candidate_root = existing_root(args.candidate_root, "candidate_root")
    if is_within(reference_root, candidate_root) or is_within(
        candidate_root, reference_root
    ):
        raise RuntimeError("reference and candidate roots must be disjoint fresh roots")
    output = args.output.resolve(strict=False)
    for role, root in (
        ("reference", reference_root),
        ("candidate", candidate_root),
    ):
        if is_within(output, root):
            raise RuntimeError(f"comparison report may not be written inside {role} root")
    if output.exists():
        raise RuntimeError(f"immutable comparison report already exists: {output}")

    bundle = load_pipeline_bundle(args.pipeline_contract, args.official_sources_lock)
    pipeline_contract_identity = file_identity(
        args.pipeline_contract, "pipeline_contract"
    )
    official_lock_identity = file_identity(
        args.official_sources_lock, "official_sources_lock"
    )
    for protected in bundle["protected_roots"]:
        if is_within(output, protected):
            raise RuntimeError(
                "comparison report may not be written inside a protected data/evidence root"
            )
    reference_code = existing_file(args.reference_code, "reference_code")
    candidate_code = existing_file(args.candidate_code, "candidate_code")
    shared_utils = existing_file(args.shared_utils, "shared_utils")
    generation_evidence = existing_file(
        args.generation_evidence, "generation_evidence"
    )
    reference_code_identity = file_identity(
        reference_code, "reference_rectifier_code"
    )
    candidate_code_identity = file_identity(
        candidate_code, "candidate_rectifier_code"
    )
    shared_utils_identity = file_identity(shared_utils, "shared_rectifier_utils")
    generation_evidence_identity = file_identity(
        generation_evidence, "rectifier_generation_evidence"
    )
    if reference_code.samefile(candidate_code) or (
        reference_code_identity["sha256"] == candidate_code_identity["sha256"]
    ):
        raise RuntimeError("reference and candidate rectifier code must be distinct")
    expected_reference = next(
        (
            item
            for item in bundle["approved_rectifiers"]
            if item["implementation_id"] == "official-stereopilot-rectify-832"
        ),
        None,
    )
    expected_candidate = next(
        (
            item
            for item in (*bundle["approved_rectifiers"], *bundle["pending_rectifiers"])
            if item["implementation_id"] == "pilot100-compat-rectifier"
        ),
        None,
    )
    if expected_reference is None or (
        reference_code_identity["sha256"] != expected_reference["script_sha256"]
    ):
        raise RuntimeError("reference rectifier does not match its approved lock role")
    if expected_candidate is None or (
        candidate_code_identity["sha256"] != expected_candidate["script_sha256"]
    ):
        raise RuntimeError("candidate rectifier does not match its unique lock role")
    expected_utils_sha256 = bundle["official_lock"]["pilot_baseline"][
        "utils_py_sha256"
    ]
    if shared_utils_identity["sha256"] != expected_utils_sha256:
        raise RuntimeError("shared rectifier utils do not match the frozen source lock")
    generation_bytes = read_stable_bytes(generation_evidence)
    if hashlib.sha256(generation_bytes).hexdigest() != generation_evidence_identity[
        "sha256"
    ]:
        raise RuntimeError("generation evidence changed before parsing")
    generation_payload = json.loads(generation_bytes.decode("utf-8"))
    if not isinstance(generation_payload, dict):
        raise RuntimeError("generation evidence must be a JSON object")
    if generation_payload.get("schema_version") != 1:
        raise RuntimeError("unsupported generation-evidence schema")
    if generation_payload.get("status") != "generated":
        raise RuntimeError("generation evidence is not in generated status")
    generation_run_id = validate_identifier(
        generation_payload.get("run_id"), "generation_evidence.run_id"
    )
    ffmpeg, ffmpeg_identity = resolve_tool(args.ffmpeg, "ffmpeg_decoder")
    ffprobe, ffprobe_identity = resolve_tool(args.ffprobe, "ffprobe_structure_probe")

    rows, cohort_metadata, parsed_manifest_sha256 = read_selection_manifest(manifest)
    if parsed_manifest_sha256 != manifest_identity["sha256"]:
        raise RuntimeError("comparison manifest changed before parsing")
    if cohort_metadata:
        expected_metadata = {
            "schema_version": 1,
            "required_native_frames_per_eye": args.expected_frames,
            "required_native_fps": int(expected_fps),
            "required_shape": [args.expected_height, args.expected_width, 3],
        }
        for field, expected in expected_metadata.items():
            if cohort_metadata.get(field) != expected:
                raise RuntimeError(f"comparison cohort metadata mismatch for {field}")
    clip_ids = [validate_identifier(row.get("clip_id"), "clip_id") for row in rows]
    video_ids = [validate_identifier(row.get("video_id"), "video_id") for row in rows]
    if (
        len(rows) != args.expected_clips
        or len(set(clip_ids)) != args.expected_clips
        or len(set(video_ids)) != args.expected_clips
    ):
        raise RuntimeError(
            f"expected {args.expected_clips} unique clips and source video IDs, got {len(rows)}"
        )

    results: list[dict[str, Any]] = []
    for row in rows:
        selection_class = row.get("selection_class")
        if selection_class is not None:
            selection_class = validate_identifier(
                selection_class, "selection_class"
            )
        clip_result: dict[str, Any] = {
            "clip_id": row["clip_id"],
            "video_id": row["video_id"],
            "selection_class": selection_class,
            "eyes": {},
        }
        for eye in ("left", "right"):
            reference = resolve_path(
                row,
                "reference",
                eye,
                reference_root,
                getattr(args, f"reference_{eye}_template"),
            )
            candidate = resolve_path(
                row,
                "candidate",
                eye,
                candidate_root,
                getattr(args, f"candidate_{eye}_template"),
            )
            clip_result["eyes"][eye] = compare_video_pair(
                reference,
                candidate,
                str(ffmpeg),
                str(ffprobe),
                args.expected_width,
                args.expected_height,
                args.expected_frames,
                expected_fps,
            )
        clip_result["decoded_exact"] = all(
            clip_result["eyes"][eye]["decoded_exact"] for eye in ("left", "right")
        )
        results.append(clip_result)

    exact_count = sum(result["decoded_exact"] for result in results)
    for path, identity in (
        (manifest, manifest_identity),
        (args.pipeline_contract, pipeline_contract_identity),
        (args.official_sources_lock, official_lock_identity),
        (reference_code, reference_code_identity),
        (candidate_code, candidate_code_identity),
        (shared_utils, shared_utils_identity),
        (generation_evidence, generation_evidence_identity),
        (ffmpeg, ffmpeg_identity),
        (ffprobe, ffprobe_identity),
    ):
        # Tool identities also carry a version line; file stability is checked
        # against only the immutable role/size/hash portion.
        stable_identity = {
            key: identity[key] for key in ("role", "size", "sha256")
        }
        require_unchanged_file(path, stable_identity)
    report: dict[str, Any] = {
        "schema_version": 3,
        "pipeline_release": bundle["pipeline_release"],
        "pipeline_contract": pipeline_contract_identity,
        "official_sources_lock": official_lock_identity,
        "comparison_scope": "fresh native 30-fps rectification only; canonical 81f is a separate regression",
        "comparison_method": "exact rational PTS grid and np.array_equal on every decoded RGB24 frame",
        "manifest": manifest_identity,
        "cohort_metadata": cohort_metadata,
        "expected_clips": args.expected_clips,
        "expected_frames_per_eye": args.expected_frames,
        "expected_fps": str(expected_fps),
        "ffmpeg": ffmpeg_identity,
        "ffprobe": ffprobe_identity,
        "reference_code": reference_code_identity,
        "candidate_code": candidate_code_identity,
        "shared_utils": shared_utils_identity,
        "generation_evidence": generation_evidence_identity,
        "generation_run_id": generation_run_id,
        "matched_reference_implementation": expected_reference,
        "matched_candidate_implementation": expected_candidate,
        "decoded_exact_clip_count": exact_count,
        "status": "pass" if exact_count == len(results) else "fail",
        "results": results,
    }
    if report["pipeline_contract"]["sha256"] != bundle["contract_sha256"]:
        raise RuntimeError("pipeline contract changed while comparison was running")
    if report["official_sources_lock"]["sha256"] != bundle["official_lock_sha256"]:
        raise RuntimeError("official-source lock changed while comparison was running")
    atomic_publish_json(output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
