#!/usr/bin/env python3
"""Immutable, scale-neutral ShareCaptioner stage for accepted 81-frame clips.

The heavy model is intentionally behind a shard-level JSONL adapter protocol.
This controller owns scope validation, immutable publication, provenance, and
state transitions; the pinned adapter owns frame decoding/grid construction and
model inference.  A failed attempt is evidence, never an invitation to repair
or overwrite the same workspace in place.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

from contract_utils import (
    assert_run_workspace,
    atomic_publish_json,
    atomic_publish_text,
    bind_workspace_identity,
    fsync_directory,
    load_pipeline_bundle,
    read_json_snapshot,
    read_jsonl_snapshot,
    read_stable_bytes,
    require_safe_output_path,
    sha256_file,
    validate_identifier,
    validate_release_plan,
    validate_sha256,
)
from caption_snapshot_identity import verify_approved_snapshot
from state_store import ItemKey, StateStore


STAGE = "caption_81f"
PROTOCOL = "stereo4d-caption-81f-batch-jsonl-v1"
PHYSICAL_CONTRACT = {
    "input_eye": "left",
    "width": 832,
    "height": 480,
    "fps": 16,
    "frames": 81,
}
GENERATION_CONTRACT = {
    "sampled_frames": 30,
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
}
DECODE_CONTRACT = {
    "mode": "in_memory_ffmpeg_mjpeg_q2_equivalent_to_legacy_frame_folder",
    "sampling": "ffmpeg_select_frozen_zero_based_indices_from_exact_physical81",
    "scale": "832:480",
    "jpeg_encoder": "ffmpeg_mjpeg_q2",
    "transport": "image2pipe_stdout_no_frame_files",
    "grid": "decoded_jpegs_row_major_5x6_then_lanczos_800x600",
    "legacy_equivalence_scope": "same_ffmpeg_binary_filter_q2_and_vsync0",
}
OFFLINE_ENVIRONMENT = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTHONHASHSEED": "0",
}


class CaptionAdapterError(RuntimeError):
    """Adapter failure carrying lossless stdout/stderr evidence."""

    def __init__(self, message: str, execution_evidence: dict[str, Any]):
        super().__init__(message)
        self.execution_evidence = execution_evidence


def execution_evidence(
    returncode: int | None, stdout: bytes | None, stderr: bytes | None, *, timed_out: bool
) -> dict[str, Any]:
    stdout = stdout or b""
    stderr = stderr or b""
    return {
        "returncode": returncode,
        "timed_out": timed_out,
        "stdout_size": len(stdout),
        "stdout_sha256": hashlib.sha256(stdout).hexdigest(),
        "stdout_base64": base64.b64encode(stdout).decode("ascii"),
        "stderr_size": len(stderr),
        "stderr_sha256": hashlib.sha256(stderr).hexdigest(),
        "stderr_base64": base64.b64encode(stderr).decode("ascii"),
    }


def validate_execution_evidence(payload: dict[str, Any]) -> None:
    for stream in ("stdout", "stderr"):
        encoded = payload.get(f"{stream}_base64")
        if not isinstance(encoded, str):
            raise RuntimeError(f"batch execution evidence has no {stream} payload")
        try:
            raw = base64.b64decode(encoded, validate=True)
        except ValueError as exc:
            raise RuntimeError(f"batch execution evidence has invalid {stream} Base64") from exc
        if payload.get(f"{stream}_size") != len(raw):
            raise RuntimeError(f"batch execution evidence {stream} size mismatch")
        if payload.get(f"{stream}_sha256") != hashlib.sha256(raw).hexdigest():
            raise RuntimeError(f"batch execution evidence {stream} hash mismatch")


def canonical_json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def canonical_json_sha256(payload: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def write_jsonl(
    path: Path, rows: Iterable[dict[str, Any]], *, allow_identical: bool = False
) -> None:
    payload = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
        for row in rows
    )
    atomic_publish_text(path, payload, allow_identical=allow_identical)


def evenly_spaced_indices(total: int = 81, wanted: int = 30) -> list[int]:
    if isinstance(total, bool) or isinstance(wanted, bool) or total < wanted or wanted < 1:
        raise RuntimeError("invalid frame-sampling dimensions")
    if wanted == 1:
        return [0]
    indices = [round(index * (total - 1) / (wanted - 1)) for index in range(wanted)]
    if len(indices) != wanted or len(set(indices)) != wanted:
        raise RuntimeError("frame sampling did not produce the exact requested cardinality")
    return indices


SAMPLED_FRAME_INDICES = evenly_spaced_indices()


def portable_role(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value or "\0" in value:
        raise RuntimeError(f"invalid portable role for {field}: {value!r}")
    role = PurePosixPath(value)
    if role.is_absolute() or value in {".", ".."} or ".." in role.parts:
        raise RuntimeError(f"non-portable role for {field}: {value!r}")
    return value


def contains_absolute_machine_path(payload: Any) -> bool:
    if isinstance(payload, dict):
        return any(
            contains_absolute_machine_path(key)
            or contains_absolute_machine_path(value)
            for key, value in payload.items()
        )
    if isinstance(payload, list):
        return any(contains_absolute_machine_path(value) for value in payload)
    if not isinstance(payload, str):
        return False
    return (
        payload.startswith(("/", "\\"))
        or re.match(r"^[A-Za-z]:[\\/]", payload) is not None
        or payload.startswith("file://")
    )


def file_identity(path: Path, label: str) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    if not resolved.is_file():
        raise RuntimeError(f"{label} is not a regular file: {path}")
    payload = read_stable_bytes(resolved)
    return {
        "name": resolved.name,
        "size": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def model_snapshot_identity(
    path: Path,
    *,
    caption_lock: dict[str, Any],
    official_lock_path: Path,
) -> dict[str, Any]:
    """Verify one exact, owner-approved model snapshot.

    A revision-looking directory name and a self-reported live hash are not an
    approval boundary.  The trusted file set/content hashes must first be
    anchored by ``official_sources.lock.json``.
    """

    return verify_approved_snapshot(
        path,
        caption_lock=caption_lock,
        official_lock_path=official_lock_path,
    )


def tool_bundle_identity(
    caption_python: Path, caption_tool: Path, dependencies: list[Path]
) -> dict[str, Any]:
    runtime = file_identity(caption_python, "caption Python")
    entrypoint = file_identity(caption_tool, "caption tool")
    tools = [entrypoint]
    seen = {entrypoint["name"]}
    for path in dependencies:
        identity = file_identity(path, "caption tool dependency")
        if identity["name"] in seen:
            raise RuntimeError(f"duplicate caption tool filename: {identity['name']}")
        seen.add(identity["name"])
        tools.append(identity)
    return {
        "caption_python": runtime,
        "entrypoint": entrypoint,
        "files": tools,
        "bundle_sha256": canonical_json_sha256(tools),
    }


def media_binary_identity(ffmpeg: Path, ffprobe: Path) -> dict[str, Any]:
    identities: dict[str, Any] = {}
    for label, path in (("ffmpeg", ffmpeg), ("ffprobe", ffprobe)):
        identity = file_identity(path, label)
        completed = subprocess.run(
            [str(path.resolve(strict=True)), "-version"],
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0 or not completed.stdout.strip():
            raise RuntimeError(f"could not capture {label} version")
        identities[label] = {
            **identity,
            "version": completed.stdout.splitlines()[0].strip(),
        }
    return identities


def workspace_identity(
    bundle: dict[str, Any], release_id: str, shard_id: str, plan_identity: dict[str, Any]
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "pipeline_release": bundle["pipeline_release"],
        "release_id": release_id,
        "shard_id": shard_id,
        "pipeline_contract_sha256": bundle["contract_sha256"],
        "official_sources_lock_sha256": bundle["official_lock_sha256"],
        **plan_identity,
    }


def validate_upstream(
    *,
    candidates_path: Path,
    upstream_manifest_path: Path,
    upstream_gate_path: Path,
    release_plan_path: Path,
    workspace: Path,
    release_id: str,
    shard_id: str,
    expected_clips: int,
    bundle: dict[str, Any],
    plan_identity: dict[str, Any],
) -> dict[str, Any]:
    for label, path in (
        ("candidate manifest", candidates_path),
        ("accepted upstream manifest", upstream_manifest_path),
        ("accepted upstream gate", upstream_gate_path),
        ("release plan", release_plan_path),
    ):
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"{label} is missing or symlinked: {path}")
    candidates, candidate_sha256 = read_jsonl_snapshot(candidates_path)
    if candidate_sha256 != plan_identity["shard_manifest_sha256"]:
        raise RuntimeError("candidate shard changed after release-plan validation")
    selected_count = len(candidates)
    if selected_count <= 0:
        raise RuntimeError("candidate shard is empty")
    candidate_ids: list[str] = []
    for index, candidate in enumerate(candidates):
        candidate_ids.append(
            validate_identifier(candidate.get("clip_id"), f"candidate[{index}].clip_id")
        )
        validate_identifier(candidate.get("video_id"), f"candidate[{index}].video_id")
    if len(set(candidate_ids)) != selected_count:
        raise RuntimeError("candidate manifest contains duplicate clip identities")

    rows, upstream_manifest_sha256 = read_jsonl_snapshot(upstream_manifest_path)
    gate, upstream_gate_sha256 = read_json_snapshot(upstream_gate_path)
    accepted_count = len(rows)
    if accepted_count <= 0:
        raise RuntimeError("accepted upstream manifest is empty")
    if expected_clips > 0 and accepted_count != expected_clips:
        raise RuntimeError("accepted count differs from --expected-clips")
    expected_clips = accepted_count
    accepted_ids = [row.get("clip_id") for row in rows]
    accepted_set = set(accepted_ids)
    if len(accepted_set) != accepted_count or not accepted_set.issubset(set(candidate_ids)):
        raise RuntimeError("accepted upstream manifest is not a unique candidate subset")
    if accepted_ids != [clip_id for clip_id in candidate_ids if clip_id in accepted_set]:
        raise RuntimeError("accepted upstream manifest is not a candidate-order-preserving subset")
    candidate_by_id = {candidate["clip_id"]: candidate for candidate in candidates}
    accepted_candidates = [candidate_by_id[clip_id] for clip_id in accepted_ids]

    gate_expected = {
        "schema_version": 1,
        "stage": "qa_reviewed",
        "status": "pass",
        "pipeline_release": bundle["pipeline_release"],
        "release_id": release_id,
        "shard_id": shard_id,
        "selected_count": selected_count,
        "reviewed_count": selected_count,
        "accepted_count": expected_clips,
        "rejected_count": selected_count - expected_clips,
        "unresolved_count": 0,
        "physical_contract": PHYSICAL_CONTRACT,
        "candidate_manifest_sha256": candidate_sha256,
        "accepted_manifest_sha256": upstream_manifest_sha256,
        "pipeline_contract_sha256": bundle["contract_sha256"],
        "official_sources_lock_sha256": bundle["official_lock_sha256"],
        "release_plan_sha256": plan_identity["release_plan_sha256"],
        "shard_manifest_sha256": plan_identity["shard_manifest_sha256"],
    }
    for field, expected in gate_expected.items():
        if gate.get(field) != expected:
            raise RuntimeError(f"accepted upstream gate mismatch for {field}")
    canonical_manifest_sha256 = validate_sha256(
        gate.get("canonical_manifest_sha256"),
        "accepted upstream gate canonical_manifest_sha256",
    )
    qa_manifest_sha256 = validate_sha256(
        gate.get("qa_manifest_sha256"),
        "accepted upstream gate qa_manifest_sha256",
    )

    media: dict[str, dict[str, Any]] = {}
    for index, (candidate, row) in enumerate(zip(accepted_candidates, rows, strict=True)):
        clip_id = accepted_ids[index]
        expected_row = {
            "schema_version": 1,
            "pipeline_release": bundle["pipeline_release"],
            "release_id": release_id,
            "shard_id": shard_id,
            "clip_id": clip_id,
            "video_id": candidate["video_id"],
            "status": "accepted",
            "physical_contract": PHYSICAL_CONTRACT,
            "candidate_manifest_sha256": candidate_sha256,
            "canonical_manifest_sha256": canonical_manifest_sha256,
            "qa_manifest_sha256": qa_manifest_sha256,
        }
        for field, expected in expected_row.items():
            if row.get(field) != expected:
                raise RuntimeError(f"accepted upstream row mismatch for {clip_id}/{field}")
        media[clip_id] = {}
        for eye in ("left", "right"):
            declared = row.get(f"canonical_{eye}")
            if not isinstance(declared, dict):
                raise RuntimeError(f"accepted upstream row has no {eye}-eye input: {clip_id}")
            expected_role = (
                Path("artifacts")
                / "canonical_832x480_16fps_81f"
                / "pairs"
                / clip_id
                / f"{eye}.mp4"
            ).as_posix()
            role = portable_role(
                declared.get("role"), f"{clip_id}.canonical_{eye}.role"
            )
            if role != expected_role:
                raise RuntimeError(f"accepted upstream {eye}-eye role mismatch: {clip_id}")
            path = workspace / role
            require_safe_output_path(path, workspace, f"accepted canonical {eye} eye")
            if path.is_symlink() or not path.is_file():
                raise RuntimeError(
                    f"accepted canonical {eye} eye is missing or symlinked: {clip_id}"
                )
            live = {
                "role": role,
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            if declared != live:
                raise RuntimeError(
                    f"accepted canonical {eye}-eye identity mismatch: {clip_id}"
                )
            media[clip_id][eye] = {"path": path, **live}
        if os.path.samefile(media[clip_id]["left"]["path"], media[clip_id]["right"]["path"]):
            raise RuntimeError(f"accepted canonical eyes alias one file: {clip_id}")
    return {
        "candidates": accepted_candidates,
        "selected_candidates": candidates,
        "selected_count": selected_count,
        "rejected_count": selected_count - expected_clips,
        "candidate_manifest_sha256": candidate_sha256,
        "upstream_rows": rows,
        "upstream_manifest_sha256": upstream_manifest_sha256,
        "upstream_gate": gate,
        "upstream_gate_sha256": upstream_gate_sha256,
        "canonical_manifest_sha256": canonical_manifest_sha256,
        "qa_manifest_sha256": qa_manifest_sha256,
        "media": media,
        "expected_clips": expected_clips,
        "release_plan_sha256": plan_identity["release_plan_sha256"],
    }


def stage_config(
    *,
    bundle: dict[str, Any],
    model_identity: dict[str, Any],
    tools_identity: dict[str, Any],
    media_binaries: dict[str, Any],
) -> dict[str, Any]:
    caption_lock = bundle["official_lock"]["caption"]
    caption_contract = bundle["contract"]["caption"]
    expected_contract = {
        "input_eye": PHYSICAL_CONTRACT["input_eye"],
        "sampled_frames": GENERATION_CONTRACT["sampled_frames"],
        "require_final_canonical_input": True,
        "grid_width": GENERATION_CONTRACT["grid_width"],
        "grid_height": GENERATION_CONTRACT["grid_height"],
        "grid_image_width": GENERATION_CONTRACT["grid_image_width"],
        "grid_image_height": GENERATION_CONTRACT["grid_image_height"],
        "hd_num": GENERATION_CONTRACT["hd_num"],
        "dtype": GENERATION_CONTRACT["dtype"],
        "max_new_tokens": GENERATION_CONTRACT["max_new_tokens"],
        "do_sample": GENERATION_CONTRACT["do_sample"],
        "temperature": GENERATION_CONTRACT["temperature"],
        "top_p": GENERATION_CONTRACT["top_p"],
        "repetition_penalty": GENERATION_CONTRACT["repetition_penalty"],
        "prompt": GENERATION_CONTRACT["prompt"],
        "decode_mode": DECODE_CONTRACT["mode"],
    }
    if caption_contract != expected_contract:
        raise RuntimeError("caption stage constants differ from the frozen pipeline contract")
    expected_lock = {
        "input_eye": PHYSICAL_CONTRACT["input_eye"],
        "sampled_frames": GENERATION_CONTRACT["sampled_frames"],
        "grid": f"{GENERATION_CONTRACT['grid_width']}x{GENERATION_CONTRACT['grid_height']}",
        "image_size": (
            f"{GENERATION_CONTRACT['grid_image_width']}x"
            f"{GENERATION_CONTRACT['grid_image_height']}"
        ),
        "hd_num": GENERATION_CONTRACT["hd_num"],
        "production_rule": "sample only from the final physical 81 frames",
    }
    for field, expected in expected_lock.items():
        if caption_lock.get(field) != expected:
            raise RuntimeError(f"caption source lock mismatch for {field}")
    return {
        "schema_version": 1,
        "protocol": PROTOCOL,
        "physical_contract": PHYSICAL_CONTRACT,
        "sampled_frame_indices": SAMPLED_FRAME_INDICES,
        "decode_contract": DECODE_CONTRACT,
        "generation_contract": GENERATION_CONTRACT,
        "execution_mode": "one_batch_process_and_one_model_load_per_shard",
        "model": {
            "model_id": caption_lock["model_id"],
            **model_identity,
        },
        "tools": tools_identity,
        "media_binaries": media_binaries,
        "offline_environment": OFFLINE_ENVIRONMENT,
        "controller_sha256": sha256_file(Path(__file__)),
        "pipeline_contract_sha256": bundle["contract_sha256"],
        "official_sources_lock_sha256": bundle["official_lock_sha256"],
    }


def build_caption_command(
    *,
    caption_python: Path,
    caption_tool: Path,
    request_path: Path,
    request_sha256: str,
    batch_id: str,
    expected_results: int,
    model_snapshot: Path,
    ffmpeg: Path,
    ffprobe: Path,
    config: dict[str, Any],
) -> list[str]:
    model = config["model"]
    generation = config["generation_contract"]
    return [
        str(caption_python.resolve(strict=True)),
        str(caption_tool.resolve(strict=True)),
        "--protocol",
        PROTOCOL,
        "--request-jsonl",
        str(request_path.resolve(strict=True)),
        "--request-sha256",
        request_sha256,
        "--batch-id",
        batch_id,
        "--expected-results",
        str(expected_results),
        "--model-snapshot",
        str(model_snapshot.resolve(strict=True)),
        "--model-id",
        model["model_id"],
        "--model-revision",
        model["revision"],
        "--model-tree-sha256",
        model["tree_sha256"],
        "--tool-bundle-sha256",
        config["tools"]["bundle_sha256"],
        "--caption-tool-sha256",
        config["tools"]["entrypoint"]["sha256"],
        "--caption-python-sha256",
        config["tools"]["caption_python"]["sha256"],
        "--ffmpeg",
        str(ffmpeg.resolve(strict=True)),
        "--ffmpeg-sha256",
        config["media_binaries"]["ffmpeg"]["sha256"],
        "--ffprobe",
        str(ffprobe.resolve(strict=True)),
        "--ffprobe-sha256",
        config["media_binaries"]["ffprobe"]["sha256"],
        "--grid",
        f"{generation['grid_width']}x{generation['grid_height']}",
        "--grid-image-size",
        f"{generation['grid_image_width']}x{generation['grid_image_height']}",
        "--hd-num",
        str(generation["hd_num"]),
        "--dtype",
        generation["dtype"],
        "--max-new-tokens",
        str(generation["max_new_tokens"]),
        "--do-sample",
        "true" if generation["do_sample"] else "false",
        "--temperature",
        str(generation["temperature"]),
        "--top-p",
        str(generation["top_p"]),
        "--repetition-penalty",
        str(generation["repetition_penalty"]),
        "--prompt",
        generation["prompt"],
        "--decode-mode",
        DECODE_CONTRACT["mode"],
        "--output-format",
        "jsonl-stdout",
    ]


def normalize_adapter_result(
    payload: Any,
    *,
    candidate: dict[str, Any],
    media_sha256: str,
    config: dict[str, Any],
    batch_id: str,
    batch_position: int,
    batch_size: int,
    batch_request_sha256: str,
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise RuntimeError("caption adapter stdout is not one JSON object")
    expected = {
        "schema_version": 1,
        "status": "pass",
        "protocol": PROTOCOL,
        "batch_id": batch_id,
        "batch_position": batch_position,
        "batch_size": batch_size,
        "batch_request_sha256": batch_request_sha256,
        "clip_id": candidate["clip_id"],
        "video_id": candidate["video_id"],
        "input_media_sha256": media_sha256,
        "physical_frames": PHYSICAL_CONTRACT["frames"],
        "sampled_frame_indices": SAMPLED_FRAME_INDICES,
        "decode_contract": DECODE_CONTRACT,
        "model_id": config["model"]["model_id"],
        "model_revision": config["model"]["revision"],
        "model_tree_sha256": config["model"]["tree_sha256"],
        "tool_bundle_sha256": config["tools"]["bundle_sha256"],
        "caption_python_sha256": config["tools"]["caption_python"]["sha256"],
        "generation_contract": GENERATION_CONTRACT,
    }
    for field, value in expected.items():
        if payload.get(field) != value:
            raise RuntimeError(f"caption adapter result mismatch for {field}")
    caption = payload.get("caption")
    if not isinstance(caption, str) or caption != caption.strip() or not caption:
        raise RuntimeError("caption must be a non-empty, already-trimmed string")
    if "\0" in caption or "\n" in caption or "\r" in caption:
        raise RuntimeError("caption contains a forbidden NUL or line break")
    if len(caption.encode("utf-8")) > 65536:
        raise RuntimeError("caption exceeds the 64 KiB UTF-8 limit")
    if caption.casefold().startswith(("error", "failed", "exception", "traceback")):
        raise RuntimeError("caption looks like an error template")
    sampled_mjpeg = payload.get("sampled_mjpeg")
    if (
        not isinstance(sampled_mjpeg, dict)
        or sampled_mjpeg.get("sampled_mjpeg_count") != 30
        or not isinstance(sampled_mjpeg.get("sampled_mjpeg_total_bytes"), int)
        or sampled_mjpeg["sampled_mjpeg_total_bytes"] <= 0
    ):
        raise RuntimeError("caption adapter has invalid sampled-MJPEG evidence")
    validate_sha256(
        sampled_mjpeg.get("sampled_mjpeg_sha256"),
        "caption adapter sampled_mjpeg_sha256",
    )
    runtime = payload.get("runtime")
    if not isinstance(runtime, dict) or contains_absolute_machine_path(runtime):
        raise RuntimeError("caption adapter runtime identity is missing or non-portable")
    for field in (
        "python_version",
        "packages",
        "ffmpeg_version",
        "ffprobe_version",
        "ffmpeg_sha256",
        "ffprobe_sha256",
    ):
        if field not in runtime:
            raise RuntimeError(f"caption adapter runtime identity lacks {field}")
    if (
        runtime["ffmpeg_sha256"] != config["media_binaries"]["ffmpeg"]["sha256"]
        or runtime["ffprobe_sha256"]
        != config["media_binaries"]["ffprobe"]["sha256"]
        or runtime["ffmpeg_version"] != config["media_binaries"]["ffmpeg"]["version"]
        or runtime["ffprobe_version"] != config["media_binaries"]["ffprobe"]["version"]
    ):
        raise RuntimeError("caption adapter/runtime media-binary identity mismatch")
    return {
        **expected,
        "caption": caption,
        "sampled_mjpeg": sampled_mjpeg,
        "runtime": runtime,
    }


def deterministic_batch_id(contract_hash: str, candidates: list[dict[str, Any]]) -> str:
    return hashlib.sha256(
        "\0".join((contract_hash, *(row["clip_id"] for row in candidates))).encode(
            "utf-8"
        )
    ).hexdigest()[:32]


def batch_paths(workspace: Path, batch_id: str) -> dict[str, Path]:
    validate_identifier(batch_id, "caption batch_id")
    return {
        "request": workspace / "requests" / STAGE / f"{batch_id}.jsonl",
        "receipt": workspace / "receipts" / "caption_batches" / f"{batch_id}.json",
    }


def build_batch_request_rows(
    candidates: list[dict[str, Any]],
    media_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    size = len(candidates)
    return [
        {
            "schema_version": 1,
            "protocol": PROTOCOL,
            "batch_position": position,
            "batch_size": size,
            "clip_id": candidate["clip_id"],
            "video_id": candidate["video_id"],
            "input_video": str(
                media_by_id[candidate["clip_id"]]["left"]["path"].resolve(strict=True)
            ),
            "input_media_sha256": media_by_id[candidate["clip_id"]]["left"]["sha256"],
            "physical_frames": PHYSICAL_CONTRACT["frames"],
            "sampled_frame_indices": SAMPLED_FRAME_INDICES,
            "decode_contract": DECODE_CONTRACT,
        }
        for position, candidate in enumerate(candidates)
    ]


def parse_batch_stdout(stdout: str, expected_count: int) -> list[dict[str, Any]]:
    if not stdout.endswith("\n"):
        raise RuntimeError("batch adapter stdout must end with one newline")
    lines = stdout.splitlines()
    if len(lines) != expected_count:
        raise RuntimeError(
            f"batch adapter result count mismatch: {len(lines)} != {expected_count}"
        )
    try:
        rows = [json.loads(line) for line in lines]
    except json.JSONDecodeError as exc:
        raise RuntimeError("batch adapter stdout contains invalid JSONL") from exc
    if any(not isinstance(row, dict) for row in rows):
        raise RuntimeError("batch adapter JSONL contains a non-object result")
    return rows


def receipt_paths(workspace: Path, clip_id: str) -> dict[str, Path]:
    return {
        "caption": workspace
        / "artifacts"
        / "caption_81f_dataset"
        / "right"
        / f"{clip_id}.txt",
        "left_view": workspace
        / "artifacts"
        / "caption_81f_dataset"
        / "left"
        / f"{clip_id}.mp4",
        "right_view": workspace
        / "artifacts"
        / "caption_81f_dataset"
        / "right"
        / f"{clip_id}.mp4",
        "adapter_result": workspace / "artifacts" / STAGE / "results" / f"{clip_id}.json",
        "receipt": workspace / "receipts" / STAGE / f"{clip_id}.json",
    }


def publish_hardlink(source: Path, destination: Path, workspace: Path) -> None:
    require_safe_output_path(destination, workspace, "caption dataset hardlink")
    if source.is_symlink() or not source.is_file():
        raise RuntimeError(f"caption dataset hardlink source is missing/symlinked: {source}")
    if destination.exists() or destination.is_symlink():
        raise RuntimeError(f"caption dataset hardlink destination exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    require_safe_output_path(destination, workspace, "caption dataset hardlink")
    os.link(source, destination)
    fsync_directory(destination.parent)


def dataset_view_seal(receipts: list[dict[str, Any]]) -> dict[str, Any]:
    payload_rows = [
        {
            "stem": receipt["clip_id"],
            "left_mp4": receipt["dataset_view"]["left"],
            "right_mp4": receipt["dataset_view"]["right"],
            "right_txt": receipt["caption"],
        }
        for receipt in receipts
    ]
    count = len(payload_rows)
    return {
        "root_role": "artifacts/caption_81f_dataset",
        "left_root_role": "artifacts/caption_81f_dataset/left",
        "right_root_role": "artifacts/caption_81f_dataset/right",
        "accepted_stem_count": count,
        "left_mp4_count": count,
        "right_mp4_count": count,
        "right_txt_count": count,
        "payload_tree_sha256": canonical_json_sha256(payload_rows),
        "canonical_hardlinks_samefile_verified": True,
        "top_level_payload_scope_only": True,
        "permitted_downstream_child_role": "artifacts/caption_81f_dataset/right/cache",
        "permitted_cache_namespace_role": (
            "artifacts/caption_81f_dataset/right/cache/wan_stereo"
        ),
        "cache_contents_in_caption_seal": False,
    }


def validate_receipt(
    receipt: dict[str, Any],
    *,
    candidate: dict[str, Any],
    media: dict[str, Any],
    workspace: Path,
    config: dict[str, Any],
    config_sha256: str,
    contract_hash: str,
    upstream: dict[str, Any],
    bundle: dict[str, Any],
    release_id: str,
    shard_id: str,
) -> dict[str, Any]:
    expected = {
        "schema_version": 1,
        "pipeline_release": bundle["pipeline_release"],
        "release_id": release_id,
        "shard_id": shard_id,
        "clip_id": candidate["clip_id"],
        "video_id": candidate["video_id"],
        "status": "captioned",
        "domain_label": "parallel",
        "physical_contract": PHYSICAL_CONTRACT,
        "sampled_frame_indices": SAMPLED_FRAME_INDICES,
        "decode_contract": DECODE_CONTRACT,
        "generation_contract": GENERATION_CONTRACT,
        "model": config["model"],
        "tools": config["tools"],
        "media_binaries": config["media_binaries"],
        "config_sha256": config_sha256,
        "contract_hash": contract_hash,
        "candidate_manifest_sha256": upstream["candidate_manifest_sha256"],
        "upstream_manifest_sha256": upstream["upstream_manifest_sha256"],
        "upstream_gate_sha256": upstream["upstream_gate_sha256"],
        "canonical_manifest_sha256": upstream["canonical_manifest_sha256"],
        "qa_manifest_sha256": upstream["qa_manifest_sha256"],
        "release_plan_sha256": upstream["release_plan_sha256"],
        "pipeline_contract_sha256": bundle["contract_sha256"],
        "official_sources_lock_sha256": bundle["official_lock_sha256"],
        "source_media": {
            eye: {
                "role": media[eye]["role"],
                "size": media[eye]["size"],
                "sha256": media[eye]["sha256"],
            }
            for eye in ("left", "right")
        },
    }
    for field, value in expected.items():
        if receipt.get(field) != value:
            raise RuntimeError(f"caption receipt mismatch for {candidate['clip_id']}/{field}")
    batch = receipt.get("batch")
    if not isinstance(batch, dict):
        raise RuntimeError("caption receipt has no batch binding")
    batch_id = validate_identifier(batch.get("batch_id"), "caption receipt batch_id")
    position = next(
        index
        for index, item in enumerate(upstream["candidates"])
        if item["clip_id"] == candidate["clip_id"]
    )
    if (
        batch.get("batch_position") != position
        or batch.get("batch_size") != upstream["expected_clips"]
    ):
        raise RuntimeError("caption receipt batch position/size mismatch")
    batch_live: dict[str, tuple[Path, dict[str, Any]]] = {}
    expected_batch_paths = batch_paths(workspace, batch_id)
    for field, path in expected_batch_paths.items():
        declared = batch.get(field)
        if not isinstance(declared, dict):
            raise RuntimeError(f"caption receipt has no batch {field} identity")
        require_safe_output_path(path, workspace, f"caption batch {field}")
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"caption batch {field} is missing or symlinked")
        live = {
            "role": path.relative_to(workspace).as_posix(),
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        if declared != live:
            raise RuntimeError(f"caption batch {field} identity mismatch")
        batch_live[field] = (path, live)
    batch_receipt, _ = read_json_snapshot(batch_live["receipt"][0])
    expected_batch_receipt = {
        "schema_version": 1,
        "stage": STAGE,
        "status": "pass",
        "batch_id": batch_id,
        "batch_size": upstream["expected_clips"],
        "ordered_clip_ids": [item["clip_id"] for item in upstream["candidates"]],
        "result_count": upstream["expected_clips"],
        "ordered_result_clip_ids": [item["clip_id"] for item in upstream["candidates"]],
        "request": batch_live["request"][1],
        "config_sha256": config_sha256,
        "contract_hash": contract_hash,
        "candidate_manifest_sha256": upstream["candidate_manifest_sha256"],
        "upstream_manifest_sha256": upstream["upstream_manifest_sha256"],
        "upstream_gate_sha256": upstream["upstream_gate_sha256"],
        "canonical_manifest_sha256": upstream["canonical_manifest_sha256"],
        "qa_manifest_sha256": upstream["qa_manifest_sha256"],
    }
    for field, value in expected_batch_receipt.items():
        if batch_receipt.get(field) != value:
            raise RuntimeError(f"caption batch receipt mismatch for {field}")
    execution = batch_receipt.get("execution_evidence")
    if (
        not isinstance(execution, dict)
        or execution.get("returncode") != 0
        or execution.get("timed_out") is not False
        or execution.get("stderr_size") != 0
        or execution.get("stdout_size") is None
    ):
        raise RuntimeError("caption batch execution evidence is not a clean success")
    validate_execution_evidence(execution)
    if batch_receipt.get("post_run_identity_match") is not True:
        raise RuntimeError("caption batch lacks a successful post-run identity check")
    batch_runtime = batch_receipt.get("runtime")
    if not isinstance(batch_runtime, dict):
        raise RuntimeError("caption batch receipt has no runtime identity")
    dataset_view = receipt.get("dataset_view")
    if not isinstance(dataset_view, dict):
        raise RuntimeError("caption receipt has no sealed dataset view")
    paths = receipt_paths(workspace, candidate["clip_id"])
    for eye in ("left", "right"):
        view_path = paths[f"{eye}_view"]
        source_path = media[eye]["path"]
        require_safe_output_path(view_path, workspace, f"caption dataset {eye} view")
        if view_path.is_symlink() or not view_path.is_file():
            raise RuntimeError(f"caption dataset {eye} view is missing or symlinked")
        declared = dataset_view.get(eye)
        expected_view = {
            "role": view_path.relative_to(workspace).as_posix(),
            "size": source_path.stat().st_size,
            "sha256": sha256_file(source_path),
            "samefile_as_canonical": True,
        }
        if declared != expected_view or not os.path.samefile(source_path, view_path):
            raise RuntimeError(f"caption dataset {eye} hardlink relation mismatch")
    caption = receipt.get("caption")
    result = receipt.get("adapter_result")
    if not isinstance(caption, dict) or not isinstance(result, dict):
        raise RuntimeError("caption receipt is missing output identities")
    for label, declared, path in (
        ("caption", caption, paths["caption"]),
        ("adapter_result", result, paths["adapter_result"]),
    ):
        require_safe_output_path(path, workspace, label)
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"caption output is missing or symlinked: {label}")
        expected_role = path.relative_to(workspace).as_posix()
        if declared.get("role") != expected_role:
            raise RuntimeError(f"caption output role mismatch: {label}")
        if declared.get("size") != path.stat().st_size or declared.get("sha256") != sha256_file(path):
            raise RuntimeError(f"caption output hash/size mismatch: {label}")
    caption_bytes = paths["caption"].read_bytes()
    try:
        caption_text = caption_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RuntimeError("caption output is not UTF-8") from exc
    if not caption_text.endswith("\n") or not caption_text[:-1] or "\n" in caption_text[:-1]:
        raise RuntimeError("caption file must contain exactly one non-empty line")
    text = caption_text[:-1]
    if caption.get("text_sha256") != hashlib.sha256(text.encode("utf-8")).hexdigest():
        raise RuntimeError("caption text hash mismatch")
    adapter_payload, _ = read_json_snapshot(paths["adapter_result"])
    normalized = normalize_adapter_result(
        adapter_payload,
        candidate=candidate,
        media_sha256=media["left"]["sha256"],
        config=config,
        batch_id=batch_id,
        batch_position=position,
        batch_size=upstream["expected_clips"],
        batch_request_sha256=batch_live["request"][1]["sha256"],
    )
    if normalized["caption"] != text:
        raise RuntimeError("adapter result and caption text differ")
    if receipt.get("sampled_mjpeg") != normalized["sampled_mjpeg"]:
        raise RuntimeError("caption receipt sampled-MJPEG identity mismatch")
    if normalized["runtime"] != batch_runtime:
        raise RuntimeError("adapter result and batch runtime identities differ")
    if contains_absolute_machine_path(receipt):
        raise RuntimeError("portable caption receipt contains an absolute machine path")
    return dict(receipt)


def run_batch(
    *,
    args: argparse.Namespace,
    candidates: list[dict[str, Any]],
    config: dict[str, Any],
    config_sha256: str,
    contract_hash: str,
    upstream: dict[str, Any],
    bundle: dict[str, Any],
) -> list[dict[str, Any]]:
    if not candidates:
        raise RuntimeError("caption batch may not be empty")
    for candidate in candidates:
        paths = receipt_paths(args.workspace, candidate["clip_id"])
        for label, path in paths.items():
            require_safe_output_path(path, args.workspace, f"caption {label}")
        if any(path.exists() or path.is_symlink() for path in paths.values()):
            raise RuntimeError("partial caption outputs already exist; use a fresh workspace")
    batch_id = deterministic_batch_id(contract_hash, candidates)
    paths_for_batch = batch_paths(args.workspace, batch_id)
    for label, path in paths_for_batch.items():
        require_safe_output_path(path, args.workspace, f"caption batch {label}")
        if path.exists() or path.is_symlink():
            raise RuntimeError("partial caption batch evidence already exists; use a fresh workspace")
    request_rows = build_batch_request_rows(candidates, upstream["media"])
    write_jsonl(paths_for_batch["request"], request_rows)
    request_identity = {
        "role": paths_for_batch["request"].relative_to(args.workspace).as_posix(),
        "size": paths_for_batch["request"].stat().st_size,
        "sha256": sha256_file(paths_for_batch["request"]),
    }
    command = build_caption_command(
        caption_python=args.caption_python,
        caption_tool=args.caption_tool,
        request_path=paths_for_batch["request"],
        request_sha256=request_identity["sha256"],
        batch_id=batch_id,
        expected_results=len(candidates),
        model_snapshot=args.model_snapshot,
        ffmpeg=args.ffmpeg,
        ffprobe=args.ffprobe,
        config=config,
    )
    environment = os.environ.copy()
    environment.update(OFFLINE_ENVIRONMENT)
    try:
        completed = subprocess.run(
            command,
            cwd=args.workspace,
            env=environment,
            check=False,
            capture_output=True,
            timeout=args.caption_timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        evidence = execution_evidence(
            None,
            exc.stdout if isinstance(exc.stdout, bytes) else None,
            exc.stderr if isinstance(exc.stderr, bytes) else None,
            timed_out=True,
        )
        raise CaptionAdapterError("caption adapter timed out", evidence) from exc
    evidence = execution_evidence(
        completed.returncode, completed.stdout, completed.stderr, timed_out=False
    )
    if completed.returncode != 0:
        raise CaptionAdapterError(
            f"caption adapter exited {completed.returncode}", evidence
        )
    try:
        stdout = completed.stdout.decode("utf-8", errors="strict")
        stderr = completed.stderr.decode("utf-8", errors="strict")
        if stderr.strip():
            raise RuntimeError("caption adapter wrote to stderr on a purported success")
        adapter_rows = parse_batch_stdout(stdout, len(candidates))
        normalized_rows = [
            normalize_adapter_result(
                payload,
                candidate=candidate,
                media_sha256=upstream["media"][candidate["clip_id"]]["left"]["sha256"],
                config=config,
                batch_id=batch_id,
                batch_position=position,
                batch_size=len(candidates),
                batch_request_sha256=request_identity["sha256"],
            )
            for position, (candidate, payload) in enumerate(
                zip(candidates, adapter_rows, strict=True)
            )
        ]
    except (UnicodeDecodeError, json.JSONDecodeError, RuntimeError) as exc:
        raise CaptionAdapterError(str(exc), evidence) from exc
    post_run_identity = {
        "model": {
            "model_id": config["model"]["model_id"],
            **model_snapshot_identity(
                args.model_snapshot,
                caption_lock=bundle["official_lock"]["caption"],
                official_lock_path=args.official_sources_lock,
            ),
        },
        "tools": tool_bundle_identity(
            args.caption_python, args.caption_tool, args.caption_tool_dependency
        ),
        "media_binaries": media_binary_identity(args.ffmpeg, args.ffprobe),
    }
    if (
        post_run_identity["model"] != config["model"]
        or post_run_identity["tools"] != config["tools"]
        or post_run_identity["media_binaries"] != config["media_binaries"]
    ):
        raise CaptionAdapterError(
            "model/tool/media-binary identity changed during caption batch", evidence
        )
    runtimes = [row["runtime"] for row in normalized_rows]
    if any(runtime != runtimes[0] for runtime in runtimes[1:]):
        raise CaptionAdapterError(
            "caption adapter runtime identity changed within one batch", evidence
        )
    batch_receipt = {
        "schema_version": 1,
        "stage": STAGE,
        "status": "pass",
        "batch_id": batch_id,
        "batch_size": len(candidates),
        "ordered_clip_ids": [candidate["clip_id"] for candidate in candidates],
        "result_count": len(normalized_rows),
        "ordered_result_clip_ids": [row["clip_id"] for row in normalized_rows],
        "request": request_identity,
        "execution_evidence": evidence,
        "runtime": runtimes[0],
        "post_run_identity_match": True,
        "config_sha256": config_sha256,
        "contract_hash": contract_hash,
        "candidate_manifest_sha256": upstream["candidate_manifest_sha256"],
        "upstream_manifest_sha256": upstream["upstream_manifest_sha256"],
        "upstream_gate_sha256": upstream["upstream_gate_sha256"],
        "canonical_manifest_sha256": upstream["canonical_manifest_sha256"],
        "qa_manifest_sha256": upstream["qa_manifest_sha256"],
    }
    if contains_absolute_machine_path(batch_receipt):
        raise RuntimeError("controller attempted to publish non-portable batch evidence")
    atomic_publish_json(paths_for_batch["receipt"], batch_receipt)
    batch_receipt_identity = {
        "role": paths_for_batch["receipt"].relative_to(args.workspace).as_posix(),
        "size": paths_for_batch["receipt"].stat().st_size,
        "sha256": sha256_file(paths_for_batch["receipt"]),
    }

    receipts: list[dict[str, Any]] = []
    for position, (candidate, normalized) in enumerate(
        zip(candidates, normalized_rows, strict=True)
    ):
        clip_id = candidate["clip_id"]
        media = upstream["media"][clip_id]
        paths = receipt_paths(args.workspace, clip_id)
        caption_text = normalized["caption"]
        caption_payload = (caption_text + "\n").encode("utf-8")
        result_payload = canonical_json_bytes(normalized)
        publish_hardlink(media["left"]["path"], paths["left_view"], args.workspace)
        publish_hardlink(media["right"]["path"], paths["right_view"], args.workspace)
        atomic_publish_text(paths["caption"], caption_text + "\n")
        atomic_publish_text(paths["adapter_result"], result_payload.decode("utf-8"))
        receipt = {
            "schema_version": 1,
            "pipeline_release": bundle["pipeline_release"],
            "release_id": args.release_id,
            "shard_id": args.shard_id,
            "clip_id": clip_id,
            "video_id": candidate["video_id"],
            "status": "captioned",
            "domain_label": "parallel",
            "physical_contract": PHYSICAL_CONTRACT,
            "sampled_frame_indices": SAMPLED_FRAME_INDICES,
            "decode_contract": DECODE_CONTRACT,
            "generation_contract": GENERATION_CONTRACT,
            "model": config["model"],
            "tools": config["tools"],
            "media_binaries": config["media_binaries"],
            "config_sha256": config_sha256,
            "contract_hash": contract_hash,
            "candidate_manifest_sha256": upstream["candidate_manifest_sha256"],
            "upstream_manifest_sha256": upstream["upstream_manifest_sha256"],
            "upstream_gate_sha256": upstream["upstream_gate_sha256"],
            "canonical_manifest_sha256": upstream["canonical_manifest_sha256"],
            "qa_manifest_sha256": upstream["qa_manifest_sha256"],
            "release_plan_sha256": upstream["release_plan_sha256"],
            "pipeline_contract_sha256": bundle["contract_sha256"],
            "official_sources_lock_sha256": bundle["official_lock_sha256"],
            "source_media": {
                eye: {
                    "role": media[eye]["role"],
                    "size": media[eye]["size"],
                    "sha256": media[eye]["sha256"],
                }
                for eye in ("left", "right")
            },
            "dataset_view": {
                eye: {
                    "role": paths[f"{eye}_view"].relative_to(args.workspace).as_posix(),
                    "size": media[eye]["size"],
                    "sha256": media[eye]["sha256"],
                    "samefile_as_canonical": True,
                }
                for eye in ("left", "right")
            },
            "batch": {
                "batch_id": batch_id,
                "batch_position": position,
                "batch_size": len(candidates),
                "request": request_identity,
                "receipt": batch_receipt_identity,
            },
            "sampled_mjpeg": normalized["sampled_mjpeg"],
            "caption": {
                "role": paths["caption"].relative_to(args.workspace).as_posix(),
                "size": len(caption_payload),
                "sha256": hashlib.sha256(caption_payload).hexdigest(),
                "text_sha256": hashlib.sha256(caption_text.encode("utf-8")).hexdigest(),
            },
            "adapter_result": {
                "role": paths["adapter_result"].relative_to(args.workspace).as_posix(),
                "size": len(result_payload),
                "sha256": hashlib.sha256(result_payload).hexdigest(),
            },
        }
        if contains_absolute_machine_path(receipt):
            raise RuntimeError("controller attempted to publish a non-portable receipt")
        atomic_publish_json(paths["receipt"], receipt)
        receipts.append(
            validate_receipt(
                receipt,
                candidate=candidate,
                media=media,
                workspace=args.workspace,
                config=config,
                config_sha256=config_sha256,
                contract_hash=contract_hash,
                upstream=upstream,
                bundle=bundle,
                release_id=args.release_id,
                shard_id=args.shard_id,
            )
        )
    return receipts


def record_failure(
    workspace: Path,
    candidate: dict[str, Any],
    attempt_id: str,
    contract_hash: str,
    exc: Exception,
    batch_failure: dict[str, Any] | None = None,
) -> None:
    path = (
        workspace
        / "receipts"
        / "caption_failures"
        / str(candidate.get("clip_id", "unknown"))
        / f"attempt-{attempt_id}-{uuid.uuid4().hex}.json"
    )
    require_safe_output_path(path, workspace, "caption failure evidence")
    payload = {
            "schema_version": 1,
            "stage": STAGE,
            "clip_id": candidate.get("clip_id"),
            "video_id": candidate.get("video_id"),
            "attempt_id": attempt_id,
            "contract_hash": contract_hash,
            "status": "failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "observed_unix_time": time.time(),
            "requires_new_workspace": True,
        }
    if batch_failure is not None:
        payload["batch_failure"] = batch_failure
    else:
        adapter_evidence = getattr(exc, "execution_evidence", None)
        if isinstance(adapter_evidence, dict):
            payload["adapter_execution_evidence"] = adapter_evidence
    atomic_publish_json(path, payload)


def record_batch_failure(
    workspace: Path,
    batch_id: str,
    candidates: list[dict[str, Any]],
    contract_hash: str,
    exc: Exception,
) -> dict[str, Any]:
    path = (
        workspace
        / "receipts"
        / "caption_batch_failures"
        / f"{batch_id}-{uuid.uuid4().hex}.json"
    )
    require_safe_output_path(path, workspace, "caption batch failure evidence")
    payload = {
        "schema_version": 1,
        "stage": STAGE,
        "status": "failed",
        "batch_id": batch_id,
        "batch_size": len(candidates),
        "ordered_clip_ids": [candidate["clip_id"] for candidate in candidates],
        "contract_hash": contract_hash,
        "error_type": type(exc).__name__,
        "error": str(exc),
        "observed_unix_time": time.time(),
        "requires_new_workspace": True,
    }
    adapter_evidence = getattr(exc, "execution_evidence", None)
    if isinstance(adapter_evidence, dict):
        payload["adapter_execution_evidence"] = adapter_evidence
    atomic_publish_json(path, payload)
    return {
        "role": path.relative_to(workspace).as_posix(),
        "size": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--upstream-manifest", type=Path, required=True)
    parser.add_argument("--upstream-gate", type=Path, required=True)
    parser.add_argument("--release-plan", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--release-id", required=True)
    parser.add_argument("--shard-id", required=True)
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--expected-clips", type=int, default=0)
    parser.add_argument("--caption-python", type=Path, required=True)
    parser.add_argument("--caption-tool", type=Path, required=True)
    parser.add_argument("--caption-tool-dependency", type=Path, action="append", default=[])
    parser.add_argument("--model-snapshot", type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path, required=True)
    parser.add_argument("--ffprobe", type=Path, required=True)
    parser.add_argument("--caption-timeout-seconds", type=int, default=1800)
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
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.caption_timeout_seconds <= 0:
        raise RuntimeError("caption timeout must be positive")
    bundle = load_pipeline_bundle(args.pipeline_contract, args.official_sources_lock)
    args.release_id = validate_identifier(args.release_id, "release_id")
    args.shard_id = validate_identifier(args.shard_id, "shard_id")
    args.worker_id = validate_identifier(args.worker_id, "worker_id")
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
    bind_workspace_identity(
        args.workspace,
        workspace_identity(bundle, args.release_id, args.shard_id, plan_identity),
    )
    for failure_name in ("caption_failures", "caption_batch_failures"):
        failure_root = args.workspace / "receipts" / failure_name
        require_safe_output_path(failure_root, args.workspace, "caption failure root")
        if failure_root.exists() and any(failure_root.rglob("*.json")):
            raise RuntimeError("prior caption failure evidence exists; use a fresh workspace")

    upstream = validate_upstream(
        candidates_path=args.candidates,
        upstream_manifest_path=args.upstream_manifest,
        upstream_gate_path=args.upstream_gate,
        release_plan_path=args.release_plan,
        workspace=args.workspace,
        release_id=args.release_id,
        shard_id=args.shard_id,
        expected_clips=args.expected_clips,
        bundle=bundle,
        plan_identity=plan_identity,
    )
    model_identity = model_snapshot_identity(
        args.model_snapshot,
        caption_lock=bundle["official_lock"]["caption"],
        official_lock_path=args.official_sources_lock,
    )
    tools_identity = tool_bundle_identity(
        args.caption_python, args.caption_tool, args.caption_tool_dependency
    )
    config = stage_config(
        bundle=bundle,
        model_identity=model_identity,
        tools_identity=tools_identity,
        media_binaries=media_binary_identity(args.ffmpeg, args.ffprobe),
    )
    config_sha256 = canonical_json_sha256(config)
    contract_hash = hashlib.sha256(
        "\0".join(
            (
                config_sha256,
                upstream["candidate_manifest_sha256"],
                upstream["upstream_manifest_sha256"],
                upstream["upstream_gate_sha256"],
                upstream["release_plan_sha256"],
            )
        ).encode("ascii")
    ).hexdigest()
    output_manifest = args.workspace / "manifests" / "caption_manifest.jsonl"
    audit_manifest = args.workspace / "manifests" / "caption_audit_manifest.jsonl"
    summary_path = args.workspace / "manifests" / "caption_summary.json"
    state_path = args.workspace / "state.sqlite3"
    for label, path in (
        ("caption manifest", output_manifest),
        ("caption audit manifest", audit_manifest),
        ("caption summary", summary_path),
        ("state database", state_path),
    ):
        require_safe_output_path(path, args.workspace, label)

    results: list[dict[str, Any]] = []
    failures = 0
    candidates = upstream["candidates"]
    receipt_presence = [
        receipt_paths(args.workspace, candidate["clip_id"])["receipt"].is_file()
        for candidate in candidates
    ]
    if any(receipt_presence) and not all(receipt_presence):
        raise RuntimeError("partial caption receipt set exists; use a fresh workspace")
    with StateStore(state_path) as store:
        claims: list[tuple[dict[str, Any], ItemKey, dict[str, Any], str]] = []
        for candidate in candidates:
            clip_id = candidate["clip_id"]
            key = ItemKey(
                bundle["pipeline_release"],
                args.release_id,
                args.shard_id,
                STAGE,
                clip_id,
                contract_hash,
            )
            receipt_role = receipt_paths(args.workspace, clip_id)["receipt"].relative_to(
                args.workspace
            ).as_posix()
            claims.append((candidate, key, store.claim(key, args.worker_id), receipt_role))

        if all(receipt_presence):
            try:
                for candidate, key, claim, receipt_role in claims:
                    if claim["outcome"] not in {"already_complete", "blocked"}:
                        raise RuntimeError("existing caption receipts have unbound new state")
                    if claim["outcome"] == "already_complete" and claim.get(
                        "receipt_path"
                    ) != receipt_role:
                        raise RuntimeError("completed state points to another caption receipt")
                    if claim["outcome"] == "blocked" and claim.get("status") != "running":
                        raise RuntimeError("existing caption receipt is bound to failed state")
                    receipt, _ = read_json_snapshot(
                        receipt_paths(args.workspace, candidate["clip_id"])["receipt"]
                    )
                    results.append(
                        validate_receipt(
                            receipt,
                            candidate=candidate,
                            media=upstream["media"][candidate["clip_id"]],
                            workspace=args.workspace,
                            config=config,
                            config_sha256=config_sha256,
                            contract_hash=contract_hash,
                            upstream=upstream,
                            bundle=bundle,
                            release_id=args.release_id,
                            shard_id=args.shard_id,
                        )
                    )
                    if claim["outcome"] == "blocked":
                        store.complete(key, claim["attempt_id"], receipt_role)
            except Exception as exc:
                failures = len(candidates)
                batch_id = deterministic_batch_id(contract_hash, candidates)
                batch_failure = record_batch_failure(
                    args.workspace, batch_id, candidates, contract_hash, exc
                )
                for candidate, key, claim, receipt_role in claims:
                    record_failure(
                        args.workspace,
                        candidate,
                        str(claim.get("attempt_id", "unclaimed")),
                        contract_hash,
                        exc,
                        batch_failure,
                    )
                    if claim["outcome"] == "already_complete":
                        store.invalidate_complete(
                            key,
                            claim.get("receipt_path"),
                            {"error_type": type(exc).__name__, "error": str(exc)},
                        )
                    elif claim["outcome"] != "blocked":
                        store.fail(
                            key,
                            claim["attempt_id"],
                            {"error_type": type(exc).__name__, "error": str(exc)},
                        )
                print(f"FAILED CAPTION BATCH: {type(exc).__name__}: {exc}", file=sys.stderr)
        else:
            invalid_claims = [
                claim for _, _, claim, _ in claims if claim["outcome"] != "claimed"
            ]
            try:
                if invalid_claims:
                    raise RuntimeError(
                        f"caption batch cannot atomically claim the full accepted subset: {invalid_claims}"
                    )
                results = run_batch(
                    args=args,
                    candidates=candidates,
                    config=config,
                    config_sha256=config_sha256,
                    contract_hash=contract_hash,
                    upstream=upstream,
                    bundle=bundle,
                )
                for _, key, claim, receipt_role in claims:
                    store.complete(key, claim["attempt_id"], receipt_role)
            except Exception as exc:
                failures = len(candidates)
                results = []
                batch_id = deterministic_batch_id(contract_hash, candidates)
                batch_failure = record_batch_failure(
                    args.workspace, batch_id, candidates, contract_hash, exc
                )
                for candidate, key, claim, _ in claims:
                    record_failure(
                        args.workspace,
                        candidate,
                        str(claim.get("attempt_id", "unclaimed")),
                        contract_hash,
                        exc,
                        batch_failure,
                    )
                    if claim["outcome"] == "claimed":
                        store.fail(
                            key,
                            claim["attempt_id"],
                            {"error_type": type(exc).__name__, "error": str(exc)},
                        )
                print(f"FAILED CAPTION BATCH: {type(exc).__name__}: {exc}", file=sys.stderr)

    summary = {
        "schema_version": 1,
        "pipeline_release": bundle["pipeline_release"],
        "release_id": args.release_id,
        "shard_id": args.shard_id,
        "selected_count": upstream["selected_count"],
        "accepted_input_count": upstream["expected_clips"],
        "rejected_upstream_count": upstream["rejected_count"],
        "caption_count": len(results),
        "empty_caption_count": 0,
        "failed_count": failures,
        "status": (
            "complete"
            if failures == 0 and len(results) == upstream["expected_clips"]
            else "partial_or_failed"
        ),
        "physical_contract": PHYSICAL_CONTRACT,
        "sampled_frame_indices": SAMPLED_FRAME_INDICES,
        "decode_contract": DECODE_CONTRACT,
        "generation_contract": GENERATION_CONTRACT,
        "batch_process_count": 1 if results else 0,
        "model_load_count_contract": 1,
        "dataset_view": dataset_view_seal(results) if results else None,
        "config_sha256": config_sha256,
        "contract_hash": contract_hash,
        "candidate_manifest_sha256": upstream["candidate_manifest_sha256"],
        "upstream_manifest_sha256": upstream["upstream_manifest_sha256"],
        "upstream_gate_sha256": upstream["upstream_gate_sha256"],
        "canonical_manifest_sha256": upstream["canonical_manifest_sha256"],
        "qa_manifest_sha256": upstream["qa_manifest_sha256"],
        "release_plan_sha256": upstream["release_plan_sha256"],
        "shard_manifest_sha256": plan_identity["shard_manifest_sha256"],
        "pipeline_contract_sha256": bundle["contract_sha256"],
        "official_sources_lock_sha256": bundle["official_lock_sha256"],
        "portable_manifest_has_absolute_paths": False,
    }
    if summary["status"] != "complete":
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
        return 1
    compact_manifest = [
        {"stem": receipt["clip_id"], "domain_label": "parallel"}
        for receipt in results
    ]
    if contains_absolute_machine_path(results) or contains_absolute_machine_path(
        compact_manifest
    ):
        raise RuntimeError("portable caption manifests contain an absolute machine path")
    write_jsonl(audit_manifest, results, allow_identical=True)
    write_jsonl(output_manifest, compact_manifest, allow_identical=True)
    summary["caption_manifest_sha256"] = sha256_file(output_manifest)
    summary["caption_audit_manifest_sha256"] = sha256_file(audit_manifest)
    atomic_publish_json(summary_path, summary, allow_identical=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
