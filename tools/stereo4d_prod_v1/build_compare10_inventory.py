#!/usr/bin/env python3
"""Build the immutable metadata inventory for the frozen fixed-10 cohort.

This command reads only the checked-in selection/contract/source lock and
writes a fresh metadata directory.  It never reads, copies, moves, uploads, or
deletes dataset payloads.  ``predicted_work_bytes`` is deliberately a disk
reservation: the complete profile cap is divided across the ten clips.  It is
not presented as an empirical output-size measurement.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from contract_utils import (
    assert_run_workspace,
    atomic_publish_json,
    atomic_publish_text,
    load_pipeline_bundle,
    read_json_snapshot,
    reject_existing_symlink_ancestry,
    resolve_release_profile,
    sha256_file,
    validate_identifier,
)


PROFILE_ID = "rectifier_compare10"
EXPECTED_PURPOSE = "fixed 10-source fresh-run rectifier equivalence cohort"
RESERVATION_BASIS = (
    "equal_share_of_frozen_profile_byte_cap_not_empirical_size_estimate"
)
EXPECTED_SELECTION_KEYS = {
    "schema_version",
    "purpose",
    "required_native_frames_per_eye",
    "required_native_fps",
    "required_shape",
    "primary_acceptance",
    "clips",
}
EXPECTED_CLIP_KEYS = {"clip_id", "video_id", "selection_class"}


def validate_selection(selection: dict[str, Any], expected_count: int) -> list[dict[str, str]]:
    if set(selection) != EXPECTED_SELECTION_KEYS:
        raise RuntimeError("fixed-10 selection has an unexpected top-level schema")
    if selection.get("schema_version") != 1 or selection.get("purpose") != EXPECTED_PURPOSE:
        raise RuntimeError("fixed-10 selection identity mismatch")
    if (
        selection.get("required_native_frames_per_eye") != 199
        or selection.get("required_native_fps") != 30
        or selection.get("required_shape") != [480, 832, 3]
    ):
        raise RuntimeError("fixed-10 native rectification contract mismatch")
    acceptance = selection.get("primary_acceptance")
    if not isinstance(acceptance, str) or "3980" not in acceptance or "i/30" not in acceptance:
        raise RuntimeError("fixed-10 primary acceptance statement mismatch")
    raw_clips = selection.get("clips")
    if not isinstance(raw_clips, list) or len(raw_clips) != expected_count:
        raise RuntimeError(
            f"fixed-10 selection must contain exactly {expected_count} clips"
        )

    clips: list[dict[str, str]] = []
    clip_ids: set[str] = set()
    video_ids: set[str] = set()
    for index, raw in enumerate(raw_clips, start=1):
        if not isinstance(raw, dict) or set(raw) != EXPECTED_CLIP_KEYS:
            raise RuntimeError(f"fixed-10 clip[{index}] has an unexpected schema")
        clip_id = validate_identifier(raw.get("clip_id"), f"clips[{index}].clip_id")
        video_id = validate_identifier(raw.get("video_id"), f"clips[{index}].video_id")
        selection_class = validate_identifier(
            raw.get("selection_class"), f"clips[{index}].selection_class"
        )
        if clip_id in clip_ids:
            raise RuntimeError(f"duplicate fixed-10 clip_id: {clip_id}")
        if video_id in video_ids:
            raise RuntimeError(
                "fixed-10 acceptance cohort must contain ten distinct source videos"
            )
        clip_ids.add(clip_id)
        video_ids.add(video_id)
        clips.append(
            {
                "clip_id": clip_id,
                "video_id": video_id,
                "selection_class": selection_class,
            }
        )
    return clips


def build_inventory_rows(
    clips: list[dict[str, str]], selection_sha256: str, reservation_bytes: int
) -> list[dict[str, Any]]:
    if reservation_bytes <= 0 or reservation_bytes < len(clips):
        raise RuntimeError("fixed-10 reservation byte cap is invalid")
    per_clip, remainder = divmod(reservation_bytes, len(clips))
    rows: list[dict[str, Any]] = []
    for index, clip in enumerate(clips, start=1):
        rows.append(
            {
                **clip,
                "selection_order": index,
                "fixed_selection_sha256": selection_sha256,
                "predicted_work_bytes": per_clip + (1 if index <= remainder else 0),
                "predicted_work_bytes_basis": RESERVATION_BASIS,
            }
        )
    if sum(int(row["predicted_work_bytes"]) for row in rows) != reservation_bytes:
        raise AssertionError("fixed-10 byte reservation was not conserved")
    return rows


def require_fresh_output_directory(path: Path) -> Path:
    if path.exists() or path.is_symlink():
        raise RuntimeError(f"output directory must be new and immutable: {path}")
    reject_existing_symlink_ancestry(path.parent, "fixed-10 inventory output parent")
    path.mkdir(parents=True, exist_ok=False)
    return path


def main() -> int:
    module_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--selection",
        type=Path,
        default=module_root / "config" / "rectifier_compare10_selection.json",
    )
    parser.add_argument(
        "--pipeline-contract",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--official-sources-lock",
        type=Path,
        default=module_root / "config" / "official_sources.lock.json",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    bundle = load_pipeline_bundle(args.pipeline_contract, args.official_sources_lock)
    profile = resolve_release_profile(bundle["contract"], PROFILE_ID)
    if not (
        profile["target_accepted_clips"]
        == profile["minimum_accepted_clips"]
        == profile["maximum_accepted_clips"]
        == 10
    ):
        raise RuntimeError("rectifier_compare10 profile is no longer an exact-10 contract")

    selection, selection_sha256 = read_json_snapshot(args.selection)
    selection_size = args.selection.stat().st_size
    if sha256_file(args.selection) != selection_sha256:
        raise RuntimeError("fixed-10 selection changed during inventory preparation")
    clips = validate_selection(selection, profile["target_accepted_clips"])
    if selection_sha256 != profile["fixed_selection_sha256"]:
        raise RuntimeError("fixed-10 selection hash differs from the frozen profile")
    observed_pairs = [(clip["clip_id"], clip["video_id"]) for clip in clips]
    expected_pairs = list(
        zip(
            profile["fixed_selection_clip_ids"],
            profile["fixed_selection_video_ids"],
            strict=True,
        )
    )
    if observed_pairs != expected_pairs:
        raise RuntimeError("fixed-10 selection membership/order differs from the frozen profile")
    rows = build_inventory_rows(
        clips, selection_sha256, profile["max_predicted_work_bytes"]
    )
    inventory_text = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    )

    output_dir = require_fresh_output_directory(
        assert_run_workspace(args.output_dir, bundle["protected_roots"])
    )
    inventory_path = output_dir / "candidate_inventory.jsonl"
    receipt_path = output_dir / "inventory_receipt.json"
    atomic_publish_text(inventory_path, inventory_text)
    inventory_sha256 = sha256_file(inventory_path)
    receipt = {
        "schema_version": 1,
        "stage": "fixed10_candidate_inventory",
        "status": "planned",
        "pipeline_release": bundle["pipeline_release"],
        "acceptance_profile": PROFILE_ID,
        "selected_clip_count": len(rows),
        "selected_source_count": len({row["video_id"] for row in rows}),
        "ordered_clip_ids": [row["clip_id"] for row in rows],
        "fixed_selection": {
            "role": "fixed_selection_input",
            "size": selection_size,
            "sha256": selection_sha256,
        },
        "candidate_inventory": {
            "role": inventory_path.name,
            "size": inventory_path.stat().st_size,
            "sha256": inventory_sha256,
        },
        "pipeline_contract_sha256": bundle["contract_sha256"],
        "official_sources_lock_sha256": bundle["official_lock_sha256"],
        "reservation": {
            "basis": RESERVATION_BASIS,
            "total_bytes": sum(int(row["predicted_work_bytes"]) for row in rows),
            "profile_cap_bytes": profile["max_predicted_work_bytes"],
            "is_empirical_measurement": False,
        },
        "payload_operations": [],
        "publish_mode": "disabled",
        "cleanup_mode": "disabled",
        "planner_script_sha256": sha256_file(Path(__file__)),
    }
    atomic_publish_json(receipt_path, receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
