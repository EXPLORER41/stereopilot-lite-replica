#!/usr/bin/env python3
"""Build an immutable, source-aware release and execution-shard plan.

This command writes metadata only.  It never copies, moves, uploads, or deletes
dataset payloads.  A whole ``video_id`` is selected and assigned as one unit so
that a source video cannot cross release or shard boundaries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

from contract_utils import (
    assert_run_workspace,
    atomic_publish_text,
    load_pipeline_bundle,
    read_json_snapshot,
    read_jsonl_snapshot,
    resolve_release_profile,
    sha256_file,
    validate_identifier,
    validate_release_plan,
)


CHUNK_SIZE = 8 * 1024**2


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def atomic_write_text(path: Path, text: str) -> None:
    atomic_publish_text(path, text)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    atomic_write_text(
        path,
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
        ),
    )


def load_prior_release_scope(
    plan_paths: list[Path],
    *,
    bundle: dict[str, Any],
    current_release_id: str,
) -> tuple[set[str], set[str], list[dict[str, Any]]]:
    """Verify immutable prior plans and return their occupied source scope."""

    occupied_clips: set[str] = set()
    occupied_sources: set[str] = set()
    identities: list[dict[str, Any]] = []
    seen_paths: set[Path] = set()
    seen_release_ids: set[str] = set()
    for index, raw_path in enumerate(plan_paths):
        if raw_path.is_symlink():
            raise RuntimeError("prior release plan may not be a symlink")
        path = raw_path.resolve(strict=True)
        if path in seen_paths:
            raise RuntimeError("prior release plan was supplied more than once")
        seen_paths.add(path)
        plan, plan_sha256 = read_json_snapshot(path)
        prior_release_id = validate_identifier(
            plan.get("release_id"), f"prior_release_plan[{index}].release_id"
        )
        if prior_release_id == current_release_id or prior_release_id in seen_release_ids:
            raise RuntimeError("prior release IDs must be unique and differ from the new release")
        seen_release_ids.add(prior_release_id)
        shards = plan.get("shards")
        if not isinstance(shards, list) or not shards:
            raise RuntimeError("prior release plan has no shards")
        first = shards[0]
        first_shard_id = validate_identifier(
            first.get("shard_id"), "prior_release_plan.first_shard_id"
        )
        first_role = PurePosixPath(str(first.get("manifest", "")))
        if first_role.is_absolute() or ".." in first_role.parts:
            raise RuntimeError("prior release plan has an unsafe shard role")
        first_manifest = path.parent / Path(*first_role.parts)
        validate_release_plan(
            path,
            first_manifest,
            bundle["pipeline_release"],
            prior_release_id,
            first_shard_id,
            bundle["contract_sha256"],
            bundle["official_lock_sha256"],
            bundle["contract"],
        )
        release_clips: set[str] = set()
        release_sources: set[str] = set()
        for shard in shards:
            role = PurePosixPath(str(shard["manifest"]))
            manifest = path.parent / Path(*role.parts)
            rows, _ = read_jsonl_snapshot(manifest)
            for row in rows:
                clip_id = validate_identifier(row.get("clip_id"), "prior.clip_id")
                video_id = validate_identifier(row.get("video_id"), "prior.video_id")
                if clip_id in release_clips:
                    raise RuntimeError("prior release contains a duplicate clip_id")
                release_clips.add(clip_id)
                release_sources.add(video_id)
        if occupied_clips & release_clips or occupied_sources & release_sources:
            raise RuntimeError("prior releases overlap each other by clip_id or video_id")
        occupied_clips.update(release_clips)
        occupied_sources.update(release_sources)
        identities.append(
            {
                "role": f"prior_release_plan_{index + 1:04d}",
                "release_id": prior_release_id,
                "acceptance_profile": plan.get("acceptance_profile", "production"),
                "size": path.stat().st_size,
                "sha256": plan_sha256,
                "selected_clip_count": len(release_clips),
                "selected_source_count": len(release_sources),
            }
        )
    return occupied_clips, occupied_sources, identities


def stable_group_key(seed: str, video_id: str) -> tuple[str, str]:
    digest = hashlib.sha256(f"{seed}\0{video_id}".encode("utf-8")).hexdigest()
    return digest, video_id


def validate_inventory(
    rows: list[dict[str, Any]], predicted_field: str, default_predicted_bytes: int
) -> list[dict[str, Any]]:
    if not rows:
        raise RuntimeError("inventory is empty")
    clip_ids: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for index, original in enumerate(rows, start=1):
        row = dict(original)
        clip_id = validate_identifier(row.get("clip_id"), f"row[{index}].clip_id")
        video_id = validate_identifier(row.get("video_id"), f"row[{index}].video_id")
        if clip_id in clip_ids:
            raise RuntimeError(f"duplicate clip_id: {clip_id}")
        clip_ids.add(clip_id)
        predicted = row.get(predicted_field, default_predicted_bytes)
        if isinstance(predicted, bool) or not isinstance(predicted, int) or predicted <= 0:
            raise RuntimeError(
                f"{clip_id} requires a positive integer {predicted_field}; got {predicted!r}"
            )
        row["predicted_work_bytes"] = predicted
        normalized.append(row)
    return normalized


def group_inventory(
    rows: list[dict[str, Any]], seed: str, *, preserve_input_order: bool = False
) -> list[tuple[str, list[dict[str, Any]]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["video_id"], []).append(row)
    if preserve_input_order:
        ordered_video_ids = list(grouped)
    else:
        ordered_video_ids = sorted(grouped, key=lambda item: stable_group_key(seed, item))
    return [
        (video_id, sorted(grouped[video_id], key=lambda row: row["clip_id"]))
        for video_id in ordered_video_ids
    ]


def validate_fixed10_inventory(
    rows: list[dict[str, Any]], profile: dict[str, Any]
) -> None:
    expected_count = profile["target_accepted_clips"]
    if len(rows) != expected_count:
        raise RuntimeError("rectifier_compare10 inventory must contain exactly ten rows")
    observed_pairs: list[tuple[str, str]] = []
    for index, row in enumerate(rows, start=1):
        if row.get("selection_order") != index:
            raise RuntimeError("rectifier_compare10 inventory order is not frozen")
        if row.get("fixed_selection_sha256") != profile["fixed_selection_sha256"]:
            raise RuntimeError("rectifier_compare10 inventory selection hash mismatch")
        if row.get("predicted_work_bytes_basis") != (
            "equal_share_of_frozen_profile_byte_cap_not_empirical_size_estimate"
        ):
            raise RuntimeError("rectifier_compare10 inventory reservation basis mismatch")
        observed_pairs.append((row["clip_id"], row["video_id"]))
    expected_pairs = list(
        zip(
            profile["fixed_selection_clip_ids"],
            profile["fixed_selection_video_ids"],
            strict=True,
        )
    )
    if observed_pairs != expected_pairs:
        raise RuntimeError("rectifier_compare10 inventory is not the frozen fixed cohort")
    if sum(int(row["predicted_work_bytes"]) for row in rows) != profile[
        "max_predicted_work_bytes"
    ]:
        raise RuntimeError("rectifier_compare10 inventory must reserve the complete byte cap")


@dataclass(frozen=True)
class SelectionNode:
    count: int
    video_id: str | None
    previous: "SelectionNode | None"


def select_release_groups(
    groups: list[tuple[str, list[dict[str, Any]]]],
    target: int,
    minimum: int,
    maximum: int,
) -> list[tuple[str, list[dict[str, Any]]]]:
    if not (0 < minimum <= target <= maximum):
        raise RuntimeError(
            f"invalid release window: minimum={minimum}, target={target}, maximum={maximum}"
        )
    if sum(len(rows) for _, rows in groups) < minimum:
        raise RuntimeError("inventory cannot reach the minimum release size")

    root = SelectionNode(count=0, video_id=None, previous=None)
    reachable: dict[int, SelectionNode] = {0: root}
    group_map = dict(groups)
    for video_id, rows in groups:
        size = len(rows)
        if size > maximum:
            raise RuntimeError(
                f"source {video_id} has {size} clips and cannot fit without splitting"
            )
        additions: dict[int, SelectionNode] = {}
        for old_count, old_node in list(reachable.items()):
            new_count = old_count + size
            if new_count <= maximum and new_count not in reachable and new_count not in additions:
                additions[new_count] = SelectionNode(
                    count=new_count, video_id=video_id, previous=old_node
                )
        reachable.update(additions)

    valid_counts = [count for count in reachable if minimum <= count <= maximum]
    if not valid_counts:
        raise RuntimeError(
            "no whole-video_id selection fits the requested release-size window"
        )
    selected_count = min(valid_counts, key=lambda count: (abs(count - target), -count))
    selected_video_ids: set[str] = set()
    node = reachable[selected_count]
    while node.video_id is not None:
        selected_video_ids.add(node.video_id)
        if node.previous is None:
            raise AssertionError("broken selection backpointer")
        node = node.previous

    return [group for group in groups if group[0] in selected_video_ids]


def fits_limit(value: int, limit: int) -> bool:
    return limit <= 0 or value <= limit


def build_shards(
    groups: list[tuple[str, list[dict[str, Any]]]],
    max_clips: int,
    max_sources: int,
    max_predicted_work_bytes: int,
) -> list[list[tuple[str, list[dict[str, Any]]]]]:
    shards: list[list[tuple[str, list[dict[str, Any]]]]] = []
    current: list[tuple[str, list[dict[str, Any]]]] = []
    current_clips = 0
    current_bytes = 0

    def flush() -> None:
        nonlocal current, current_clips, current_bytes
        if current:
            shards.append(current)
        current = []
        current_clips = 0
        current_bytes = 0

    for video_id, rows in groups:
        group_clips = len(rows)
        group_bytes = sum(int(row["predicted_work_bytes"]) for row in rows)
        if not fits_limit(group_clips, max_clips):
            raise RuntimeError(
                f"source {video_id} has {group_clips} clips, above max_clips={max_clips}"
            )
        if not fits_limit(1, max_sources):
            raise RuntimeError("max_sources must be positive or zero to disable")
        if not fits_limit(group_bytes, max_predicted_work_bytes):
            raise RuntimeError(
                f"source {video_id} predicts {group_bytes} bytes, above shard byte cap"
            )

        proposed_clips = current_clips + group_clips
        proposed_sources = len(current) + 1
        proposed_bytes = current_bytes + group_bytes
        if current and not (
            fits_limit(proposed_clips, max_clips)
            and fits_limit(proposed_sources, max_sources)
            and fits_limit(proposed_bytes, max_predicted_work_bytes)
        ):
            flush()

        current.append((video_id, rows))
        current_clips += group_clips
        current_bytes += group_bytes
    flush()
    return shards


def require_new_output_directory(path: Path) -> None:
    if path.exists():
        raise RuntimeError(
            f"output directory already exists; release plans are immutable: {path}"
        )
    path.mkdir(parents=True, exist_ok=False)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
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
    parser.add_argument("--release-id", required=True)
    parser.add_argument(
        "--prior-release-plan",
        type=Path,
        action="append",
        default=[],
        help="verified immutable prior plan whose clip/source scope must be excluded",
    )
    parser.add_argument(
        "--acceptance-profile",
        default="production",
        help="frozen contract profile: production or a named acceptance profile",
    )
    parser.add_argument("--seed", required=True)
    parser.add_argument("--target-clips", type=int)
    parser.add_argument("--minimum-clips", type=int)
    parser.add_argument("--maximum-clips", type=int)
    parser.add_argument("--max-clips-per-shard", type=int)
    parser.add_argument("--max-sources-per-shard", type=int)
    parser.add_argument("--max-predicted-work-bytes-per-shard", type=int)
    parser.add_argument("--predicted-work-bytes-field", default="predicted_work_bytes")
    parser.add_argument("--default-predicted-work-bytes", type=int, default=0)
    args = parser.parse_args()

    bundle = load_pipeline_bundle(args.pipeline_contract, args.official_sources_lock)
    args.pipeline_release = bundle["pipeline_release"]
    args.release_id = validate_identifier(args.release_id, "release_id")
    args.output_dir = assert_run_workspace(args.output_dir, bundle["protected_roots"])
    profile = resolve_release_profile(bundle["contract"], args.acceptance_profile)
    release_fields = {
        "target_clips": "target_accepted_clips",
        "minimum_clips": "minimum_accepted_clips",
        "maximum_clips": "maximum_accepted_clips",
    }
    for argument, contract_field in release_fields.items():
        expected = profile[contract_field]
        supplied = getattr(args, argument)
        if supplied is not None and supplied != expected:
            raise RuntimeError(
                f"{argument}={supplied} differs from frozen contract value {expected}"
            )
        setattr(args, argument, expected)
    shard_contract = profile
    shard_fields = {
        "max_clips_per_shard": "max_clips",
        "max_sources_per_shard": "max_sources",
        "max_predicted_work_bytes_per_shard": "max_predicted_work_bytes",
    }
    for argument, contract_field in shard_fields.items():
        cap = shard_contract[contract_field]
        supplied = getattr(args, argument)
        resolved = cap if supplied is None else supplied
        if isinstance(resolved, bool) or not isinstance(resolved, int) or not (0 < resolved <= cap):
            raise RuntimeError(
                f"{argument} must be a positive integer no greater than contract cap {cap}"
            )
        setattr(args, argument, resolved)

    if not args.inventory.is_file():
        raise RuntimeError(f"inventory does not exist: {args.inventory}")
    inventory_rows, inventory_sha256 = read_jsonl_snapshot(args.inventory)
    rows = validate_inventory(
        inventory_rows,
        args.predicted_work_bytes_field,
        args.default_predicted_work_bytes,
    )
    preserve_inventory_order = profile["profile_id"] == "rectifier_compare10"
    if preserve_inventory_order:
        validate_fixed10_inventory(rows, profile)
    inventory_clip_count = len(rows)
    inventory_source_count = len({row["video_id"] for row in rows})
    prior_clip_ids, prior_video_ids, prior_plan_identities = load_prior_release_scope(
        args.prior_release_plan,
        bundle=bundle,
        current_release_id=args.release_id,
    )
    overlapping_clip_count = sum(row["clip_id"] in prior_clip_ids for row in rows)
    overlapping_source_clip_count = sum(row["video_id"] in prior_video_ids for row in rows)
    rows = [
        row
        for row in rows
        if row["clip_id"] not in prior_clip_ids and row["video_id"] not in prior_video_ids
    ]
    if not rows:
        raise RuntimeError("no inventory rows remain after excluding prior releases")
    post_prior_clip_count = len(rows)
    groups = group_inventory(rows, args.seed, preserve_input_order=preserve_inventory_order)
    eligible_groups: list[tuple[str, list[dict[str, Any]]]] = []
    ineligible_sources: list[dict[str, Any]] = []
    for video_id, source_rows in groups:
        source_clips = len(source_rows)
        source_bytes = sum(int(row["predicted_work_bytes"]) for row in source_rows)
        reasons: list[str] = []
        if source_clips > args.max_clips_per_shard:
            reasons.append("source_clip_count_exceeds_shard_cap")
        if source_bytes > args.max_predicted_work_bytes_per_shard:
            reasons.append("source_predicted_bytes_exceed_shard_cap")
        if reasons:
            ineligible_sources.append(
                {
                    "video_id": video_id,
                    "clip_count": source_clips,
                    "predicted_work_bytes": source_bytes,
                    "reasons": reasons,
                }
            )
        else:
            eligible_groups.append((video_id, source_rows))
    selected_groups = select_release_groups(
        eligible_groups, args.target_clips, args.minimum_clips, args.maximum_clips
    )
    shards = build_shards(
        selected_groups,
        args.max_clips_per_shard,
        args.max_sources_per_shard,
        args.max_predicted_work_bytes_per_shard,
    )

    require_new_output_directory(args.output_dir)
    shard_root = args.output_dir / "shards"
    shard_root.mkdir()

    selected_rows: list[dict[str, Any]] = []
    shard_records: list[dict[str, Any]] = []
    ordinal = 0
    for shard_index, shard in enumerate(shards, start=1):
        shard_id = f"shard-{shard_index:04d}"
        shard_rows: list[dict[str, Any]] = []
        for source_order, (video_id, source_rows) in enumerate(shard, start=1):
            for row in source_rows:
                ordinal += 1
                planned = dict(row)
                planned.update(
                    {
                        "pipeline_release": args.pipeline_release,
                        "release_id": args.release_id,
                        "shard_id": shard_id,
                        "release_order": ordinal,
                        "source_order_in_shard": source_order,
                    }
                )
                shard_rows.append(planned)
                selected_rows.append(planned)
        shard_path = shard_root / f"{shard_id}.jsonl"
        write_jsonl(shard_path, shard_rows)
        shard_records.append(
            {
                "shard_id": shard_id,
                "manifest": shard_path.relative_to(args.output_dir).as_posix(),
                "manifest_sha256": sha256_file(shard_path),
                "clip_count": len(shard_rows),
                "source_count": len(shard),
                "video_ids": [video_id for video_id, _ in shard],
                "predicted_work_bytes": sum(
                    int(row["predicted_work_bytes"]) for row in shard_rows
                ),
            }
        )

    release_inventory_path = args.output_dir / "release_inventory.jsonl"
    write_jsonl(release_inventory_path, selected_rows)
    prior_source_ledger_path = args.output_dir / "prior_source_ledger.json"
    prior_source_ledger = {
        "schema_version": 1,
        "pipeline_release": args.pipeline_release,
        "current_release_id": args.release_id,
        "prior_release_plans": prior_plan_identities,
        "clip_ids": sorted(prior_clip_ids),
        "video_ids": sorted(prior_video_ids),
        "clip_count": len(prior_clip_ids),
        "source_count": len(prior_video_ids),
    }
    atomic_write_text(
        prior_source_ledger_path,
        json.dumps(prior_source_ledger, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
    )
    selected_video_ids = {row["video_id"] for row in selected_rows}
    plan = {
        "schema_version": 1,
        "pipeline_release": args.pipeline_release,
        "pipeline_contract_sha256": bundle["contract_sha256"],
        "official_sources_lock_sha256": bundle["official_lock_sha256"],
        "planner_script_sha256": sha256_file(Path(__file__)),
        "release_id": args.release_id,
        "acceptance_profile": profile["profile_id"],
        "selection_seed": args.seed,
        "inventory_order_policy": (
            "fixed_selection_order" if preserve_inventory_order else "seeded_sha256_video_id"
        ),
        "fixed_selection_sha256": (
            profile["fixed_selection_sha256"] if preserve_inventory_order else None
        ),
        "source_group_key": "video_id",
        "input_inventory_role": "candidate_inventory",
        "input_inventory_sha256": inventory_sha256,
        "input_clip_count": inventory_clip_count,
        "input_source_count": inventory_source_count,
        "prior_release_plans": prior_plan_identities,
        "prior_release_plan_count": len(prior_plan_identities),
        "prior_source_ledger": prior_source_ledger_path.name,
        "prior_source_ledger_sha256": sha256_file(prior_source_ledger_path),
        "excluded_prior_clip_id_count": overlapping_clip_count,
        "excluded_prior_source_clip_count": overlapping_source_clip_count,
        "excluded_prior_total_clip_count": inventory_clip_count - post_prior_clip_count,
        "post_prior_clip_count": post_prior_clip_count,
        "post_prior_source_count": len(groups),
        "eligible_clip_count": sum(len(group_rows) for _, group_rows in eligible_groups),
        "eligible_source_count": len(eligible_groups),
        "ineligible_clip_count": sum(item["clip_count"] for item in ineligible_sources),
        "ineligible_source_count": len(ineligible_sources),
        "ineligible_sources": ineligible_sources,
        "target_clips": args.target_clips,
        "minimum_clips": args.minimum_clips,
        "maximum_clips": args.maximum_clips,
        "selected_clip_count": len(selected_rows),
        "selected_source_count": len(selected_video_ids),
        "omitted_clip_count": inventory_clip_count - len(selected_rows),
        "release_inventory": release_inventory_path.name,
        "release_inventory_sha256": sha256_file(release_inventory_path),
        "shard_policy": {
            "max_clips": args.max_clips_per_shard,
            "max_sources": args.max_sources_per_shard,
            "max_predicted_work_bytes": args.max_predicted_work_bytes_per_shard,
        },
        "shard_count": len(shard_records),
        "shards": shard_records,
        "payload_operations": [],
        "publish_mode": "disabled",
        "cleanup_mode": "disabled",
        "status": "planned",
    }
    atomic_write_text(
        args.output_dir / "release_plan.json",
        json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    print(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
