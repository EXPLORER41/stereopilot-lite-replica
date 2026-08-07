#!/usr/bin/env python3
"""Build or independently verify the immutable fixed-10 Phase-B code bundle.

The builder copies a deliberately enumerated runtime closure and the six
freshly generated fixed-10 metadata files into a new directory.  It performs
no payload access, network operation, process launch, move, deletion, or
overwrite.  The same file is included in the bundle as its remote verifier.

``bundle_manifest.json`` is intentionally non-self-referential: its ``files``
array covers every payload file but excludes the manifest itself.  Verification
requires the live file set to equal that array plus the manifest, then checks
all byte identities and the fixed-10 semantic bindings.  A site contract and
its expected SHA256 are always supplied explicitly; archive authentication
additionally pins the externally recorded manifest and tree SHA256 values.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
from typing import Any

from contract_utils import (
    is_within,
    load_pipeline_bundle,
    read_json_snapshot,
    read_jsonl_snapshot,
    read_stable_bytes,
    reject_existing_symlink_ancestry,
    resolve_release_profile,
    validate_release_plan,
)


MANIFEST_NAME = "bundle_manifest.json"
MANIFEST_KIND = "stereo4d_prod_v1_fixed10_phaseb_bundle"
TREE_HASH_ALGORITHM = "sha256(path_utf8_nul_size_ascii_nul_sha256_ascii_lf)_v1"
EXPECTED_LOCK_SHA256 = (
    "046b21116e8e56f55fb9facf0e177a2abe703a7d7c5be1457951f586410c321d"
)
EXPECTED_SELECTION_SHA256 = (
    "2433f62072b9c443f13056adf5c814df648c4c935e1eb94e1d3373ff41e3bfd6"
)
EXPECTED_SNAPSHOT_MANIFEST_SHA256 = (
    "80f9a009fe8c30b059596c97eef8d049a85b2873b1650064e00c757651947d51"
)
EXPECTED_RELEASE_ID = "fixed10-downstream-20260806-r1"
EXPECTED_PROFILE = "rectifier_compare10"
EXPECTED_SHARD_ID = "shard-0001"
EXPECTED_SELECTION_SEED = "rectifier-compare10-frozen-v1"
EXPECTED_CLIP_COUNT = 10
EXPECTED_SELECTION_SIZE = 1375
EXPECTED_RESERVATION_BYTES = 8 * 1024**3
EXPECTED_RESERVATION_BASIS = (
    "equal_share_of_frozen_profile_byte_cap_not_empirical_size_estimate"
)

# These 18 scripts are the audited Phase-B fixed-10 execution closure.  The
# prior rectifier comparator/runner and the completed Phase-A snapshot probe
# are deliberately absent.  This builder/verifier is added separately below.
RUNTIME_PATHS = (
    "build_compare10_inventory.py",
    "build_rectification_manifest.py",
    "build_release_plan.py",
    "cache_dual_81f.py",
    "canonicalize_81f.py",
    "caption_81f.py",
    "caption_snapshot_identity.py",
    "check_cache_gate_81f.py",
    "check_canonical_gate.py",
    "check_caption_gate_81f.py",
    "check_qa_review_gate_81f.py",
    "compare_canonical_outputs.py",
    "contract_utils.py",
    "downstream_evidence.py",
    "review_qa_81f.py",
    "sharecaptioner_direct_batch_adapter.py",
    "state_store.py",
    "strict_stereo_qa_81f.py",
)
PIPELINE_CONTRACT_ROLE = "config/pipeline_contract.toml"
STATIC_CONFIG_PATHS = (
    "config/cache_dataset_stereo4d_832_81f.template.toml",
    "config/cache_train_stereo4d_dual_832_ga16_adamw.template.toml",
    "config/official_sources.lock.json",
    "config/rectifier_compare10_selection.json",
    "config/sharecaptioner.snapshot.manifest.json",
)
CONFIG_PATHS = (*STATIC_CONFIG_PATHS, PIPELINE_CONTRACT_ROLE)
METADATA_PATHS = (
    "inventory/candidate_inventory.jsonl",
    "inventory/inventory_receipt.json",
    "plan/prior_source_ledger.json",
    "plan/release_inventory.jsonl",
    "plan/release_plan.json",
    "plan/shards/shard-0001.jsonl",
)
SELF_PATH = "build_phaseb_bundle.py"
PAYLOAD_PATHS = tuple(
    sorted((*RUNTIME_PATHS, *CONFIG_PATHS, SELF_PATH, *METADATA_PATHS))
)

EXPECTED_MANIFEST_KEYS = {
    "schema_version",
    "kind",
    "manifest_scope",
    "tree_hash_algorithm",
    "file_count",
    "total_bytes",
    "tree_sha256",
    "files",
    "semantic_bindings",
}
EXPECTED_FILE_KEYS = {"path", "size", "sha256"}


def _safe_relative_path(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value or "\0" in value:
        raise RuntimeError(f"unsafe {label}: {value!r}")
    parsed = PurePosixPath(value)
    if parsed.is_absolute() or value != parsed.as_posix() or ".." in parsed.parts:
        raise RuntimeError(f"unsafe {label}: {value!r}")
    if any(part in {"", ".", ".."} for part in parsed.parts):
        raise RuntimeError(f"unsafe {label}: {value!r}")
    return value


def _join_relative(root: Path, role: str, label: str) -> Path:
    safe = _safe_relative_path(role, label)
    path = root.joinpath(*PurePosixPath(safe).parts)
    if not is_within(path, root):
        raise RuntimeError(f"{label} escapes its root")
    return path


def _require_regular_source(path: Path, root: Path, label: str) -> Path:
    reject_existing_symlink_ancestry(path, label)
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"{label} must be a regular non-symlink file: {path}")
    if not is_within(path, root):
        raise RuntimeError(f"{label} escapes source root: {path}")
    return path


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _entry(path: str, payload: bytes) -> dict[str, Any]:
    return {"path": path, "size": len(payload), "sha256": _sha256_bytes(payload)}


def _tree_sha256(entries: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for item in entries:
        digest.update(str(item["path"]).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(item["size"]).encode("ascii"))
        digest.update(b"\0")
        digest.update(str(item["sha256"]).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _load_json_object(path: Path, label: str) -> tuple[dict[str, Any], str]:
    try:
        return read_json_snapshot(path)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"invalid {label}: {path}") from exc


def _load_jsonl_objects(path: Path, label: str) -> tuple[list[dict[str, Any]], str]:
    try:
        return read_jsonl_snapshot(path)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"invalid {label}: {path}") from exc


def _require_hash(actual: str, expected: Any, label: str) -> None:
    if actual != expected:
        raise RuntimeError(f"{label} hash mismatch")


def _expected_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(
        char not in "0123456789abcdef" for char in value
    ):
        raise RuntimeError(f"{label} must be exactly 64 lowercase hexadecimal characters")
    return value


def _validate_snapshot_binding(bundle_root: Path, lock: dict[str, Any]) -> str:
    caption = lock.get("caption")
    if not isinstance(caption, dict):
        raise RuntimeError("official lock caption section is missing")
    approval = caption.get("snapshot_approval")
    if not isinstance(approval, dict) or approval.get("status") != "owner_approved":
        raise RuntimeError("caption snapshot is not owner-approved")
    role = _safe_relative_path(approval.get("manifest_role"), "snapshot manifest role")
    snapshot_path = _join_relative(bundle_root / "config", role, "snapshot manifest role")
    _require_regular_source(snapshot_path, bundle_root, "snapshot manifest")
    snapshot, snapshot_sha256 = _load_json_object(snapshot_path, "snapshot manifest")
    _require_hash(
        snapshot_sha256,
        approval.get("manifest_sha256"),
        "caption snapshot manifest",
    )
    if snapshot_sha256 != EXPECTED_SNAPSHOT_MANIFEST_SHA256:
        raise RuntimeError("caption snapshot manifest is not the approved r2 identity")
    for field in (
        "tree_sha256",
        "file_count",
        "symlink_file_count",
        "total_bytes",
        "symlink_policy",
    ):
        if snapshot.get(field) != approval.get(field):
            raise RuntimeError(f"caption snapshot {field} differs from official lock")
    if (
        snapshot.get("kind") != "sharecaptioner_snapshot_identity"
        or snapshot.get("model_id") != caption.get("model_id")
        or snapshot.get("revision") != caption.get("model_revision")
    ):
        raise RuntimeError("caption snapshot model identity differs from official lock")
    return snapshot_sha256


def _validate_fixed10_semantics(
    bundle_root: Path, expected_pipeline_contract_sha256: str
) -> dict[str, Any]:
    expected_pipeline_contract_sha256 = _expected_sha256(
        expected_pipeline_contract_sha256, "expected pipeline-contract SHA256"
    )
    contract_path = bundle_root / "config" / "pipeline_contract.toml"
    lock_path = bundle_root / "config" / "official_sources.lock.json"
    bundle = load_pipeline_bundle(contract_path, lock_path)
    if bundle["contract_sha256"] != expected_pipeline_contract_sha256:
        raise RuntimeError("bundle pipeline contract differs from the external trust anchor")
    if bundle["official_lock_sha256"] != EXPECTED_LOCK_SHA256:
        raise RuntimeError("bundle does not contain the promoted Phase-B official lock")
    snapshot_sha256 = _validate_snapshot_binding(bundle_root, bundle["official_lock"])
    profile = resolve_release_profile(bundle["contract"], EXPECTED_PROFILE)
    if not (
        profile["target_accepted_clips"]
        == profile["minimum_accepted_clips"]
        == profile["maximum_accepted_clips"]
        == EXPECTED_CLIP_COUNT
    ):
        raise RuntimeError("fixed-10 profile is not an exact ten-clip contract")

    inventory_path = bundle_root / "inventory" / "candidate_inventory.jsonl"
    receipt_path = bundle_root / "inventory" / "inventory_receipt.json"
    release_inventory_path = bundle_root / "plan" / "release_inventory.jsonl"
    ledger_path = bundle_root / "plan" / "prior_source_ledger.json"
    plan_path = bundle_root / "plan" / "release_plan.json"
    shard_path = bundle_root / "plan" / "shards" / "shard-0001.jsonl"
    inventory_rows, inventory_sha256 = _load_jsonl_objects(
        inventory_path, "candidate inventory"
    )
    receipt, _ = _load_json_object(receipt_path, "inventory receipt")
    release_rows, release_inventory_sha256 = _load_jsonl_objects(
        release_inventory_path, "release inventory"
    )
    ledger, ledger_sha256 = _load_json_object(ledger_path, "prior-source ledger")
    plan, plan_sha256 = _load_json_object(plan_path, "release plan")
    shard_rows, shard_sha256 = _load_jsonl_objects(shard_path, "shard manifest")

    if len(inventory_rows) != EXPECTED_CLIP_COUNT:
        raise RuntimeError("candidate inventory is not exactly ten clips")
    expected_pairs = list(
        zip(
            profile["fixed_selection_clip_ids"],
            profile["fixed_selection_video_ids"],
            strict=True,
        )
    )
    inventory_pairs = [(row.get("clip_id"), row.get("video_id")) for row in inventory_rows]
    if inventory_pairs != expected_pairs:
        raise RuntimeError("candidate inventory differs from the frozen fixed-10 order")
    if [row.get("selection_order") for row in inventory_rows] != list(
        range(1, EXPECTED_CLIP_COUNT + 1)
    ):
        raise RuntimeError("candidate inventory selection order is not contiguous")

    if not (
        receipt.get("schema_version") == 1
        and receipt.get("stage") == "fixed10_candidate_inventory"
        and receipt.get("status") == "planned"
        and receipt.get("acceptance_profile") == EXPECTED_PROFILE
        and receipt.get("selected_clip_count") == EXPECTED_CLIP_COUNT
        and receipt.get("selected_source_count") == EXPECTED_CLIP_COUNT
        and receipt.get("ordered_clip_ids") == [pair[0] for pair in expected_pairs]
        and receipt.get("pipeline_contract_sha256") == bundle["contract_sha256"]
        and receipt.get("official_sources_lock_sha256")
        == bundle["official_lock_sha256"]
        and receipt.get("payload_operations") == []
        and receipt.get("publish_mode") == "disabled"
        and receipt.get("cleanup_mode") == "disabled"
    ):
        raise RuntimeError("inventory receipt identity/bindings mismatch")
    inventory_identity = receipt.get("candidate_inventory")
    if not isinstance(inventory_identity, dict):
        raise RuntimeError("inventory receipt candidate identity is missing")
    if (
        inventory_identity.get("role") != "candidate_inventory.jsonl"
        or inventory_identity.get("size") != inventory_path.stat().st_size
    ):
        raise RuntimeError("inventory receipt candidate role/size mismatch")
    _require_hash(
        inventory_sha256,
        inventory_identity.get("sha256"),
        "candidate inventory receipt",
    )
    selection_sha256 = _sha256_bytes(
        read_stable_bytes(bundle_root / "config" / "rectifier_compare10_selection.json")
    )
    fixed_selection = receipt.get("fixed_selection")
    if (
        not isinstance(fixed_selection, dict)
        or fixed_selection.get("role") != "fixed_selection_input"
        or fixed_selection.get("size") != EXPECTED_SELECTION_SIZE
        or fixed_selection.get("sha256") != selection_sha256
        or selection_sha256 != EXPECTED_SELECTION_SHA256
        or selection_sha256 != profile["fixed_selection_sha256"]
    ):
        raise RuntimeError("inventory receipt fixed-selection binding mismatch")
    inventory_planner_sha256 = _sha256_bytes(
        read_stable_bytes(bundle_root / "build_compare10_inventory.py")
    )
    if receipt.get("planner_script_sha256") != inventory_planner_sha256:
        raise RuntimeError("inventory receipt planner-script binding mismatch")
    reservation = receipt.get("reservation")
    if (
        not isinstance(reservation, dict)
        or reservation.get("basis") != EXPECTED_RESERVATION_BASIS
        or reservation.get("total_bytes") != EXPECTED_RESERVATION_BYTES
        or reservation.get("profile_cap_bytes") != EXPECTED_RESERVATION_BYTES
        or reservation.get("is_empirical_measurement") is not False
    ):
        raise RuntimeError("inventory receipt fixed 8-GiB reservation mismatch")

    if (
        plan.get("release_id") != EXPECTED_RELEASE_ID
        or plan.get("acceptance_profile") != EXPECTED_PROFILE
        or plan.get("selection_seed") != EXPECTED_SELECTION_SEED
        or plan.get("selected_clip_count") != EXPECTED_CLIP_COUNT
        or plan.get("selected_source_count") != EXPECTED_CLIP_COUNT
        or plan.get("input_inventory_role") != "candidate_inventory"
        or plan.get("input_inventory_sha256") != inventory_sha256
        or plan.get("input_clip_count") != EXPECTED_CLIP_COUNT
        or plan.get("input_source_count") != EXPECTED_CLIP_COUNT
        or plan.get("release_inventory") != "release_inventory.jsonl"
        or plan.get("release_inventory_sha256") != release_inventory_sha256
        or plan.get("prior_source_ledger") != "prior_source_ledger.json"
        or plan.get("prior_source_ledger_sha256") != ledger_sha256
        or plan.get("official_sources_lock_sha256")
        != bundle["official_lock_sha256"]
        or plan.get("pipeline_contract_sha256") != bundle["contract_sha256"]
    ):
        raise RuntimeError("release plan fixed-10 identity/bindings mismatch")
    release_planner_sha256 = _sha256_bytes(
        read_stable_bytes(bundle_root / "build_release_plan.py")
    )
    if plan.get("planner_script_sha256") != release_planner_sha256:
        raise RuntimeError("release plan planner-script binding mismatch")
    if (
        plan.get("shard_count") != 1
        or not isinstance(plan.get("shards"), list)
        or len(plan["shards"]) != 1
    ):
        raise RuntimeError("fixed-10 release plan must contain exactly one shard")
    shard_record = plan["shards"][0]
    if (
        not isinstance(shard_record, dict)
        or shard_record.get("shard_id") != EXPECTED_SHARD_ID
        or shard_record.get("manifest") != "shards/shard-0001.jsonl"
        or shard_record.get("manifest_sha256") != shard_sha256
        or shard_record.get("clip_count") != EXPECTED_CLIP_COUNT
        or shard_record.get("source_count") != EXPECTED_CLIP_COUNT
    ):
        raise RuntimeError("release plan shard identity/binding mismatch")
    if release_rows != shard_rows or len(shard_rows) != EXPECTED_CLIP_COUNT:
        raise RuntimeError("release inventory and fixed-10 shard rows differ")
    if [(row.get("clip_id"), row.get("video_id")) for row in shard_rows] != expected_pairs:
        raise RuntimeError("release shard differs from the frozen fixed-10 order")
    if (
        ledger.get("schema_version") != 1
        or ledger.get("pipeline_release") != bundle["pipeline_release"]
        or ledger.get("current_release_id") != EXPECTED_RELEASE_ID
        or ledger.get("prior_release_plans") != []
        or ledger.get("clip_ids") != []
        or ledger.get("video_ids") != []
        or ledger.get("clip_count") != 0
        or ledger.get("source_count") != 0
    ):
        raise RuntimeError("fixed-10 prior-source ledger is not the empty r1 ledger")

    release_identity = validate_release_plan(
        plan_path,
        shard_path,
        bundle["pipeline_release"],
        EXPECTED_RELEASE_ID,
        EXPECTED_SHARD_ID,
        bundle["contract_sha256"],
        bundle["official_lock_sha256"],
        bundle["contract"],
    )
    if (
        release_identity.get("release_plan_sha256") != plan_sha256
        or release_identity.get("shard_manifest_sha256") != shard_sha256
        or release_identity.get("acceptance_profile") != EXPECTED_PROFILE
    ):
        raise RuntimeError("deep release-plan validation returned a different identity")

    return {
        "pipeline_release": bundle["pipeline_release"],
        "acceptance_profile": EXPECTED_PROFILE,
        "release_id": EXPECTED_RELEASE_ID,
        "selection_seed": EXPECTED_SELECTION_SEED,
        "clip_count": EXPECTED_CLIP_COUNT,
        "source_count": EXPECTED_CLIP_COUNT,
        "shard_id": EXPECTED_SHARD_ID,
        "pipeline_contract_sha256": bundle["contract_sha256"],
        "official_sources_lock_sha256": bundle["official_lock_sha256"],
        "snapshot_manifest_sha256": snapshot_sha256,
        "candidate_inventory_sha256": inventory_sha256,
        "release_inventory_sha256": release_inventory_sha256,
        "prior_source_ledger_sha256": ledger_sha256,
        "release_plan_sha256": plan_sha256,
        "shard_manifest_sha256": shard_sha256,
    }


def _scan_bundle(root: Path) -> tuple[set[str], set[str]]:
    files: set[str] = set()
    directories: set[str] = set()

    def visit(directory: Path) -> None:
        for child in directory.iterdir():
            relative = child.relative_to(root).as_posix()
            if child.is_symlink():
                raise RuntimeError(f"bundle may not contain symlinks: {relative}")
            if child.is_dir():
                directories.add(relative)
                visit(child)
            elif child.is_file():
                files.add(relative)
            else:
                raise RuntimeError(f"bundle contains a non-regular entry: {relative}")

    visit(root)
    return files, directories


def _expected_directories() -> set[str]:
    result: set[str] = set()
    for role in PAYLOAD_PATHS:
        parent = PurePosixPath(role).parent
        while parent.as_posix() != ".":
            result.add(parent.as_posix())
            parent = parent.parent
    return result


def _exclusive_write(path: Path, payload: bytes, root: Path) -> None:
    if not is_within(path, root):
        raise RuntimeError(f"bundle output path escapes destination: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    reject_existing_symlink_ancestry(path.parent, "bundle output parent")
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _source_map(
    module_root: Path, metadata_root: Path, pipeline_contract: Path
) -> dict[str, Path]:
    result = {
        role: _join_relative(module_root, role, "module source role")
        for role in (*RUNTIME_PATHS, *STATIC_CONFIG_PATHS, SELF_PATH)
    }
    result[PIPELINE_CONTRACT_ROLE] = pipeline_contract
    result.update(
        {
            role: _join_relative(metadata_root, role, "metadata source role")
            for role in METADATA_PATHS
        }
    )
    if set(result) != set(PAYLOAD_PATHS):
        raise AssertionError("internal Phase-B payload closure mismatch")
    return result


def _require_disjoint_roots(output: Path, *sources: Path) -> None:
    for source in sources:
        if is_within(output, source) or is_within(source, output):
            raise RuntimeError("bundle destination must not overlap a source root")


def build_bundle(
    module_root: Path,
    metadata_root: Path,
    output: Path,
    pipeline_contract: Path,
    expected_pipeline_contract_sha256: str,
) -> dict[str, Any]:
    """Build into a fresh directory, immediately verify, and return a summary."""

    module_root = module_root.absolute()
    metadata_root = metadata_root.absolute()
    output = output.absolute()
    pipeline_contract = pipeline_contract.absolute()
    expected_pipeline_contract_sha256 = _expected_sha256(
        expected_pipeline_contract_sha256, "expected pipeline-contract SHA256"
    )
    reject_existing_symlink_ancestry(module_root, "module root")
    reject_existing_symlink_ancestry(metadata_root, "metadata root")
    reject_existing_symlink_ancestry(pipeline_contract, "pipeline contract")
    reject_existing_symlink_ancestry(output.parent, "bundle output parent")
    if not module_root.is_dir() or not metadata_root.is_dir():
        raise RuntimeError("module root and metadata root must be existing directories")
    if output.exists() or output.is_symlink():
        raise RuntimeError(f"bundle output directory must be new: {output}")
    _require_regular_source(
        pipeline_contract, pipeline_contract.parent, "pipeline contract"
    )
    _require_disjoint_roots(output, module_root, metadata_root, pipeline_contract)

    sources = _source_map(module_root, metadata_root, pipeline_contract)
    payloads: dict[str, bytes] = {}
    for role in PAYLOAD_PATHS:
        if role in METADATA_PATHS:
            source_root = metadata_root
        elif role == PIPELINE_CONTRACT_ROLE:
            source_root = pipeline_contract.parent
        else:
            source_root = module_root
        source = _require_regular_source(sources[role], source_root, f"bundle source {role}")
        payloads[role] = read_stable_bytes(source)
    _require_hash(
        _sha256_bytes(payloads[PIPELINE_CONTRACT_ROLE]),
        expected_pipeline_contract_sha256,
        "pipeline contract",
    )

    # A temporary staging tree is intentionally not used: failures are retained
    # in the caller-chosen fresh directory and this tool performs no cleanup.
    # Semantic validation runs on the copied byte set before the manifest is
    # published, and the complete bundle is independently reverified afterward.
    output.mkdir(parents=False, exist_ok=False)
    for role in PAYLOAD_PATHS:
        _exclusive_write(_join_relative(output, role, "bundle output role"), payloads[role], output)

    semantic_bindings = _validate_fixed10_semantics(
        output, expected_pipeline_contract_sha256
    )
    entries = [_entry(role, payloads[role]) for role in PAYLOAD_PATHS]
    manifest = {
        "schema_version": 1,
        "kind": MANIFEST_KIND,
        "manifest_scope": "payload_files_only_manifest_excluded",
        "tree_hash_algorithm": TREE_HASH_ALGORITHM,
        "file_count": len(entries),
        "total_bytes": sum(int(item["size"]) for item in entries),
        "tree_sha256": _tree_sha256(entries),
        "files": entries,
        "semantic_bindings": semantic_bindings,
    }
    manifest_bytes = (
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    _exclusive_write(output / MANIFEST_NAME, manifest_bytes, output)
    return verify_bundle(output, expected_pipeline_contract_sha256)


def verify_bundle(
    bundle_root: Path,
    expected_pipeline_contract_sha256: str,
    *,
    expected_manifest_sha256: str | None = None,
    expected_tree_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify integrity and bindings, optionally against archive trust anchors."""

    bundle_root = bundle_root.absolute()
    expected_pipeline_contract_sha256 = _expected_sha256(
        expected_pipeline_contract_sha256, "expected pipeline-contract SHA256"
    )
    if expected_manifest_sha256 is not None:
        expected_manifest_sha256 = _expected_sha256(
            expected_manifest_sha256, "expected bundle-manifest SHA256"
        )
    if expected_tree_sha256 is not None:
        expected_tree_sha256 = _expected_sha256(
            expected_tree_sha256, "expected bundle-tree SHA256"
        )
    reject_existing_symlink_ancestry(bundle_root, "bundle root")
    if bundle_root.is_symlink() or not bundle_root.is_dir():
        raise RuntimeError("bundle root must be an existing non-symlink directory")
    manifest_path = bundle_root / MANIFEST_NAME
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise RuntimeError("bundle manifest is missing or symlinked")
    manifest_bytes = read_stable_bytes(manifest_path)
    manifest_sha256 = _sha256_bytes(manifest_bytes)
    if (
        expected_manifest_sha256 is not None
        and manifest_sha256 != expected_manifest_sha256
    ):
        raise RuntimeError("bundle manifest differs from the external trust anchor")
    try:
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("bundle manifest is not valid UTF-8 JSON") from exc
    if not isinstance(manifest, dict) or set(manifest) != EXPECTED_MANIFEST_KEYS:
        raise RuntimeError("bundle manifest has an unexpected schema")
    if (
        manifest.get("schema_version") != 1
        or manifest.get("kind") != MANIFEST_KIND
        or manifest.get("manifest_scope") != "payload_files_only_manifest_excluded"
        or manifest.get("tree_hash_algorithm") != TREE_HASH_ALGORITHM
    ):
        raise RuntimeError("bundle manifest identity mismatch")
    raw_entries = manifest.get("files")
    if not isinstance(raw_entries, list):
        raise RuntimeError("bundle manifest files must be an array")
    entries: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_entries):
        if not isinstance(raw, dict) or set(raw) != EXPECTED_FILE_KEYS:
            raise RuntimeError(f"bundle manifest file[{index}] has an unexpected schema")
        role = _safe_relative_path(raw.get("path"), f"manifest file[{index}].path")
        size = raw.get("size")
        digest = raw.get("sha256")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise RuntimeError(f"bundle manifest file[{index}] has an invalid size")
        if not isinstance(digest, str) or len(digest) != 64 or any(
            char not in "0123456789abcdef" for char in digest
        ):
            raise RuntimeError(f"bundle manifest file[{index}] has an invalid SHA256")
        entries.append({"path": role, "size": size, "sha256": digest})
    declared_roles = [item["path"] for item in entries]
    if declared_roles != sorted(declared_roles) or tuple(declared_roles) != PAYLOAD_PATHS:
        raise RuntimeError("bundle manifest does not declare the exact sorted Phase-B closure")
    if manifest.get("file_count") != len(entries):
        raise RuntimeError("bundle manifest file_count mismatch")
    if manifest.get("total_bytes") != sum(int(item["size"]) for item in entries):
        raise RuntimeError("bundle manifest total_bytes mismatch")
    if manifest.get("tree_sha256") != _tree_sha256(entries):
        raise RuntimeError("bundle manifest aggregate tree hash mismatch")
    if (
        expected_tree_sha256 is not None
        and manifest.get("tree_sha256") != expected_tree_sha256
    ):
        raise RuntimeError("bundle tree differs from the external trust anchor")

    live_files, live_directories = _scan_bundle(bundle_root)
    expected_files = set(PAYLOAD_PATHS) | {MANIFEST_NAME}
    if live_files != expected_files:
        missing = sorted(expected_files - live_files)
        extra = sorted(live_files - expected_files)
        raise RuntimeError(f"bundle exact file set mismatch; missing={missing}, extra={extra}")
    expected_directories = _expected_directories()
    if live_directories != expected_directories:
        missing = sorted(expected_directories - live_directories)
        extra = sorted(live_directories - expected_directories)
        raise RuntimeError(f"bundle directory set mismatch; missing={missing}, extra={extra}")
    for item in entries:
        path = _join_relative(bundle_root, item["path"], "manifest payload role")
        _require_regular_source(path, bundle_root, f"bundle payload {item['path']}")
        payload = read_stable_bytes(path)
        if len(payload) != item["size"] or _sha256_bytes(payload) != item["sha256"]:
            raise RuntimeError(f"bundle payload byte identity mismatch: {item['path']}")

    semantic_bindings = _validate_fixed10_semantics(
        bundle_root, expected_pipeline_contract_sha256
    )
    if manifest.get("semantic_bindings") != semantic_bindings:
        raise RuntimeError("bundle manifest semantic bindings differ from live files")
    return {
        "status": "verified",
        "kind": MANIFEST_KIND,
        "bundle_root": str(bundle_root),
        "manifest_sha256": manifest_sha256,
        "file_count_excluding_manifest": len(entries),
        "file_count_including_manifest": len(live_files),
        "total_bytes_excluding_manifest": manifest["total_bytes"],
        "tree_sha256": manifest["tree_sha256"],
        "semantic_bindings": semantic_bindings,
    }


def main() -> int:
    module_root = Path(__file__).absolute().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--bundle-dir", type=Path)
    parser.add_argument("--pipeline-contract", type=Path)
    parser.add_argument("--expected-pipeline-contract-sha256")
    parser.add_argument("--expected-manifest-sha256")
    parser.add_argument("--expected-tree-sha256")
    args = parser.parse_args()
    if args.verify_only:
        if (
            args.bundle_dir is None
            or args.expected_pipeline_contract_sha256 is None
            or args.expected_manifest_sha256 is None
            or args.expected_tree_sha256 is None
            or args.metadata_root is not None
            or args.output_dir is not None
            or args.pipeline_contract is not None
        ):
            parser.error(
                "--verify-only requires --bundle-dir and all three expected SHA256 "
                "trust anchors; build-only arguments are forbidden"
            )
        summary = verify_bundle(
            args.bundle_dir,
            args.expected_pipeline_contract_sha256,
            expected_manifest_sha256=args.expected_manifest_sha256,
            expected_tree_sha256=args.expected_tree_sha256,
        )
    else:
        if (
            args.metadata_root is None
            or args.output_dir is None
            or args.pipeline_contract is None
            or args.expected_pipeline_contract_sha256 is None
            or args.bundle_dir is not None
            or args.expected_manifest_sha256 is not None
            or args.expected_tree_sha256 is not None
        ):
            parser.error(
                "build mode requires --metadata-root, --output-dir, "
                "--pipeline-contract, and --expected-pipeline-contract-sha256"
            )
        summary = build_bundle(
            module_root,
            args.metadata_root,
            args.output_dir,
            args.pipeline_contract,
            args.expected_pipeline_contract_sha256,
        )
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
