#!/usr/bin/env python3
"""Deterministic identity and approval checks for ShareCaptioner snapshots.

The identity probe is deliberately separate from approval.  It can describe a
local snapshot, but only an owner-approved manifest anchored by the official
source lock authorizes the caption stage to load that snapshot.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from contract_utils import read_stable_bytes


SNAPSHOT_MANIFEST_SCHEMA_VERSION = 1
SNAPSHOT_MANIFEST_KIND = "sharecaptioner_snapshot_identity"
SNAPSHOT_SYMLINK_POLICY = "regular_files_or_relative_same_repo_hf_blobs_v1"
APPROVAL_KEYS = {
    "status",
    "approval_basis",
    "manifest_role",
    "manifest_sha256",
    "tree_sha256",
    "file_count",
    "symlink_file_count",
    "total_bytes",
    "symlink_policy",
}
MANIFEST_KEYS = {
    "schema_version",
    "kind",
    "model_id",
    "revision",
    "symlink_policy",
    "file_count",
    "symlink_file_count",
    "total_bytes",
    "tree_sha256",
    "files",
}
FILE_KEYS = {"path", "storage", "link_target", "size", "sha256"}


def canonical_json_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise RuntimeError(f"{label} must be a lowercase SHA256")
    return value


def _require_git_revision(value: Any, label: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{40}", value) is None:
        raise RuntimeError(f"{label} must be a lowercase 40-character Git revision")
    return value


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _portable_relative_path(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise RuntimeError(f"{label} must be a non-empty POSIX relative path")
    posix = PurePosixPath(value)
    if posix.is_absolute() or value in {".", ".."} or ".." in posix.parts:
        raise RuntimeError(f"{label} is not a safe relative path")
    windows_path = PureWindowsPath(value)
    if windows_path.is_absolute() or windows_path.drive:
        raise RuntimeError(f"{label} may not be an absolute Windows path")
    return posix.as_posix()


def _stable_regular_bytes(path: Path, label: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"{label} is not a real regular file")
    return read_stable_bytes(path)


def _hf_blob_target(snapshot: Path, entry: Path) -> tuple[Path, str]:
    """Resolve one allowed Hugging Face snapshot-file symlink.

    Hugging Face Hub snapshots conventionally use relative file symlinks from
    ``<repo>/snapshots/<revision>/...`` into ``<repo>/blobs/...``.  No other
    symlink layout is accepted: absolute links, directory links, links outside
    the same repository's real ``blobs`` directory, broken links, and symlink
    chains are rejected.
    """

    if snapshot.parent.name != "snapshots":
        raise RuntimeError(
            "snapshot file symlinks are allowed only in <repo>/snapshots/<revision>"
        )
    snapshots_root = snapshot.parent
    repo_root = snapshots_root.parent
    blobs_root = repo_root / "blobs"
    for candidate, label in (
        (repo_root, "Hugging Face repository root"),
        (snapshots_root, "Hugging Face snapshots root"),
        (blobs_root, "Hugging Face blobs root"),
    ):
        if candidate.is_symlink() or not candidate.is_dir():
            raise RuntimeError(f"{label} must be a real directory")

    link_text = os.readlink(entry)
    if not isinstance(link_text, str) or not link_text:
        raise RuntimeError("snapshot symlink target is empty")
    if (
        Path(link_text).is_absolute()
        or PurePosixPath(link_text.replace("\\", "/")).is_absolute()
        or PureWindowsPath(link_text).is_absolute()
        or bool(PureWindowsPath(link_text).drive)
    ):
        raise RuntimeError("snapshot file symlink must use a relative target")

    lexical_target = Path(
        os.path.abspath(os.path.normpath(os.path.join(entry.parent, link_text)))
    )
    lexical_blobs = Path(os.path.abspath(blobs_root))
    if not _is_within(lexical_target, lexical_blobs) or lexical_target == lexical_blobs:
        raise RuntimeError("snapshot symlink escapes the same repository's blobs root")

    current = lexical_target
    while True:
        if current.is_symlink():
            raise RuntimeError("Hugging Face blob target path contains a symlink chain")
        if current == lexical_blobs:
            break
        if current.parent == current:
            raise RuntimeError("blob target ancestry did not reach the blobs root")
        current = current.parent
    if not lexical_target.is_file():
        raise RuntimeError("snapshot symlink target is not a regular blob file")
    resolved = lexical_target.resolve(strict=True)
    if not _is_within(resolved, blobs_root.resolve(strict=True)):
        raise RuntimeError("resolved snapshot symlink target escapes the blobs root")
    return resolved, link_text.replace("\\", "/")


def _stable_symlink_bytes(snapshot: Path, entry: Path) -> tuple[bytes, str]:
    before = entry.lstat()
    target, link_text = _hf_blob_target(snapshot, entry)
    target_before = target.stat()
    payload = target.read_bytes()
    target_after = target.stat()
    after = entry.lstat()
    stable_fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns")
    if any(getattr(before, field) != getattr(after, field) for field in stable_fields):
        raise RuntimeError("snapshot symlink changed while hashing")
    if os.readlink(entry).replace("\\", "/") != link_text:
        raise RuntimeError("snapshot symlink target changed while hashing")
    if any(
        getattr(target_before, field) != getattr(target_after, field)
        for field in stable_fields
    ) or len(payload) != target_after.st_size:
        raise RuntimeError("Hugging Face blob changed while hashing")
    return payload, link_text


def build_snapshot_manifest(
    snapshot_path: Path, *, model_id: str, revision: str
) -> dict[str, Any]:
    """Read a snapshot and return an unapproved deterministic identity manifest."""

    revision = _require_git_revision(revision, "model revision")
    if not isinstance(model_id, str) or not model_id.strip():
        raise RuntimeError("model_id must be a non-empty string")
    if snapshot_path.is_symlink():
        raise RuntimeError("model snapshot root may not be a symlink")
    snapshot = snapshot_path.resolve(strict=True)
    if not snapshot.is_dir():
        raise RuntimeError("model snapshot must be a real directory")
    if snapshot.name != revision:
        raise RuntimeError("model snapshot directory does not match the requested revision")

    files: list[dict[str, Any]] = []
    for directory, dirnames, filenames in os.walk(snapshot, followlinks=False):
        directory_path = Path(directory)
        for name in sorted(dirnames):
            child = directory_path / name
            if child.is_symlink():
                raise RuntimeError("model snapshot contains a directory symlink")
            if not child.is_dir():
                raise RuntimeError("model snapshot contains an invalid directory entry")
        dirnames[:] = sorted(dirnames)
        for name in sorted(filenames):
            entry = directory_path / name
            relative = entry.relative_to(snapshot).as_posix()
            _portable_relative_path(relative, "snapshot file path")
            if entry.is_symlink():
                payload, link_target = _stable_symlink_bytes(snapshot, entry)
                storage = "hf_blob_symlink"
            else:
                payload = _stable_regular_bytes(entry, f"snapshot file {relative}")
                link_target = None
                storage = "regular_file"
            files.append(
                {
                    "path": relative,
                    "storage": storage,
                    "link_target": link_target,
                    "size": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
            )
    files.sort(key=lambda item: item["path"])
    if not files:
        raise RuntimeError("model snapshot contains no files")
    if len({item["path"] for item in files}) != len(files):
        raise RuntimeError("model snapshot contains duplicate portable paths")
    return {
        "schema_version": SNAPSHOT_MANIFEST_SCHEMA_VERSION,
        "kind": SNAPSHOT_MANIFEST_KIND,
        "model_id": model_id,
        "revision": revision,
        "symlink_policy": SNAPSHOT_SYMLINK_POLICY,
        "file_count": len(files),
        "symlink_file_count": sum(
            item["storage"] == "hf_blob_symlink" for item in files
        ),
        "total_bytes": sum(int(item["size"]) for item in files),
        "tree_sha256": canonical_json_sha256(files),
        "files": files,
    }


def validate_snapshot_manifest(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict) or set(payload) != MANIFEST_KEYS:
        raise RuntimeError("caption snapshot manifest fields differ from schema")
    if (
        payload.get("schema_version") != SNAPSHOT_MANIFEST_SCHEMA_VERSION
        or payload.get("kind") != SNAPSHOT_MANIFEST_KIND
        or payload.get("symlink_policy") != SNAPSHOT_SYMLINK_POLICY
    ):
        raise RuntimeError("caption snapshot manifest schema/kind/policy mismatch")
    if not isinstance(payload.get("model_id"), str) or not payload["model_id"].strip():
        raise RuntimeError("caption snapshot manifest model_id is invalid")
    _require_git_revision(payload.get("revision"), "caption snapshot manifest revision")
    files = payload.get("files")
    if not isinstance(files, list) or not files:
        raise RuntimeError("caption snapshot manifest has no files")
    normalized: list[dict[str, Any]] = []
    for index, item in enumerate(files):
        if not isinstance(item, dict) or set(item) != FILE_KEYS:
            raise RuntimeError(f"caption snapshot file[{index}] fields differ from schema")
        path = _portable_relative_path(item.get("path"), f"snapshot file[{index}].path")
        storage = item.get("storage")
        link_target = item.get("link_target")
        if storage == "regular_file":
            if link_target is not None:
                raise RuntimeError("regular snapshot file may not declare a link target")
        elif storage == "hf_blob_symlink":
            if not isinstance(link_target, str) or not link_target:
                raise RuntimeError("HF blob snapshot file has no relative link target")
            if (
                Path(link_target).is_absolute()
                or PurePosixPath(link_target).is_absolute()
                or PureWindowsPath(link_target).is_absolute()
                or bool(PureWindowsPath(link_target).drive)
            ):
                raise RuntimeError("HF blob snapshot link target must be relative")
        else:
            raise RuntimeError("caption snapshot file has an unknown storage type")
        size = item.get("size")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise RuntimeError("caption snapshot file size is invalid")
        digest = _require_sha256(item.get("sha256"), "caption snapshot file SHA256")
        normalized.append(
            {
                "path": path,
                "storage": storage,
                "link_target": link_target,
                "size": size,
                "sha256": digest,
            }
        )
    if normalized != sorted(normalized, key=lambda item: item["path"]):
        raise RuntimeError("caption snapshot manifest files are not path-sorted")
    if len({item["path"] for item in normalized}) != len(normalized):
        raise RuntimeError("caption snapshot manifest contains duplicate paths")
    expected = {
        "file_count": len(normalized),
        "symlink_file_count": sum(
            item["storage"] == "hf_blob_symlink" for item in normalized
        ),
        "total_bytes": sum(int(item["size"]) for item in normalized),
        "tree_sha256": canonical_json_sha256(normalized),
    }
    for field, value in expected.items():
        if payload.get(field) != value:
            raise RuntimeError(f"caption snapshot manifest {field} mismatch")
    return dict(payload)


def _load_approved_manifest(
    *, caption_lock: dict[str, Any], official_lock_path: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    approval = caption_lock.get("snapshot_approval")
    if not isinstance(approval, dict) or set(approval) != APPROVAL_KEYS:
        raise RuntimeError(
            "caption snapshot approval is absent/malformed; run the identity probe and obtain owner approval"
        )
    if approval.get("status") != "owner_approved":
        raise RuntimeError(
            "caption snapshot is not owner-approved in official_sources.lock.json; caption execution is disabled"
        )
    if not isinstance(approval.get("approval_basis"), str) or not approval[
        "approval_basis"
    ].strip():
        raise RuntimeError("caption snapshot owner approval has no basis")
    if approval.get("symlink_policy") != SNAPSHOT_SYMLINK_POLICY:
        raise RuntimeError("caption snapshot approval has a different symlink policy")
    for field in ("manifest_sha256", "tree_sha256"):
        _require_sha256(approval.get(field), f"caption snapshot approval {field}")
    for field in ("file_count", "symlink_file_count", "total_bytes"):
        value = approval.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise RuntimeError(f"caption snapshot approval {field} is invalid")

    if official_lock_path.is_symlink() or not official_lock_path.is_file():
        raise RuntimeError("official source lock must be a real file for snapshot approval")
    lock_root = official_lock_path.resolve(strict=True).parent
    role = _portable_relative_path(
        approval.get("manifest_role"), "caption snapshot approval manifest_role"
    )
    raw_manifest = lock_root / Path(*PurePosixPath(role).parts)
    current = raw_manifest
    while True:
        if current.is_symlink():
            raise RuntimeError("caption snapshot approval manifest path may not traverse a symlink")
        if current.resolve(strict=False) == lock_root:
            break
        if current.parent == current:
            raise RuntimeError("caption snapshot manifest ancestry escaped the lock root")
        current = current.parent
    manifest_path = raw_manifest.resolve(strict=True)
    if not _is_within(manifest_path, lock_root) or not manifest_path.is_file():
        raise RuntimeError("caption snapshot approval manifest escapes/is missing")
    raw = _stable_regular_bytes(manifest_path, "caption snapshot approval manifest")
    manifest_sha256 = hashlib.sha256(raw).hexdigest()
    if manifest_sha256 != approval["manifest_sha256"]:
        raise RuntimeError("caption snapshot approval manifest SHA256 differs from lock")
    try:
        manifest = validate_snapshot_manifest(json.loads(raw.decode("utf-8")))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError("caption snapshot approval manifest is invalid JSON") from error
    if manifest.get("model_id") != caption_lock.get("model_id"):
        raise RuntimeError("caption snapshot manifest model_id differs from source lock")
    if manifest.get("revision") != caption_lock.get("model_revision"):
        raise RuntimeError("caption snapshot manifest revision differs from source lock")
    for field in (
        "tree_sha256",
        "file_count",
        "symlink_file_count",
        "total_bytes",
        "symlink_policy",
    ):
        if approval.get(field) != manifest.get(field):
            raise RuntimeError(f"caption snapshot approval {field} differs from manifest")
    return manifest, {
        "role": role,
        "size": len(raw),
        "sha256": manifest_sha256,
    }


def verify_approved_snapshot(
    snapshot_path: Path,
    *,
    caption_lock: dict[str, Any],
    official_lock_path: Path,
) -> dict[str, Any]:
    """Require owner approval and compare the live tree with the exact manifest."""

    manifest, manifest_identity = _load_approved_manifest(
        caption_lock=caption_lock, official_lock_path=official_lock_path
    )
    observed = build_snapshot_manifest(
        snapshot_path,
        model_id=caption_lock.get("model_id"),
        revision=caption_lock.get("model_revision"),
    )
    if observed != manifest:
        expected_paths = {item["path"] for item in manifest["files"]}
        observed_paths = {item["path"] for item in observed["files"]}
        missing = sorted(expected_paths - observed_paths)
        extra = sorted(observed_paths - expected_paths)
        if missing or extra:
            raise RuntimeError(
                f"caption snapshot exact file set differs from approved manifest; missing={missing}, extra={extra}"
            )
        raise RuntimeError("caption snapshot file content/storage identity differs from approved manifest")
    return {
        "revision": manifest["revision"],
        "file_count": manifest["file_count"],
        "symlink_file_count": manifest["symlink_file_count"],
        "total_bytes": manifest["total_bytes"],
        "tree_sha256": manifest["tree_sha256"],
        "symlink_policy": manifest["symlink_policy"],
        "snapshot_manifest": manifest_identity,
        "snapshot_approval_status": "owner_approved",
        "identity_controller_sha256": hashlib.sha256(
            read_stable_bytes(Path(__file__).resolve(strict=True))
        ).hexdigest(),
    }
