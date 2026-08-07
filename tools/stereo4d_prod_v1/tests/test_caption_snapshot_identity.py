from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

from caption_snapshot_identity import (  # noqa: E402
    SNAPSHOT_SYMLINK_POLICY,
    build_snapshot_manifest,
    verify_approved_snapshot,
)


MODEL_ID = "Lin-Chen/ShareCaptioner-Video"
REVISION = "b59e7f65811bf91150508bbfbb49ce7a59226ec9"


def write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def approved_lock(lock_root: Path, manifest: dict) -> tuple[dict, Path]:
    manifest_path = lock_root / "sharecaptioner.snapshot.manifest.json"
    write_json(manifest_path, manifest)
    lock_path = lock_root / "official_sources.lock.json"
    write_json(lock_path, {"schema_version": 1})
    caption_lock = {
        "model_id": MODEL_ID,
        "model_revision": REVISION,
        "snapshot_approval": {
            "status": "owner_approved",
            "approval_basis": "unit-test owner approval",
            "manifest_role": manifest_path.name,
            "manifest_sha256": sha256(manifest_path),
            "tree_sha256": manifest["tree_sha256"],
            "file_count": manifest["file_count"],
            "symlink_file_count": manifest["symlink_file_count"],
            "total_bytes": manifest["total_bytes"],
            "symlink_policy": SNAPSHOT_SYMLINK_POLICY,
        },
    }
    return caption_lock, lock_path


class CaptionSnapshotIdentityTests(unittest.TestCase):
    def regular_snapshot(self, root: Path, name: str = "snapshot") -> Path:
        snapshot = root / name / REVISION
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_text('{"model_type":"synthetic"}\n', encoding="utf-8")
        (snapshot / "weights.bin").write_bytes(b"approved synthetic weights\n")
        return snapshot

    def create_symlink(self, target: Path, link: Path, *, target_is_directory: bool = False) -> bool:
        try:
            os.symlink(target, link, target_is_directory=target_is_directory)
            return True
        except (OSError, NotImplementedError) as error:
            self.assertIsInstance(error, (OSError, NotImplementedError))
            return False

    def test_pending_lock_fails_closed_even_for_revision_named_directory(self) -> None:
        with tempfile.TemporaryDirectory(prefix="caption-snapshot-pending-") as directory:
            root = Path(directory)
            snapshot = self.regular_snapshot(root)
            lock_path = root / "official_sources.lock.json"
            write_json(lock_path, {"schema_version": 1})
            caption_lock = {
                "model_id": MODEL_ID,
                "model_revision": REVISION,
                "snapshot_approval": {
                    "status": "pending_owner_review",
                    "approval_basis": None,
                    "manifest_role": None,
                    "manifest_sha256": None,
                    "tree_sha256": None,
                    "file_count": None,
                    "symlink_file_count": None,
                    "total_bytes": None,
                    "symlink_policy": SNAPSHOT_SYMLINK_POLICY,
                },
            }
            with self.assertRaisesRegex(RuntimeError, "not owner-approved"):
                verify_approved_snapshot(
                    snapshot,
                    caption_lock=caption_lock,
                    official_lock_path=lock_path,
                )

    def test_fake_same_revision_missing_and_extra_files_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="caption-snapshot-exact-") as directory:
            root = Path(directory)
            approved = self.regular_snapshot(root, "approved")
            manifest = build_snapshot_manifest(
                approved, model_id=MODEL_ID, revision=REVISION
            )
            caption_lock, lock_path = approved_lock(root, manifest)
            identity = verify_approved_snapshot(
                approved,
                caption_lock=caption_lock,
                official_lock_path=lock_path,
            )
            self.assertEqual(identity["tree_sha256"], manifest["tree_sha256"])

            fake = self.regular_snapshot(root, "fake")
            (fake / "weights.bin").write_bytes(b"different unapproved weights\n")
            with self.assertRaisesRegex(RuntimeError, "content/storage identity"):
                verify_approved_snapshot(
                    fake,
                    caption_lock=caption_lock,
                    official_lock_path=lock_path,
                )

            (approved / "weights.bin").unlink()
            with self.assertRaisesRegex(RuntimeError, "exact file set.*missing"):
                verify_approved_snapshot(
                    approved,
                    caption_lock=caption_lock,
                    official_lock_path=lock_path,
                )
            (approved / "weights.bin").write_bytes(b"approved synthetic weights\n")
            (approved / "undeclared.py").write_text("raise SystemExit\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "exact file set.*extra"):
                verify_approved_snapshot(
                    approved,
                    caption_lock=caption_lock,
                    official_lock_path=lock_path,
                )

    def test_relative_same_repo_hf_blob_symlink_is_explicitly_allowed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="caption-snapshot-hf-link-") as directory:
            repo = Path(directory) / "models--Lin-Chen--ShareCaptioner-Video"
            blobs = repo / "blobs"
            snapshot = repo / "snapshots" / REVISION
            blobs.mkdir(parents=True)
            snapshot.mkdir(parents=True)
            blob = blobs / ("a" * 64)
            blob.write_bytes(b"trusted blob bytes\n")
            entry = snapshot / "config.json"
            link_target = Path("../../blobs") / blob.name
            if self.create_symlink(link_target, entry):
                manifest = build_snapshot_manifest(
                    snapshot, model_id=MODEL_ID, revision=REVISION
                )
            else:
                # Windows without Developer Mode cannot create symlinks.  Use a
                # regular placeholder plus selective syscall mocks so the same
                # policy/parser path remains covered rather than skipped.
                entry.write_bytes(b"placeholder inode for mocked symlink\n")
                original_is_symlink = Path.is_symlink

                def selective_is_symlink(path: Path) -> bool:
                    return path == entry or original_is_symlink(path)

                with mock.patch.object(Path, "is_symlink", selective_is_symlink), mock.patch(
                    "caption_snapshot_identity.os.readlink", return_value=str(link_target)
                ):
                    manifest = build_snapshot_manifest(
                        snapshot, model_id=MODEL_ID, revision=REVISION
                    )
            self.assertEqual(manifest["symlink_file_count"], 1)
            self.assertEqual(manifest["files"][0]["storage"], "hf_blob_symlink")
            self.assertEqual(manifest["files"][0]["link_target"], f"../../blobs/{blob.name}")

    def test_symlink_escape_and_directory_symlink_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="caption-snapshot-link-escape-") as directory:
            root = Path(directory)
            repo = root / "models--Lin-Chen--ShareCaptioner-Video"
            blobs = repo / "blobs"
            snapshot = repo / "snapshots" / REVISION
            blobs.mkdir(parents=True)
            snapshot.mkdir(parents=True)
            outside = repo / "outside.bin"
            outside.write_bytes(b"outside\n")
            entry = snapshot / "config.json"
            link_target = Path("../../outside.bin")
            if self.create_symlink(link_target, entry):
                with self.assertRaisesRegex(RuntimeError, "escapes.*blobs root"):
                    build_snapshot_manifest(snapshot, model_id=MODEL_ID, revision=REVISION)
            else:
                entry.write_bytes(b"placeholder inode for mocked escape symlink\n")
                original_is_symlink = Path.is_symlink

                def selective_is_symlink(path: Path) -> bool:
                    return path == entry or original_is_symlink(path)

                with mock.patch.object(Path, "is_symlink", selective_is_symlink), mock.patch(
                    "caption_snapshot_identity.os.readlink", return_value=str(link_target)
                ), self.assertRaisesRegex(RuntimeError, "escapes.*blobs root"):
                    build_snapshot_manifest(snapshot, model_id=MODEL_ID, revision=REVISION)

        with tempfile.TemporaryDirectory(prefix="caption-snapshot-dir-link-") as directory:
            root = Path(directory)
            snapshot = self.regular_snapshot(root)
            external = root / "external-directory"
            external.mkdir()
            linked = snapshot / "linked-directory"
            if self.create_symlink(external, linked, target_is_directory=True):
                with self.assertRaisesRegex(RuntimeError, "directory symlink"):
                    build_snapshot_manifest(snapshot, model_id=MODEL_ID, revision=REVISION)
            else:
                linked.mkdir()
                original_is_symlink = Path.is_symlink

                def selective_is_symlink(path: Path) -> bool:
                    return path == linked or original_is_symlink(path)

                with mock.patch.object(Path, "is_symlink", selective_is_symlink), self.assertRaisesRegex(
                    RuntimeError, "directory symlink"
                ):
                    build_snapshot_manifest(snapshot, model_id=MODEL_ID, revision=REVISION)


if __name__ == "__main__":
    unittest.main()
