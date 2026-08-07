from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path


MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

from contract_utils import (  # noqa: E402
    bind_workspace_identity,
    load_pipeline_bundle,
    validate_release_plan,
)
from caption_snapshot_identity import (  # noqa: E402
    SNAPSHOT_SYMLINK_POLICY,
    build_snapshot_manifest,
)

CAPTION = MODULE_ROOT / "caption_81f.py"
GATE = MODULE_ROOT / "check_caption_gate_81f.py"
OFFICIAL_LOCK = MODULE_ROOT / "config" / "official_sources.lock.json"
PIPELINE_RELEASE = "stereo4d-prod-v1"
RELEASE_ID = "caption-test-r01"
SHARD_ID = "caption-shard-0001"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )


def write_contract(path: Path, protected_root: Path, selected_count: int) -> None:
    protected_literal = json.dumps(protected_root.resolve().as_posix())
    path.write_text(
        textwrap.dedent(
            f"""
            schema_version = 1
            pipeline_release = "{PIPELINE_RELEASE}"
            dataset_label = "StereoPilot-compatible synthetic caption test"
            source_group_key = "video_id"

            [release]
            target_accepted_clips = {selected_count}
            minimum_accepted_clips = {selected_count}
            maximum_accepted_clips = {selected_count}

            [sharding]
            max_clips = {selected_count}
            max_sources = {selected_count}
            max_predicted_work_bytes = 1073741824

            [rectification]
            output_hfov = 90
            width = 832
            height = 480
            run_in_fresh_clip_directory = true
            retry_from_raw_and_npz = true
            reuse_lossy_rectified_equirect_on_retry = false

            [canonical]
            fps = 16
            physical_frames = 81
            width = 832
            height = 480
            codec = "libx264"
            crf = 18
            preset = "veryfast"
            pixel_format = "yuv420p"
            output_directory_name = "canonical_832x480_16fps_81f"

            [caption]
            input_eye = "left"
            sampled_frames = 30
            require_final_canonical_input = true
            grid_width = 5
            grid_height = 6
            grid_image_width = 800
            grid_image_height = 600
            hd_num = 16
            dtype = "float16"
            max_new_tokens = 512
            do_sample = false
            temperature = 1.0
            top_p = 0.8
            repetition_penalty = 1.005
            prompt = "Here are a few key frames of a video, discribe this video in detail."
            decode_mode = "in_memory_ffmpeg_mjpeg_q2_equivalent_to_legacy_frame_folder"

            [storage]
            free_floor_gib = 0.001
            cleanup_policy = "explicit-owner-approval-after-archive-verified"
            cloud_transfer_policy = "explicit-owner-approval"

            [publish]
            mode = "disabled"

            [cleanup]
            mode = "disabled"

            [[protected_roots]]
            path = {protected_literal}
            reason = "synthetic protected evidence"
            """
        ).lstrip(),
        encoding="utf-8",
    )


def write_adapter(path: Path, counter: Path, *, mode: str) -> None:
    body = f"""
    import argparse
    import json
    import sys
    from pathlib import Path

    counter = Path({str(counter)!r})
    count = int(counter.read_text(encoding="utf-8")) if counter.exists() else 0
    counter.write_text(str(count + 1), encoding="utf-8")

    parser = argparse.ArgumentParser()
    for name in (
        "protocol", "request_jsonl", "request_sha256", "batch_id",
        "expected_results", "model_snapshot", "model_id", "model_revision",
        "model_tree_sha256", "tool_bundle_sha256", "caption_tool_sha256",
        "caption_python_sha256", "grid", "grid_image_size", "hd_num",
        "ffmpeg", "ffmpeg_sha256", "ffprobe", "ffprobe_sha256",
        "dtype", "max_new_tokens", "do_sample", "temperature", "top_p",
        "repetition_penalty", "prompt", "decode_mode", "output_format",
    ):
        parser.add_argument("--" + name.replace("_", "-"), required=True)
    args = parser.parse_args()
    requests = [json.loads(line) for line in Path(args.request_jsonl).read_text(encoding="utf-8").splitlines()]
    grid_width, grid_height = [int(value) for value in args.grid.split("x")]
    image_width, image_height = [int(value) for value in args.grid_image_size.split("x")]
    generation = {{
        "sampled_frames": 30,
        "grid_width": grid_width,
        "grid_height": grid_height,
        "grid_image_width": image_width,
        "grid_image_height": image_height,
        "hd_num": int(args.hd_num),
        "dtype": args.dtype,
        "max_new_tokens": int(args.max_new_tokens),
        "do_sample": args.do_sample == "true",
        "temperature": float(args.temperature),
        "top_p": float(args.top_p),
        "repetition_penalty": float(args.repetition_penalty),
        "prompt": args.prompt,
    }}
    decode = {{
        "mode": "in_memory_ffmpeg_mjpeg_q2_equivalent_to_legacy_frame_folder",
        "sampling": "ffmpeg_select_frozen_zero_based_indices_from_exact_physical81",
        "scale": "832:480",
        "jpeg_encoder": "ffmpeg_mjpeg_q2",
        "transport": "image2pipe_stdout_no_frame_files",
        "grid": "decoded_jpegs_row_major_5x6_then_lanczos_800x600",
        "legacy_equivalence_scope": "same_ffmpeg_binary_filter_q2_and_vsync0",
    }}
    runtime = {{
        "python_version": "synthetic",
        "packages": {{"torch": "synthetic", "transformers": "synthetic", "Pillow": "synthetic"}},
        "torch_cuda_version": "synthetic",
        "cudnn_version": 1,
        "cuda_available": True,
        "cuda_device_name": "synthetic-gpu",
        "cuda_device_capability": [1, 0],
        "ffmpeg_version": "ffmpeg version synthetic-test",
        "ffprobe_version": "ffprobe version synthetic-test",
        "ffmpeg_sha256": args.ffmpeg_sha256,
        "ffprobe_sha256": args.ffprobe_sha256,
    }}
    rows = []
    for position, request in enumerate(requests):
        rows.append({{
            "schema_version": 1,
            "status": "pass",
            "protocol": args.protocol,
            "batch_id": args.batch_id,
            "batch_position": position,
            "batch_size": len(requests),
            "batch_request_sha256": args.request_sha256,
            "clip_id": request["clip_id"],
            "video_id": request["video_id"],
            "input_media_sha256": request["input_media_sha256"],
            "physical_frames": 81,
            "sampled_frame_indices": request["sampled_frame_indices"],
            "decode_contract": decode,
            "sampled_mjpeg": {{
                "sampled_mjpeg_count": 30,
                "sampled_mjpeg_total_bytes": 3000 + position,
                "sampled_mjpeg_sha256": (f"{{position + 1:064x}}"),
            }},
            "model_id": args.model_id,
            "model_revision": args.model_revision,
            "model_tree_sha256": args.model_tree_sha256,
            "tool_bundle_sha256": args.tool_bundle_sha256,
            "caption_python_sha256": args.caption_python_sha256,
            "generation_contract": generation,
            "runtime": runtime,
            "caption": f"A synthetic caption for {{request['clip_id']}}.",
        }})
    mode = {mode!r}
    if mode == "exit":
        sys.stderr.write("injected caption failure\\n")
        raise SystemExit(17)
    if mode == "reverse":
        rows.reverse()
    if mode == "missing":
        rows = rows[:-1]
    if mode == "partial_exit":
        print(json.dumps(rows[0], ensure_ascii=False, sort_keys=True), flush=True)
        sys.stderr.write("injected partial batch failure\\n")
        raise SystemExit(19)
    for row in rows:
        print(json.dumps(row, ensure_ascii=False, sort_keys=True))
    """
    path.write_text(textwrap.dedent(body).lstrip(), encoding="utf-8")


def make_version_binary(root: Path, name: str) -> Path:
    if os.name == "nt":
        path = root / f"{name}-test.cmd"
        path.write_text(f"@echo off\necho {name} version synthetic-test\n", encoding="utf-8")
    else:
        path = root / f"{name}-test"
        path.write_text(
            f"#!/bin/sh\nprintf '%s\\n' '{name} version synthetic-test'\n",
            encoding="utf-8",
        )
        path.chmod(0o755)
    return path


class CaptionFixture:
    """Three selected clips with the order-preserving accepted subset 1 and 3."""

    def __init__(
        self,
        root: Path,
        *,
        adapter_mode: str = "success",
        selected_count: int = 3,
        accepted_indices: tuple[int, ...] | None = None,
        approve_snapshot: bool = True,
    ):
        self.root = root
        self.workspace = root / "workspace"
        self.plan_root = root / "plan"
        self.candidates = self.plan_root / "shards" / f"{SHARD_ID}.jsonl"
        self.release_plan = self.plan_root / "release_plan.json"
        self.contract = root / "pipeline_contract.test.toml"
        self.upstream_manifest = root / "accepted_manifest.jsonl"
        self.upstream_gate = root / "accepted_gate.json"
        self.adapter = root / "caption_adapter.py"
        self.counter = root / "adapter_invocations.txt"
        self.ffmpeg = make_version_binary(root, "ffmpeg")
        self.ffprobe = make_version_binary(root, "ffprobe")
        if selected_count <= 0:
            raise ValueError("selected_count must be positive")
        if accepted_indices is None:
            accepted_indices = tuple(range(0, selected_count, 2))
        if (
            not accepted_indices
            or len(set(accepted_indices)) != len(accepted_indices)
            or tuple(sorted(accepted_indices)) != accepted_indices
            or accepted_indices[0] < 0
            or accepted_indices[-1] >= selected_count
        ):
            raise ValueError("accepted_indices must be a non-empty ordered subset")
        self.clip_ids = [f"clip-{index:04d}" for index in range(1, selected_count + 1)]
        self.video_ids = [f"video-{index:04d}" for index in range(1, selected_count + 1)]
        self.accepted_ids = [self.clip_ids[index] for index in accepted_indices]
        self.rejected_ids = [
            clip_id for index, clip_id in enumerate(self.clip_ids) if index not in accepted_indices
        ]
        self.clip_id = self.accepted_ids[0]
        self.video_id = self.video_ids[0]
        self.protected = root / "protected"
        self.protected.mkdir()
        write_contract(self.contract, self.protected, len(self.clip_ids))
        lock_payload = json.loads(OFFICIAL_LOCK.read_text(encoding="utf-8"))
        self.model_revision = lock_payload["caption"]["model_revision"]
        self.model = root / self.model_revision
        self.model.mkdir()
        (self.model / "config.json").write_text(
            "{\"synthetic\":true}\n", encoding="utf-8"
        )
        snapshot_manifest = build_snapshot_manifest(
            self.model,
            model_id=lock_payload["caption"]["model_id"],
            revision=self.model_revision,
        )
        self.snapshot_manifest = root / "approved_caption_snapshot.manifest.json"
        write_json(self.snapshot_manifest, snapshot_manifest)
        if approve_snapshot:
            lock_payload["caption"]["snapshot_approval"] = {
                "status": "owner_approved",
                "approval_basis": "synthetic test fixture approval",
                "manifest_role": self.snapshot_manifest.name,
                "manifest_sha256": sha256_file(self.snapshot_manifest),
                "tree_sha256": snapshot_manifest["tree_sha256"],
                "file_count": snapshot_manifest["file_count"],
                "symlink_file_count": snapshot_manifest["symlink_file_count"],
                "total_bytes": snapshot_manifest["total_bytes"],
                "symlink_policy": SNAPSHOT_SYMLINK_POLICY,
            }
        else:
            lock_payload["caption"]["snapshot_approval"] = {
                "status": "pending_owner_review",
                "approval_basis": None,
                "manifest_role": None,
                "manifest_sha256": None,
                "tree_sha256": None,
                "file_count": None,
                "symlink_file_count": None,
                "total_bytes": None,
                "symlink_policy": SNAPSHOT_SYMLINK_POLICY,
            }
        self.lock = root / "official_sources.lock.json"
        write_json(self.lock, lock_payload)
        write_adapter(self.adapter, self.counter, mode=adapter_mode)

        candidate_rows = [
            {
                "pipeline_release": PIPELINE_RELEASE,
                "release_id": RELEASE_ID,
                "shard_id": SHARD_ID,
                "clip_id": clip_id,
                "video_id": video_id,
                "predicted_work_bytes": 1,
                "release_order": index,
                "source_order_in_shard": index,
            }
            for index, (clip_id, video_id) in enumerate(
                zip(self.clip_ids, self.video_ids, strict=True), start=1
            )
        ]
        write_jsonl(self.candidates, candidate_rows)
        prior_ledger = self.plan_root / "prior_source_ledger.json"
        write_json(
            prior_ledger,
            {
                "schema_version": 1,
                "pipeline_release": PIPELINE_RELEASE,
                "current_release_id": RELEASE_ID,
                "clip_ids": [],
                "video_ids": [],
                "clip_count": 0,
                "source_count": 0,
                "prior_release_plans": [],
            },
        )
        selected_count = len(candidate_rows)
        plan = {
            "schema_version": 1,
            "status": "planned",
            "pipeline_release": PIPELINE_RELEASE,
            "release_id": RELEASE_ID,
            "pipeline_contract_sha256": sha256_file(self.contract),
            "official_sources_lock_sha256": sha256_file(self.lock),
            "target_clips": selected_count,
            "minimum_clips": selected_count,
            "maximum_clips": selected_count,
            "selected_clip_count": selected_count,
            "selected_source_count": selected_count,
            "prior_source_ledger": prior_ledger.relative_to(self.plan_root).as_posix(),
            "prior_source_ledger_sha256": sha256_file(prior_ledger),
            "prior_release_plan_count": 0,
            "prior_release_plans": [],
            "shard_policy": {
                "max_clips": selected_count,
                "max_sources": selected_count,
                "max_predicted_work_bytes": 1073741824,
            },
            "shard_count": 1,
            "shards": [
                {
                    "shard_id": SHARD_ID,
                    "manifest": self.candidates.relative_to(self.plan_root).as_posix(),
                    "manifest_sha256": sha256_file(self.candidates),
                    "clip_count": selected_count,
                    "source_count": selected_count,
                    "video_ids": self.video_ids,
                    "predicted_work_bytes": selected_count,
                }
            ],
            "payload_operations": [],
            "publish_mode": "disabled",
            "cleanup_mode": "disabled",
        }
        write_json(self.release_plan, plan)

        bundle = load_pipeline_bundle(self.contract, self.lock)
        plan_identity = validate_release_plan(
            self.release_plan,
            self.candidates,
            PIPELINE_RELEASE,
            RELEASE_ID,
            SHARD_ID,
            bundle["contract_sha256"],
            bundle["official_lock_sha256"],
            bundle["contract"],
        )
        bind_workspace_identity(
            self.workspace,
            {
                "schema_version": 1,
                "pipeline_release": PIPELINE_RELEASE,
                "release_id": RELEASE_ID,
                "shard_id": SHARD_ID,
                "pipeline_contract_sha256": bundle["contract_sha256"],
                "official_sources_lock_sha256": bundle["official_lock_sha256"],
                **plan_identity,
            },
        )

        physical_contract = {
            "input_eye": "left",
            "width": 832,
            "height": 480,
            "fps": 16,
            "frames": 81,
        }
        canonical_manifest_sha256 = "a" * 64
        qa_manifest_sha256 = "b" * 64
        accepted_rows = []
        for candidate in (candidate_rows[index] for index in accepted_indices):
            clip_id = candidate["clip_id"]
            pair = (
                self.workspace
                / "artifacts"
                / "canonical_832x480_16fps_81f"
                / "pairs"
                / clip_id
            )
            pair.mkdir(parents=True)
            eyes = {}
            for eye in ("left", "right"):
                media = pair / f"{eye}.mp4"
                media.write_bytes(
                    f"synthetic physical-81 {eye} media for {clip_id}\n".encode()
                )
                eyes[eye] = {
                    "role": media.relative_to(self.workspace).as_posix(),
                    "size": media.stat().st_size,
                    "sha256": sha256_file(media),
                }
            accepted_rows.append(
                {
                    "schema_version": 1,
                    "pipeline_release": PIPELINE_RELEASE,
                    "release_id": RELEASE_ID,
                    "shard_id": SHARD_ID,
                    "clip_id": clip_id,
                    "video_id": candidate["video_id"],
                    "status": "accepted",
                    "physical_contract": physical_contract,
                    "candidate_manifest_sha256": sha256_file(self.candidates),
                    "canonical_manifest_sha256": canonical_manifest_sha256,
                    "qa_manifest_sha256": qa_manifest_sha256,
                    "canonical_left": eyes["left"],
                    "canonical_right": eyes["right"],
                }
            )
        write_jsonl(self.upstream_manifest, accepted_rows)
        write_json(
            self.upstream_gate,
            {
                "schema_version": 1,
                "stage": "qa_reviewed",
                "status": "pass",
                "pipeline_release": PIPELINE_RELEASE,
                "release_id": RELEASE_ID,
                "shard_id": SHARD_ID,
                "selected_count": selected_count,
                "reviewed_count": selected_count,
                "accepted_count": len(accepted_rows),
                "rejected_count": selected_count - len(accepted_rows),
                "unresolved_count": 0,
                "physical_contract": physical_contract,
                "candidate_manifest_sha256": sha256_file(self.candidates),
                "accepted_manifest_sha256": sha256_file(self.upstream_manifest),
                "canonical_manifest_sha256": canonical_manifest_sha256,
                "qa_manifest_sha256": qa_manifest_sha256,
                "pipeline_contract_sha256": sha256_file(self.contract),
                "official_sources_lock_sha256": sha256_file(self.lock),
                "release_plan_sha256": sha256_file(self.release_plan),
                "shard_manifest_sha256": sha256_file(self.candidates),
            },
        )

    @property
    def dataset_root(self) -> Path:
        return self.workspace / "artifacts" / "caption_81f_dataset"

    def common(self, program: Path) -> list[str]:
        return [
            sys.executable,
            str(program),
            "--candidates",
            str(self.candidates),
            "--upstream-manifest",
            str(self.upstream_manifest),
            "--upstream-gate",
            str(self.upstream_gate),
            "--release-plan",
            str(self.release_plan),
            "--workspace",
            str(self.workspace),
            "--release-id",
            RELEASE_ID,
            "--shard-id",
            SHARD_ID,
            "--expected-clips",
            str(len(self.accepted_ids)),
            "--caption-python",
            sys.executable,
            "--caption-tool",
            str(self.adapter),
            "--model-snapshot",
            str(self.model),
            "--ffmpeg",
            str(self.ffmpeg),
            "--ffprobe",
            str(self.ffprobe),
            "--pipeline-contract",
            str(self.contract),
            "--official-sources-lock",
            str(self.lock),
        ]

    def caption_command(self) -> list[str]:
        return self.common(CAPTION) + [
            "--worker-id",
            "test-worker",
            "--caption-timeout-seconds",
            "30",
        ]

    def gate_command(self) -> list[str]:
        return self.common(GATE)


class Caption81FE2ETests(unittest.TestCase):
    def run_command(
        self, command: list[str], expected: int = 0
    ) -> subprocess.CompletedProcess[str]:
        completed = subprocess.run(
            command,
            cwd=MODULE_ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(
            completed.returncode,
            expected,
            f"command={command}\nstdout={completed.stdout}\nstderr={completed.stderr}",
        )
        return completed

    def test_caption_main_rejects_pending_snapshot_before_adapter_load(self):
        with tempfile.TemporaryDirectory(prefix="caption-e2e-pending-snapshot-") as directory:
            fixture = CaptionFixture(Path(directory), approve_snapshot=False)
            failed = self.run_command(fixture.caption_command(), expected=1)
            self.assertIn("not owner-approved", failed.stderr)
            self.assertFalse(fixture.counter.exists())

    @staticmethod
    def jsonl(path: Path) -> list[dict[str, object]]:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def assert_no_published_payload(self, fixture: CaptionFixture) -> None:
        self.assertFalse(
            (fixture.workspace / "manifests" / "caption_manifest.jsonl").exists()
        )
        for clip_id in fixture.accepted_ids:
            self.assertFalse((fixture.dataset_root / "left" / f"{clip_id}.mp4").exists())
            self.assertFalse((fixture.dataset_root / "right" / f"{clip_id}.mp4").exists())
            self.assertFalse((fixture.dataset_root / "right" / f"{clip_id}.txt").exists())

    def test_success_is_one_batch_idempotent_and_gate_passes_accepted_subset(self):
        with tempfile.TemporaryDirectory(prefix="caption-e2e-pass-") as directory:
            fixture = CaptionFixture(Path(directory))
            first = self.run_command(fixture.caption_command())
            summary = json.loads(first.stdout)
            self.assertEqual(summary["selected_count"], 3)
            self.assertEqual(summary["accepted_input_count"], 2)
            self.assertEqual(summary["rejected_upstream_count"], 1)
            self.assertEqual(summary["batch_process_count"], 1)
            self.assertEqual(fixture.counter.read_text(encoding="utf-8"), "1")
            self.run_command(fixture.caption_command())
            self.assertEqual(fixture.counter.read_text(encoding="utf-8"), "1")

            gate = json.loads(self.run_command(fixture.gate_command()).stdout)
            self.assertEqual(
                (gate["selected_count"], gate["accepted_count"], gate["rejected_count"]),
                (3, 2, 1),
            )
            self.assertEqual(gate["caption_count"], 2)
            self.assertEqual(gate["dataset_view"]["accepted_stem_count"], 2)
            self.assertFalse((fixture.dataset_root / "right" / "cache").exists())

            compact_path = fixture.workspace / "manifests" / "caption_manifest.jsonl"
            compact = self.jsonl(compact_path)
            self.assertEqual(
                compact,
                [
                    {"stem": clip_id, "domain_label": "parallel"}
                    for clip_id in fixture.accepted_ids
                ],
            )
            self.assertNotIn(str(fixture.root), compact_path.read_text(encoding="utf-8"))
            audit = self.jsonl(
                fixture.workspace / "manifests" / "caption_audit_manifest.jsonl"
            )
            self.assertEqual([row["clip_id"] for row in audit], fixture.accepted_ids)
            self.assertEqual(audit[0]["sampled_frame_indices"][0], 0)
            self.assertEqual(audit[0]["sampled_frame_indices"][-1], 80)
            for clip_id in fixture.accepted_ids:
                for eye in ("left", "right"):
                    canonical = (
                        fixture.workspace
                        / "artifacts"
                        / "canonical_832x480_16fps_81f"
                        / "pairs"
                        / clip_id
                        / f"{eye}.mp4"
                    )
                    view = fixture.dataset_root / eye / f"{clip_id}.mp4"
                    self.assertTrue(os.path.samefile(canonical, view))
                self.assertTrue((fixture.dataset_root / "right" / f"{clip_id}.txt").is_file())
            for clip_id in fixture.rejected_ids:
                self.assertFalse((fixture.dataset_root / "left" / f"{clip_id}.mp4").exists())
                self.assertFalse((fixture.dataset_root / "right" / f"{clip_id}.mp4").exists())
                self.assertFalse((fixture.dataset_root / "right" / f"{clip_id}.txt").exists())

    def test_adapter_exit_is_preserved_once_and_same_workspace_cannot_retry(self):
        with tempfile.TemporaryDirectory(prefix="caption-e2e-fail-") as directory:
            fixture = CaptionFixture(Path(directory), adapter_mode="exit")
            first = self.run_command(fixture.caption_command(), expected=1)
            self.assertIn("caption adapter exited 17", first.stderr)
            self.assertEqual(fixture.counter.read_text(encoding="utf-8"), "1")
            batch_failures = list(
                (fixture.workspace / "receipts" / "caption_batch_failures").glob("*.json")
            )
            clip_failures = list(
                (fixture.workspace / "receipts" / "caption_failures").rglob("*.json")
            )
            self.assertEqual(len(batch_failures), 1)
            self.assertEqual(len(clip_failures), 2)
            batch_failure = json.loads(batch_failures[0].read_text(encoding="utf-8"))
            self.assertIn(
                b"injected caption failure",
                base64.b64decode(
                    batch_failure["adapter_execution_evidence"]["stderr_base64"]
                ),
            )
            batch_ref = clip_failures[0]
            self.assertIn(
                "caption_batch_failures",
                json.loads(batch_ref.read_text(encoding="utf-8"))["batch_failure"]["role"],
            )
            self.assert_no_published_payload(fixture)
            connection = sqlite3.connect(fixture.workspace / "state.sqlite3")
            try:
                statuses = connection.execute(
                    "SELECT status FROM item_state WHERE stage='caption_81f' ORDER BY item_id"
                ).fetchall()
            finally:
                connection.close()
            self.assertEqual(statuses, [("failed",), ("failed",)])
            second = self.run_command(fixture.caption_command(), expected=1)
            self.assertIn("prior caption failure evidence exists", second.stderr)
            self.assertEqual(fixture.counter.read_text(encoding="utf-8"), "1")

    def test_wrong_order_missing_and_partial_batch_fail_closed(self):
        for mode, expected_error in (
            ("reverse", "batch_position"),
            ("missing", "result count mismatch"),
            ("partial_exit", "caption adapter exited 19"),
        ):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory(
                prefix=f"caption-e2e-{mode}-"
            ) as directory:
                fixture = CaptionFixture(Path(directory), adapter_mode=mode)
                failed = self.run_command(fixture.caption_command(), expected=1)
                self.assertIn(expected_error, failed.stderr)
                self.assertEqual(fixture.counter.read_text(encoding="utf-8"), "1")
                self.assert_no_published_payload(fixture)
                batch_failure = next(
                    (fixture.workspace / "receipts" / "caption_batch_failures").glob("*.json")
                )
                payload = json.loads(batch_failure.read_text(encoding="utf-8"))
                evidence = payload["adapter_execution_evidence"]
                if mode == "partial_exit":
                    self.assertGreater(evidence["stdout_size"], 0)
                    self.assertIn(
                        b"injected partial batch failure",
                        base64.b64decode(evidence["stderr_base64"]),
                    )

    def test_unreceipted_preexisting_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory(prefix="caption-e2e-fresh-") as directory:
            fixture = CaptionFixture(Path(directory))
            rogue = fixture.dataset_root / "right" / f"{fixture.clip_id}.txt"
            rogue.parent.mkdir(parents=True)
            rogue.write_text("owner data that must remain\n", encoding="utf-8")
            failed = self.run_command(fixture.caption_command(), expected=1)
            self.assertIn("partial caption outputs already exist", failed.stderr)
            self.assertEqual(rogue.read_text(encoding="utf-8"), "owner data that must remain\n")
            self.assertFalse(fixture.counter.exists())
            self.assertFalse((fixture.workspace / "manifests" / "caption_manifest.jsonl").exists())

    def test_gate_rejects_tampered_caption_and_absolute_audit_path(self):
        with tempfile.TemporaryDirectory(prefix="caption-e2e-tamper-") as directory:
            fixture = CaptionFixture(Path(directory))
            self.run_command(fixture.caption_command())
            caption = fixture.dataset_root / "right" / f"{fixture.clip_id}.txt"
            caption.write_text("tampered caption\n", encoding="utf-8")
            tampered = self.run_command(fixture.gate_command(), expected=1)
            self.assertIn("caption output hash/size mismatch", tampered.stderr)

        with tempfile.TemporaryDirectory(prefix="caption-e2e-path-") as directory:
            fixture = CaptionFixture(Path(directory))
            self.run_command(fixture.caption_command())
            manifest = fixture.workspace / "manifests" / "caption_audit_manifest.jsonl"
            rows = self.jsonl(manifest)
            rows[0]["debug_path"] = "C:\\machine\\caption.json"
            write_jsonl(manifest, rows)
            nonportable = self.run_command(fixture.gate_command(), expected=1)
            self.assertIn("absolute machine path", nonportable.stderr)


if __name__ == "__main__":
    unittest.main()
