from __future__ import annotations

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
from contextlib import closing
from fractions import Fraction
from pathlib import Path


MODULE_ROOT = Path(__file__).resolve().parents[1]
CANONICALIZE = MODULE_ROOT / "canonicalize_81f.py"
GATE = MODULE_ROOT / "check_canonical_gate.py"
OFFICIAL_LOCK = MODULE_ROOT / "config" / "official_sources.lock.json"
PIPELINE_RELEASE = "stereo4d-prod-v1"
RELEASE_ID = "synthetic-r01"
SHARD_ID = "synthetic-shard-0001"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def write_test_contract(path: Path, protected_root: Path) -> None:
    """Write a one-clip contract that preserves all production invariants."""

    protected_literal = json.dumps(protected_root.resolve().as_posix())
    path.write_text(
        textwrap.dedent(
            f"""
            schema_version = 1
            pipeline_release = "{PIPELINE_RELEASE}"
            dataset_label = "StereoPilot-compatible Stereo4D synthetic test"
            source_group_key = "video_id"

            [release]
            target_accepted_clips = 1
            minimum_accepted_clips = 1
            maximum_accepted_clips = 1

            [sharding]
            max_clips = 1
            max_sources = 1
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


def write_test_official_lock(path: Path) -> None:
    """Extend a temporary copy; never weaken or edit the production lock."""

    payload = json.loads(OFFICIAL_LOCK.read_text(encoding="utf-8"))
    approved = payload.setdefault("rectification", {}).setdefault(
        "approved_implementations", []
    )
    approved.append(
        {
            "implementation_id": "synthetic-test-rectifier",
            "code_revision": "b" * 40,
            "script_sha256": "a" * 64,
            "approval_basis": "synthetic-test-only",
        }
    )
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def write_release_plan(
    path: Path,
    shard_manifest: Path,
    pipeline_contract: Path,
    official_sources_lock: Path,
    video_id: str,
) -> None:
    payload = {
        "schema_version": 1,
        "status": "planned",
        "pipeline_release": PIPELINE_RELEASE,
        "release_id": RELEASE_ID,
        "pipeline_contract_sha256": sha256_file(pipeline_contract),
        "official_sources_lock_sha256": sha256_file(official_sources_lock),
        "target_clips": 1,
        "minimum_clips": 1,
        "maximum_clips": 1,
        "selected_clip_count": 1,
        "selected_source_count": 1,
        "shard_policy": {
            "max_clips": 1,
            "max_sources": 1,
            "max_predicted_work_bytes": 1073741824,
        },
        "shard_count": 1,
        "shards": [
            {
                "shard_id": SHARD_ID,
                "manifest": shard_manifest.relative_to(path.parent).as_posix(),
                "manifest_sha256": sha256_file(shard_manifest),
                "clip_count": 1,
                "source_count": 1,
                "video_ids": [video_id],
                "predicted_work_bytes": 1,
            }
        ],
        "payload_operations": [],
        "publish_mode": "disabled",
        "cleanup_mode": "disabled",
    }
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def discover_ffmpeg() -> Path | None:
    command = shutil.which("ffmpeg")
    if command:
        return Path(command)
    try:
        import imageio_ffmpeg

        return Path(imageio_ffmpeg.get_ffmpeg_exe())
    except (ImportError, RuntimeError):
        return None


def make_ffprobe_shim(root: Path, ffmpeg: Path) -> Path:
    """Build the ffprobe subset needed by this synthetic transaction test."""

    helper = root / "ffprobe_shim.py"
    helper.write_text(
        textwrap.dedent(
            f"""
            import json
            import re
            import subprocess
            import sys
            from pathlib import Path

            FFMPEG = {str(ffmpeg)!r}

            if "-version" in sys.argv[1:]:
                completed = subprocess.run(
                    [FFMPEG, "-version"], check=True, capture_output=True, text=True
                )
                print(completed.stdout, end="")
                raise SystemExit(0)

            source = Path(sys.argv[-1])
            show_frames = "-show_frames" in sys.argv[1:]
            command = [
                FFMPEG,
                "-hide_banner",
                "-loglevel",
                "info",
                "-i",
                str(source),
            ]
            command += ["-vf", "showinfo"]
            command += ["-map", "0:v:0", "-an", "-sn", "-dn", "-f", "null", "-"]
            completed = subprocess.run(command, check=True, capture_output=True, text=True)
            stderr = completed.stderr.replace("\\r", "\\n")

            time_base_match = re.search(
                r"config in time_base:\\s*([0-9]+/[0-9]+)", stderr
            )
            if not time_base_match:
                raise RuntimeError("test ffprobe shim could not parse showinfo time_base")
            time_base = time_base_match.group(1)

            if show_frames:
                matches = re.findall(
                    r"Parsed_showinfo[^\\]]*\\]\\s+n:\\s*(\\d+).*?pts:\\s*(-?\\d+)\\s+pts_time:",
                    stderr,
                )
                if not matches:
                    raise RuntimeError("test ffprobe shim could not parse showinfo PTS")
                frames = [
                    {{"best_effort_timestamp": pts}}
                    for _, pts in sorted(matches, key=lambda item: int(item[0]))
                ]
                print(json.dumps({{
                    "streams": [{{"time_base": time_base}}],
                    "frames": frames,
                }}))
                raise SystemExit(0)

            stream_lines = [
                line for line in stderr.splitlines()
                if "Stream #0:0" in line and "Video:" in line
            ]
            if not stream_lines:
                raise RuntimeError("test ffprobe shim could not find input video stream")
            stream_line = stream_lines[0]
            match = re.search(
                r"Video:\\s*([A-Za-z0-9_]+).*?,\\s*(yuv[A-Za-z0-9]+).*?,\\s*(\\d+)x(\\d+).*?(\\d+(?:\\.\\d+)?)\\s+fps",
                stream_line,
            )
            if not match:
                raise RuntimeError(f"test ffprobe shim could not parse stream: {{stream_line}}")
            codec, pix_fmt, width, height, fps_text = match.groups()
            frame_counts = [int(value) for value in re.findall(r"frame=\\s*(\\d+)", stderr)]
            if not frame_counts:
                raise RuntimeError("test ffprobe shim could not parse decoded frame count")
            frames = frame_counts[-1]
            fps_value = float(fps_text)
            fps_fraction = f"{{int(fps_value)}}/1" if fps_value.is_integer() else fps_text
            payload = {{
                "streams": [{{
                    "codec_name": codec,
                    "pix_fmt": pix_fmt,
                    "width": int(width),
                    "height": int(height),
                    "r_frame_rate": fps_fraction,
                    "avg_frame_rate": fps_fraction,
                    "nb_frames": str(frames),
                    "nb_read_frames": str(frames),
                    "duration": str(frames / fps_value),
                    "time_base": time_base,
                }}],
                "format": {{
                    "duration": str(frames / fps_value),
                    "size": str(source.stat().st_size),
                    "nb_streams": 1,
                }},
            }}
            print(json.dumps(payload))
            """
        ).lstrip(),
        encoding="utf-8",
    )
    if os.name == "nt":
        wrapper = root / "ffprobe-test.cmd"
        wrapper.write_text(
            f'@echo off\n"{sys.executable}" "{helper}" %*\n', encoding="utf-8"
        )
    else:
        wrapper = root / "ffprobe-test"
        wrapper.write_text(
            f'#!/bin/sh\nexec "{sys.executable}" "{helper}" "$@"\n', encoding="utf-8"
        )
        wrapper.chmod(0o755)
    return wrapper


def probe_pts(path: Path, ffprobe: Path) -> list[str]:
    completed = subprocess.run(
        [
            str(ffprobe),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_frames",
            "-show_entries",
            "stream=time_base",
            "-show_entries",
            "frame=best_effort_timestamp",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    streams = payload.get("streams", [])
    if len(streams) != 1:
        raise RuntimeError(f"expected one stream in test PTS probe: {path}")
    time_base = Fraction(streams[0]["time_base"])
    if time_base <= 0:
        raise RuntimeError(f"invalid time_base in test PTS probe: {path}")
    return [
        str(Fraction(int(frame["best_effort_timestamp"])) * time_base)
        for frame in payload["frames"]
    ]


def rectified_eye_record(path: Path, ffprobe: Path) -> dict[str, object]:
    pts = probe_pts(path, ffprobe)
    return {
        "path": str(path),
        "size": path.stat().st_size,
        "sha256": sha256_file(path),
        "decoded_frames": len(pts),
        "pts_sha256": hashlib.sha256("\n".join(pts).encode("ascii")).hexdigest(),
        "first_pts": pts[0],
        "last_pts": pts[-1],
    }


class CanonicalE2ETests(unittest.TestCase):
    maxDiff = None

    def run_checked(
        self, command: list[str], *, expected: int = 0
    ) -> subprocess.CompletedProcess[str]:
        completed = subprocess.run(
            command,
            cwd=MODULE_ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=240,
        )
        self.assertEqual(
            completed.returncode,
            expected,
            f"command: {command}\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}",
        )
        return completed

    def test_synthetic_canonical_gate_recovery_idempotency_and_fail_closed(self):
        ffmpeg = discover_ffmpeg()
        if ffmpeg is None:
            self.skipTest("no local ffmpeg binary")

        with tempfile.TemporaryDirectory(prefix="stereo4d-canonical-e2e-") as directory:
            root = Path(directory)
            real_ffprobe = shutil.which("ffprobe")
            ffprobe = Path(real_ffprobe) if real_ffprobe else make_ffprobe_shim(root, ffmpeg)

            inputs = root / "synthetic_inputs"
            inputs.mkdir()
            left = inputs / "left_rectified.mp4"
            right = inputs / "right_rectified.mp4"
            for source_filter, destination in (
                ("testsrc2=size=832x480:rate=30:duration=6", left),
                ("smptebars=size=832x480:rate=30:duration=6", right),
            ):
                self.run_checked(
                    [
                        str(ffmpeg),
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        source_filter,
                        "-an",
                        "-c:v",
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        str(destination),
                    ]
                )

            clip_id = "synthetic-0001"
            video_id = "synthetic-source-0001"
            plan_root = root / "plan"
            candidates = plan_root / "shards" / f"{SHARD_ID}.jsonl"
            candidate_row = {
                "pipeline_release": PIPELINE_RELEASE,
                "release_id": RELEASE_ID,
                "shard_id": SHARD_ID,
                "clip_id": clip_id,
                "video_id": video_id,
                "predicted_work_bytes": 1,
                "release_order": 1,
                "source_order_in_shard": 1,
            }
            write_jsonl(candidates, [candidate_row])

            protected = root / "protected_evidence"
            protected.mkdir()
            pipeline_contract = root / "pipeline_contract.test.toml"
            write_test_contract(pipeline_contract, protected)
            official_sources_lock = root / "official_sources.test.lock.json"
            write_test_official_lock(official_sources_lock)
            release_plan = plan_root / "release_plan.json"
            write_release_plan(
                release_plan,
                candidates,
                pipeline_contract,
                official_sources_lock,
                video_id,
            )

            synthetic_npz = inputs / f"{clip_id}.npz"
            synthetic_npz.write_bytes(b"synthetic npz evidence\n")
            rectification_manifest = root / "rectification.jsonl"
            write_jsonl(
                rectification_manifest,
                [
                    {
                        "clip_id": clip_id,
                        "video_id": video_id,
                        "status": "verified_existing",
                        "official_code_revision": "b" * 40,
                        "rectifier_sha256": "a" * 64,
                        "npz": {
                            "path": str(synthetic_npz),
                            "raw_video_id": video_id,
                            "timestamp_count": 180,
                            "first_timestamp_us": 0,
                            "last_timestamp_us": 5_966_667,
                            "timestamp_span_us": 5_966_667,
                            "size": synthetic_npz.stat().st_size,
                            "sha256": sha256_file(synthetic_npz),
                        },
                        "left": rectified_eye_record(left, ffprobe),
                        "right": rectified_eye_record(right, ffprobe),
                    }
                ],
            )

            workspace = root / "workspace"
            canonical_root = (
                workspace / "artifacts" / "canonical_832x480_16fps_81f"
            )
            receipts_root = workspace / "receipts" / "canonical_81f"
            output_manifest = workspace / "manifests" / "canonical_manifest.jsonl"
            summary = workspace / "manifests" / "canonical_summary.json"
            state_db = workspace / "state.sqlite3"
            status_file = root / "canonical.exitcode"

            canonical_command = [
                sys.executable,
                str(CANONICALIZE),
                "--manifest",
                str(candidates),
                "--rectification-manifest",
                str(rectification_manifest),
                "--release-plan",
                str(release_plan),
                "--pipeline-contract",
                str(pipeline_contract),
                "--official-sources-lock",
                str(official_sources_lock),
                "--workspace",
                str(workspace),
                "--native-root",
                str(inputs),
                "--release-id",
                RELEASE_ID,
                "--shard-id",
                SHARD_ID,
                "--worker-id",
                "synthetic-test-worker",
                "--expected-clips",
                "1",
                "--ffmpeg",
                str(ffmpeg),
                "--ffprobe",
                str(ffprobe),
            ]
            first = self.run_checked(canonical_command)
            self.assertIn('"status": "complete"', first.stdout)
            status_file.write_text("0\n", encoding="utf-8")

            gate_command = [
                sys.executable,
                str(GATE),
                "--candidates",
                str(candidates),
                "--rectification-manifest",
                str(rectification_manifest),
                "--release-plan",
                str(release_plan),
                "--pipeline-contract",
                str(pipeline_contract),
                "--official-sources-lock",
                str(official_sources_lock),
                "--workspace",
                str(workspace),
                "--release-id",
                RELEASE_ID,
                "--shard-id",
                SHARD_ID,
                "--expected-clips",
                "1",
                "--status-file",
                str(status_file),
                "--ffmpeg",
                str(ffmpeg),
                "--ffprobe",
                str(ffprobe),
            ]
            gate = self.run_checked(gate_command)
            self.assertIn('"status": "pass"', gate.stdout)

            left_pair = canonical_root / "pairs" / clip_id / "left.mp4"
            right_pair = canonical_root / "pairs" / clip_id / "right.mp4"
            left_view = canonical_root / "left" / f"{clip_id}.mp4"
            right_view = canonical_root / "right" / f"{clip_id}.mp4"
            self.assertTrue(os.path.samefile(left_pair, left_view))
            self.assertTrue(os.path.samefile(right_pair, right_view))
            original_hashes = (sha256_file(left_pair), sha256_file(right_pair))
            original_manifest = output_manifest.read_bytes()
            original_summary = summary.read_bytes()

            # Simulate a crash after immutable outputs/receipt were committed but
            # before the running state transitioned to complete.
            with closing(sqlite3.connect(state_db)) as connection:
                attempt_id = connection.execute(
                    "SELECT attempt_id FROM item_state WHERE item_id=?", (clip_id,)
                ).fetchone()[0]
                connection.execute(
                    "UPDATE item_state SET status='running', finished_unix=NULL, "
                    "receipt_path=NULL WHERE item_id=?",
                    (clip_id,),
                )
                connection.execute(
                    "UPDATE attempt_history SET status='running', finished_unix=NULL, "
                    "receipt_path=NULL WHERE attempt_id=?",
                    (attempt_id,),
                )
                connection.commit()

            recovered = self.run_checked(canonical_command)
            self.assertIn('"status": "complete"', recovered.stdout)
            with closing(sqlite3.connect(state_db)) as connection:
                state = connection.execute(
                    "SELECT status, receipt_path FROM item_state WHERE item_id=?",
                    (clip_id,),
                ).fetchone()
            self.assertEqual(state[0], "complete")
            self.assertEqual(
                state[1],
                (receipts_root / f"{clip_id}.json")
                .relative_to(workspace)
                .as_posix(),
            )

            rerun = self.run_checked(canonical_command)
            self.assertIn('"status": "complete"', rerun.stdout)
            self.assertEqual(output_manifest.read_bytes(), original_manifest)
            self.assertEqual(summary.read_bytes(), original_summary)
            self.assertEqual(
                (sha256_file(left_pair), sha256_file(right_pair)), original_hashes
            )

            unexpected = canonical_root / "left" / "unexpected.txt"
            unexpected.write_text("synthetic gate failure injection\n", encoding="utf-8")
            rejected = subprocess.run(
                gate_command,
                cwd=MODULE_ROOT,
                check=False,
                capture_output=True,
                text=True,
                timeout=240,
            )
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("unexpected canonical-view entries", rejected.stderr)


if __name__ == "__main__":
    unittest.main()
