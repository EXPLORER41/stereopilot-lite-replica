from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock


TEST_ROOT = Path(__file__).resolve().parent
MODULE_ROOT = TEST_ROOT.parent
sys.path.insert(0, str(TEST_ROOT))
sys.path.insert(0, str(MODULE_ROOT))

import compare_rectifier_outputs as compare  # noqa: E402
from site_contract_fixture import render_site_contract  # noqa: E402


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


class FakeDecoder:
    def __init__(self, payload: bytes) -> None:
        self.stdout = io.BytesIO(payload)
        self.stderr = io.BytesIO()

    def wait(self) -> int:
        return 0


class RectifierComparisonTests(unittest.TestCase):
    maxDiff = None

    def test_manifest_and_template_paths_cannot_escape_root(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rectifier-compare-path-") as directory:
            root = Path(directory)
            input_root = root / "reference"
            input_root.mkdir()
            outside = root / "outside.mp4"
            outside.write_bytes(b"outside")
            row = {"clip_id": "clip-1", "video_id": "video-1"}

            row["reference_left_path"] = "../outside.mp4"
            with self.assertRaisesRegex(RuntimeError, "escapes run workspace"):
                compare.resolve_path(
                    row, "reference", "left", input_root.resolve(), "{clip_id}.mp4"
                )

            del row["reference_left_path"]
            with self.assertRaisesRegex(RuntimeError, "escapes run workspace"):
                compare.resolve_path(
                    row,
                    "reference",
                    "left",
                    input_root.resolve(),
                    "../outside.mp4",
                )

            row["clip_id"] = "../unsafe"
            with self.assertRaisesRegex(RuntimeError, "unsafe clip_id"):
                compare.resolve_path(
                    row, "reference", "left", input_root.resolve(), "{clip_id}.mp4"
                )

    def test_exact_rgb_pixels_and_pts_drive_pass_fail(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rectifier-compare-pixels-") as directory:
            root = Path(directory)
            reference = root / "reference.mp4"
            candidate = root / "candidate.mp4"
            reference.write_bytes(b"reference-container")
            candidate.write_bytes(b"candidate-container")
            info = {
                "width": 1,
                "height": 1,
                "fps": "1",
                "frames": 1,
                "pix_fmt": "yuv420p",
                "codec_name": "h264",
                "time_base": "1",
                "pts": ["0"],
            }

            with mock.patch.object(compare, "video_info", return_value=info), mock.patch.object(
                compare,
                "start_rgb_decoder",
                side_effect=[FakeDecoder(b"\x01\x02\x03"), FakeDecoder(b"\x01\x02\x03")],
            ):
                exact = compare.compare_video_pair(
                    reference, candidate, "ffmpeg", "ffprobe", 1, 1, 1, Fraction(1)
                )
            self.assertTrue(exact["decoded_exact"])
            self.assertEqual(exact["exact_frame_count"], 1)

            with mock.patch.object(compare, "video_info", return_value=info), mock.patch.object(
                compare,
                "start_rgb_decoder",
                side_effect=[FakeDecoder(b"\x01\x02\x03"), FakeDecoder(b"\x01\x02\x04")],
            ), mock.patch.object(compare, "windowed_ssim_rgb", return_value=0.9):
                mismatch = compare.compare_video_pair(
                    reference, candidate, "ffmpeg", "ffprobe", 1, 1, 1, Fraction(1)
                )
            self.assertFalse(mismatch["decoded_exact"])
            self.assertEqual(mismatch["exact_frame_count"], 0)
            self.assertGreater(mismatch["max_abs_diff"], 0)

            bad_pts = dict(info, pts=["1"])
            with mock.patch.object(
                compare, "video_info", side_effect=[info, bad_pts]
            ):
                with self.assertRaisesRegex(RuntimeError, "PTS grid mismatch"):
                    compare.compare_video_pair(
                        reference,
                        candidate,
                        "ffmpeg",
                        "ffprobe",
                        1,
                        1,
                        1,
                        Fraction(1),
                    )

    def test_report_binds_inputs_without_absolute_machine_paths_and_is_immutable(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rectifier-compare-report-") as directory:
            root = Path(directory)
            reference_root = root / "reference"
            candidate_root = root / "candidate"
            for arm in (reference_root, candidate_root):
                clip_root = arm / "clip-1"
                clip_root.mkdir(parents=True)
                (clip_root / "clip-1-left_rectified.mp4").write_bytes(b"left")
                (clip_root / "clip-1-right_rectified.mp4").write_bytes(b"right")
            manifest = root / "selection.json"
            manifest.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "required_native_frames_per_eye": 199,
                        "required_native_fps": 30,
                        "required_shape": [480, 832, 3],
                        "clips": [
                            {
                                "clip_id": "clip-1",
                                "video_id": "video-1",
                                "selection_class": "clean",
                            }
                        ],
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            reference_code = root / "official_rectifier.py"
            candidate_code = root / "candidate_rectifier.py"
            reference_code.write_text("# official\n", encoding="utf-8")
            candidate_code.write_text("# candidate\n", encoding="utf-8")
            shared_utils = root / "utils.py"
            shared_utils.write_text("# shared utils\n", encoding="utf-8")
            generation_evidence = root / "generation_receipt.json"
            generation_evidence.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "run_id": "synthetic-run-1",
                        "status": "generated",
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            lock_payload = json.loads(
                (MODULE_ROOT / "config" / "official_sources.lock.json").read_text(
                    encoding="utf-8"
                )
            )
            sha256 = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
            lock_payload["rectification"]["approved_implementations"][0][
                "script_sha256"
            ] = sha256(reference_code)
            lock_payload["rectification"]["approved_implementations"][1][
                "script_sha256"
            ] = sha256(candidate_code)
            lock_payload["rectification"]["completed_equivalence_gates"][0][
                "script_sha256"
            ] = sha256(candidate_code)
            lock_payload["pilot_baseline"]["rectify_stereopilot_py_sha256"] = (
                sha256(candidate_code)
            )
            lock_payload["pilot_baseline"]["utils_py_sha256"] = sha256(shared_utils)
            lock_payload["rectification"]["approved_implementations"][1][
                "approval_scope"
            ]["shared_utils_sha256"] = sha256(shared_utils)
            test_lock = root / "official_sources.lock.json"
            test_lock.write_text(
                json.dumps(lock_payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            output = root / "reports" / "comparison.json"
            contract, _ = render_site_contract(root / "site-contract")
            fake_ffmpeg = compare.file_identity(
                Path(sys.executable), "ffmpeg_decoder"
            )
            fake_ffmpeg["version_first_line"] = "fake ffmpeg version"
            fake_ffprobe = compare.file_identity(
                Path(sys.executable), "ffprobe_structure_probe"
            )
            fake_ffprobe["version_first_line"] = "fake ffprobe version"
            fake_result = {
                "decoded_exact": True,
                "reference_input": {
                    "role": "reference_rectifier_output",
                    "size": 4,
                    "sha256": "1" * 64,
                },
                "candidate_input": {
                    "role": "candidate_rectifier_output",
                    "size": 4,
                    "sha256": "2" * 64,
                },
            }
            argv = [
                "compare_rectifier_outputs.py",
                "--manifest",
                str(manifest),
                "--reference-root",
                str(reference_root),
                "--candidate-root",
                str(candidate_root),
                "--output",
                str(output),
                "--reference-code",
                str(reference_code),
                "--candidate-code",
                str(candidate_code),
                "--shared-utils",
                str(shared_utils),
                "--generation-evidence",
                str(generation_evidence),
                "--pipeline-contract",
                str(contract),
                "--official-sources-lock",
                str(test_lock),
                "--expected-clips",
                "1",
            ]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(
                compare,
                "resolve_tool",
                side_effect=[
                    (Path(sys.executable), fake_ffmpeg),
                    (Path(sys.executable), fake_ffprobe),
                ],
            ), mock.patch.object(
                compare, "compare_video_pair", return_value=fake_result
            ), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(compare.main(), 0)

            report = json.loads(output.read_text(encoding="utf-8"))
            serialized = json.dumps(report, sort_keys=True)
            self.assertNotIn(str(root), serialized)
            self.assertEqual(report["schema_version"], 3)
            self.assertEqual(report["status"], "pass")
            self.assertEqual(report["manifest"]["role"], "comparison_manifest")
            self.assertEqual(report["reference_code"]["role"], "reference_rectifier_code")
            self.assertEqual(report["candidate_code"]["role"], "candidate_rectifier_code")
            self.assertEqual(report["shared_utils"]["role"], "shared_rectifier_utils")
            self.assertEqual(
                report["generation_evidence"]["role"],
                "rectifier_generation_evidence",
            )
            self.assertEqual(report["generation_run_id"], "synthetic-run-1")
            self.assertEqual(len(report["pipeline_contract"]["sha256"]), 64)
            self.assertEqual(len(report["official_sources_lock"]["sha256"]), 64)

            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(
                io.StringIO()
            ):
                with self.assertRaisesRegex(RuntimeError, "already exists"):
                    compare.main()

    def test_reference_and_candidate_code_are_required_and_must_exist(self) -> None:
        with mock.patch.object(sys, "argv", ["compare_rectifier_outputs.py"]), contextlib.redirect_stderr(
            io.StringIO()
        ):
            with self.assertRaises(SystemExit) as raised:
                compare.main()
        self.assertEqual(raised.exception.code, 2)

        with tempfile.TemporaryDirectory(prefix="rectifier-compare-code-") as directory:
            root = Path(directory)
            reference_root = root / "reference"
            candidate_root = root / "candidate"
            reference_root.mkdir()
            candidate_root.mkdir()
            manifest = root / "selection.jsonl"
            write_jsonl(manifest, [{"clip_id": "clip-1", "video_id": "video-1"}])
            existing_code = root / "candidate.py"
            existing_code.write_text("# candidate\n", encoding="utf-8")
            shared_utils = root / "utils.py"
            shared_utils.write_text("# utils\n", encoding="utf-8")
            generation_evidence = root / "generation.json"
            generation_evidence.write_text(
                '{"schema_version":1,"run_id":"synthetic-run","status":"generated"}\n',
                encoding="utf-8",
            )
            contract, _ = render_site_contract(root / "site-contract")
            argv = [
                "compare_rectifier_outputs.py",
                "--manifest",
                str(manifest),
                "--reference-root",
                str(reference_root),
                "--candidate-root",
                str(candidate_root),
                "--output",
                str(root / "report.json"),
                "--reference-code",
                str(root / "missing.py"),
                "--candidate-code",
                str(existing_code),
                "--shared-utils",
                str(shared_utils),
                "--generation-evidence",
                str(generation_evidence),
                "--pipeline-contract",
                str(contract),
                "--expected-clips",
                "1",
            ]
            with mock.patch.object(sys, "argv", argv):
                with self.assertRaises(FileNotFoundError):
                    compare.main()


if __name__ == "__main__":
    unittest.main()
