from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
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

import build_release_plan  # noqa: E402
import compare_canonical_outputs as compare  # noqa: E402
import downstream_evidence  # noqa: E402
from site_contract_fixture import render_site_contract  # noqa: E402


PIPELINE_RELEASE = "stereo4d-prod-v1"
RELEASE_ID = "canonical-compare-two"
RECTIFICATION_SHA256 = "3" * 64
FRAME_BYTES = compare.WIDTH * compare.HEIGHT * 3
ZERO_FRAME = bytes(FRAME_BYTES)
ONE_PIXEL_FRAME = b"\x01" + bytes(FRAME_BYTES - 1)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def json_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def expected_probe(*, bad_pts: bool = False) -> dict[str, object]:
    pts = [str(Fraction(index, 16)) for index in range(compare.FRAMES)]
    if bad_pts:
        pts[-1] = str(Fraction(81, 16))
    return {
        "width": compare.WIDTH,
        "height": compare.HEIGHT,
        "fps": str(compare.FPS),
        "frames": compare.FRAMES,
        "pts": pts,
        "pts_sha256": hashlib.sha256("\n".join(pts).encode("ascii")).hexdigest(),
    }


class GeneratedFrameStream:
    """Memory-bounded RGB24 stream with one optional differing pixel."""

    def __init__(self, mismatch_frame: int | None = None) -> None:
        self.frame_index = 0
        self.mismatch_frame = mismatch_frame

    def read(self, size: int = -1) -> bytes:
        if self.frame_index >= compare.FRAMES:
            return b""
        if size != FRAME_BYTES:
            raise AssertionError(f"unexpected decoder read size: {size}")
        current = self.frame_index
        self.frame_index += 1
        return ONE_PIXEL_FRAME if current == self.mismatch_frame else ZERO_FRAME


class FakeDecoder:
    def __init__(self, mismatch_frame: int | None = None) -> None:
        self.stdout = GeneratedFrameStream(mismatch_frame)
        self.stderr = io.BytesIO()

    def wait(self) -> int:
        return 0


class SyntheticCanonicalComparison:
    def __init__(self, root: Path) -> None:
        self.root = root
        config_root = root / "config"
        config_root.mkdir()
        self.contract, _ = render_site_contract(config_root)
        contract_text = self.contract.read_text(encoding="utf-8")
        for original, replacement in (
            ("target_accepted_clips = 5000", "target_accepted_clips = 2"),
            ("minimum_accepted_clips = 4900", "minimum_accepted_clips = 2"),
            ("maximum_accepted_clips = 5100", "maximum_accepted_clips = 2"),
        ):
            contract_text = contract_text.replace(original, replacement, 1)
        self.contract.write_text(contract_text, encoding="utf-8")
        self.lock = config_root / "official_sources.lock.json"
        self.lock.write_bytes(
            (MODULE_ROOT / "config" / "official_sources.lock.json").read_bytes()
        )

        inventory = root / "inventory.jsonl"
        write_jsonl(
            inventory,
            [
                {
                    "clip_id": "clip-canonical-0001",
                    "video_id": "video-canonical-0001",
                    "predicted_work_bytes": 1024,
                },
                {
                    "clip_id": "clip-canonical-0002",
                    "video_id": "video-canonical-0002",
                    "predicted_work_bytes": 1024,
                },
            ],
        )
        self.release_root = root / "release"
        release_argv = [
            "build_release_plan.py",
            "--inventory",
            str(inventory),
            "--output-dir",
            str(self.release_root),
            "--pipeline-contract",
            str(self.contract),
            "--official-sources-lock",
            str(self.lock),
            "--release-id",
            RELEASE_ID,
            "--acceptance-profile",
            "production",
            "--seed",
            "canonical-compare-test-seed",
        ]
        with mock.patch.object(sys, "argv", release_argv), contextlib.redirect_stdout(
            io.StringIO()
        ):
            if build_release_plan.main() != 0:
                raise AssertionError("synthetic release plan did not build")
        self.release_plan = self.release_root / "release_plan.json"
        plan = json.loads(self.release_plan.read_text(encoding="utf-8"))
        self.shard_id = plan["shards"][0]["shard_id"]
        self.candidates = self.release_root / plan["shards"][0]["manifest"]
        self.candidate_rows = [
            json.loads(line)
            for line in self.candidates.read_text(encoding="utf-8").splitlines()
        ]

        self.profile = root / "profile.json"
        write_json(
            self.profile,
            {
                "schema_version": 1,
                "profile_id": "production",
                "pipeline_release": PIPELINE_RELEASE,
                "release_id": RELEASE_ID,
                "shard_id": self.shard_id,
                "expected_clips": 2,
                "stage_order": list(downstream_evidence.STAGE_ORDER),
                "safety": downstream_evidence.PROFILE_SAFETY,
            },
        )

        self.ffmpeg = root / "ffmpeg-test-double"
        self.ffprobe = root / "ffprobe-test-double"
        self.ffmpeg.write_bytes(b"synthetic ffmpeg identity\n")
        self.ffprobe.write_bytes(b"synthetic ffprobe identity\n")
        self.ffmpeg_identity = compare.file_identity(
            self.ffmpeg, "ffmpeg_rgb24_decoder"
        )
        self.ffmpeg_identity["version_first_line"] = "ffmpeg synthetic 1"
        self.ffprobe_identity = compare.file_identity(
            self.ffprobe, "ffprobe_structure_probe"
        )
        self.ffprobe_identity["version_first_line"] = "ffprobe synthetic 1"

        self.bundle = compare.load_pipeline_bundle(self.contract, self.lock)
        self.plan_binding = compare.validate_release_plan(
            self.release_plan,
            self.candidates,
            self.bundle["pipeline_release"],
            RELEASE_ID,
            self.shard_id,
            self.bundle["contract_sha256"],
            self.bundle["official_lock_sha256"],
            self.bundle["contract"],
        )
        self.workspace_identity = compare.expected_workspace_identity(
            self.bundle,
            json.loads(self.profile.read_text(encoding="utf-8")),
            self.plan_binding,
        )
        self.candidate_sha256 = sha256(self.candidates)
        self.pts_sha256 = expected_probe()["pts_sha256"]
        self.config_payload = self._canonical_config()
        self.config_sha256 = json_sha256(self.config_payload)
        self.contract_hash = hashlib.sha256(
            "\0".join(
                (self.config_sha256, self.candidate_sha256, RECTIFICATION_SHA256)
            ).encode("ascii")
        ).hexdigest()

        self.reference_workspace = root / "reference-workspace"
        self.candidate_workspace = root / "candidate-workspace"
        self.reference = self._make_arm(self.reference_workspace, "reference")
        self.candidate = self._make_arm(self.candidate_workspace, "candidate")
        self.output = root / "reports" / "canonical-comparison.json"

    def _canonical_config(self) -> dict[str, object]:
        return {
            "physical_contract": {
                "width": compare.WIDTH,
                "height": compare.HEIGHT,
                "fps": 16,
                "frames": compare.FRAMES,
                "pts": "0..80 / 16",
            },
            "encoder": {
                "codec": "libx264",
                "preset": "veryfast",
                "crf": 18,
                "pix_fmt": "yuv420p",
            },
            "pipeline_identity": self.workspace_identity,
            "canonicalizer_script_sha256": sha256(compare.CANONICALIZER),
            "pipeline_contract_sha256": self.bundle["contract_sha256"],
            "official_sources_lock_sha256": self.bundle["official_lock_sha256"],
            "ffmpeg": {
                key: self.ffmpeg_identity[key]
                for key in ("size", "sha256", "version_first_line")
            },
            "ffprobe": {
                key: self.ffprobe_identity[key]
                for key in ("size", "sha256", "version_first_line")
            },
        }

    def _make_arm(self, workspace: Path, arm: str) -> dict[str, Path]:
        write_json(workspace / "workspace_identity.json", self.workspace_identity)
        canonical_root = (
            workspace
            / "artifacts"
            / self.bundle["contract"]["canonical"]["output_directory_name"]
        )
        rows: list[dict[str, object]] = []
        for clip_index, candidate in enumerate(self.candidate_rows, start=1):
            outputs: dict[str, object] = {}
            for eye_index, eye in enumerate(("left", "right"), start=1):
                pair_role = (
                    Path("artifacts")
                    / self.bundle["contract"]["canonical"]["output_directory_name"]
                    / "pairs"
                    / candidate["clip_id"]
                    / f"{eye}.mp4"
                ).as_posix()
                view_role = (
                    Path("artifacts")
                    / self.bundle["contract"]["canonical"]["output_directory_name"]
                    / eye
                    / f"{candidate['clip_id']}.mp4"
                ).as_posix()
                pair = workspace / Path(*pair_role.split("/"))
                view = workspace / Path(*view_role.split("/"))
                pair.parent.mkdir(parents=True, exist_ok=True)
                view.parent.mkdir(parents=True, exist_ok=True)
                pair.write_bytes(
                    f"{arm}:{clip_index}:{eye_index}:{candidate['clip_id']}\n".encode(
                        "ascii"
                    )
                )
                os.link(pair, view)
                outputs[eye] = {
                    "path": pair_role,
                    "pair_path": pair_role,
                    "dataset_view_path": view_role,
                    "size": pair.stat().st_size,
                    "sha256": sha256(pair),
                    "pts_sha256": self.pts_sha256,
                    "spec": {
                        "width": compare.WIDTH,
                        "height": compare.HEIGHT,
                        "fps": str(compare.FPS),
                        "frames": compare.FRAMES,
                    },
                }
            record: dict[str, object] = {
                "schema_version": 1,
                "pipeline_release": PIPELINE_RELEASE,
                "release_id": RELEASE_ID,
                "shard_id": self.shard_id,
                "clip_id": candidate["clip_id"],
                "video_id": candidate["video_id"],
                "status": "canonicalized",
                "config": self.config_payload,
                "config_sha256": self.config_sha256,
                "contract_hash": self.contract_hash,
                "candidate_manifest_sha256": self.candidate_sha256,
                "rectification_manifest_sha256": RECTIFICATION_SHA256,
                "outputs": outputs,
                "lr_pts_match": True,
            }
            rows.append(record)
            write_json(
                workspace / "receipts" / "canonical_81f" / f"{candidate['clip_id']}.json",
                record,
            )

        manifest = workspace / "manifests" / "canonical_manifest.jsonl"
        write_jsonl(manifest, rows)
        summary = workspace / "manifests" / "canonical_summary.json"
        write_json(
            summary,
            {
                "schema_version": 1,
                "pipeline_release": PIPELINE_RELEASE,
                "release_id": RELEASE_ID,
                "shard_id": self.shard_id,
                "selected_count": 2,
                "successful_count": 2,
                "failed_count": 0,
                "physical_contract": compare.PHYSICAL_CONTRACT,
                "candidate_manifest_sha256": self.candidate_sha256,
                "rectification_manifest_sha256": RECTIFICATION_SHA256,
                "config_sha256": self.config_sha256,
                "contract_hash": self.contract_hash,
                "pipeline_contract_sha256": self.bundle["contract_sha256"],
                "official_sources_lock_sha256": self.bundle["official_lock_sha256"],
                "release_plan_sha256": self.plan_binding["release_plan_sha256"],
                "shard_manifest_sha256": self.plan_binding["shard_manifest_sha256"],
                "canonical_manifest_sha256": sha256(manifest),
                "status": "complete",
            },
        )
        gate = workspace / "evidence" / "canonical_gate.json"
        write_json(
            gate,
            {
                "status": "pass",
                "clip_count": 2,
                "physical_contract": compare.PHYSICAL_CONTRACT,
                "candidate_manifest_sha256": self.candidate_sha256,
                "rectification_manifest_sha256": RECTIFICATION_SHA256,
                "canonical_manifest_sha256": sha256(manifest),
            },
        )
        return {"manifest": manifest, "summary": summary, "gate": gate}

    def argv(self, output: Path | None = None) -> list[str]:
        return [
            "--profile",
            str(self.profile),
            "--candidates",
            str(self.candidates),
            "--release-plan",
            str(self.release_plan),
            "--reference-workspace",
            str(self.reference_workspace),
            "--candidate-workspace",
            str(self.candidate_workspace),
            "--reference-manifest",
            str(self.reference["manifest"]),
            "--candidate-manifest",
            str(self.candidate["manifest"]),
            "--reference-summary",
            str(self.reference["summary"]),
            "--candidate-summary",
            str(self.candidate["summary"]),
            "--reference-gate-evidence",
            str(self.reference["gate"]),
            "--candidate-gate-evidence",
            str(self.candidate["gate"]),
            "--output",
            str(output or self.output),
            "--pipeline-contract",
            str(self.contract),
            "--official-sources-lock",
            str(self.lock),
            "--ffmpeg",
            str(self.ffmpeg),
            "--ffprobe",
            str(self.ffprobe),
        ]

    def resolve_tool(
        self, _binary: str, role: str
    ) -> tuple[Path, dict[str, object]]:
        if role == "ffmpeg_rgb24_decoder":
            return self.ffmpeg.resolve(), dict(self.ffmpeg_identity)
        if role == "ffprobe_structure_probe":
            return self.ffprobe.resolve(), dict(self.ffprobe_identity)
        raise AssertionError(f"unexpected tool role: {role}")

    def pair_result(
        self, reference: Path, candidate: Path, *, exact: bool
    ) -> dict[str, object]:
        return {
            "reference_input": compare.file_identity(
                reference, "reference_canonical_output"
            ),
            "candidate_input": compare.file_identity(
                candidate, "candidate_canonical_output"
            ),
            "structure": {
                "width": compare.WIDTH,
                "height": compare.HEIGHT,
                "fps": str(compare.FPS),
                "frames": compare.FRAMES,
            },
            "pts_equal_and_expected": True,
            "pts_sha256": self.pts_sha256,
            "exact_frame_count": compare.FRAMES if exact else compare.FRAMES - 1,
            "decoded_exact": exact,
            "differing_rgb_values": 0 if exact else 1,
            "mae": 0.0 if exact else 1 / (compare.FRAMES * FRAME_BYTES),
            "max_abs_diff": 0 if exact else 1,
            "reference_decoded_sequence_sha256": "4" * 64,
            "candidate_decoded_sequence_sha256": ("4" if exact else "5") * 64,
        }


class CanonicalOutputComparisonTests(unittest.TestCase):
    maxDiff = None

    def test_pair_exact_pixels_single_pixel_mismatch_and_wrong_pts(self) -> None:
        with tempfile.TemporaryDirectory(prefix="canonical-pair-") as directory:
            root = Path(directory)
            reference = root / "reference.mp4"
            candidate = root / "candidate.mp4"
            reference.write_bytes(b"reference container")
            candidate.write_bytes(b"candidate container")
            info = expected_probe()
            with mock.patch.object(
                compare, "probe_video", return_value=info
            ), mock.patch.object(
                compare,
                "start_rgb_decoder",
                side_effect=[FakeDecoder(), FakeDecoder()],
            ):
                exact = compare.compare_canonical_pair(
                    reference, candidate, Path("ffmpeg"), Path("ffprobe")
                )
            self.assertTrue(exact["decoded_exact"])
            self.assertEqual(exact["exact_frame_count"], 81)
            self.assertEqual(exact["differing_rgb_values"], 0)
            self.assertEqual(exact["mae"], 0.0)

            with mock.patch.object(
                compare, "probe_video", return_value=info
            ), mock.patch.object(
                compare,
                "start_rgb_decoder",
                side_effect=[FakeDecoder(), FakeDecoder(mismatch_frame=40)],
            ):
                mismatch = compare.compare_canonical_pair(
                    reference, candidate, Path("ffmpeg"), Path("ffprobe")
                )
            self.assertFalse(mismatch["decoded_exact"])
            self.assertEqual(mismatch["exact_frame_count"], 80)
            self.assertEqual(mismatch["differing_rgb_values"], 1)
            self.assertEqual(mismatch["max_abs_diff"], 1)

            with mock.patch.object(
                compare,
                "probe_video",
                side_effect=[expected_probe(), expected_probe(bad_pts=True)],
            ), mock.patch.object(compare, "start_rgb_decoder") as decoder:
                with self.assertRaisesRegex(RuntimeError, "exactly i/16"):
                    compare.compare_canonical_pair(
                        reference, candidate, Path("ffmpeg"), Path("ffprobe")
                    )
            decoder.assert_not_called()

    def test_matched_two_clip_report_is_pass_pathless_and_immutable(self) -> None:
        with tempfile.TemporaryDirectory(prefix="canonical-report-pass-") as directory:
            fixture = SyntheticCanonicalComparison(Path(directory))

            def exact_pair(reference: Path, candidate: Path, *_args: object):
                return fixture.pair_result(reference, candidate, exact=True)

            with mock.patch.object(
                compare, "resolve_tool", side_effect=fixture.resolve_tool
            ), mock.patch.object(
                compare, "compare_canonical_pair", side_effect=exact_pair
            ), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(compare.main(fixture.argv()), 0)

            report = json.loads(fixture.output.read_text(encoding="utf-8"))
            serialized = json.dumps(report, ensure_ascii=False, sort_keys=True)
            self.assertEqual(report["schema_version"], 1)
            self.assertEqual(report["status"], "pass")
            self.assertEqual(report["decoded_exact_clip_count"], 2)
            self.assertEqual(len(report["results"]), 2)
            self.assertEqual(
                report["physical_contract"],
                {"width": 832, "height": 480, "fps": 16, "frames": 81},
            )
            self.assertTrue(all(item["decoded_exact"] for item in report["results"]))
            self.assertFalse(compare.contains_absolute_path(report))
            self.assertNotIn(str(fixture.root), serialized)
            self.assertFalse(report["safety"]["overwrite_allowed"])
            self.assertFalse(report["safety"]["delete_attempted"])

            with self.assertRaisesRegex(RuntimeError, "already exists"):
                compare.main(fixture.argv())

    def test_profile_is_derived_when_legacy_profile_argument_is_omitted(self) -> None:
        with tempfile.TemporaryDirectory(prefix="canonical-report-derived-") as directory:
            fixture = SyntheticCanonicalComparison(Path(directory))
            argv = fixture.argv()
            self.assertEqual(argv[:2], ["--profile", str(fixture.profile)])
            argv = argv[2:]

            def exact_pair(reference: Path, candidate: Path, *_args: object):
                return fixture.pair_result(reference, candidate, exact=True)

            with mock.patch.object(
                compare, "resolve_tool", side_effect=fixture.resolve_tool
            ), mock.patch.object(
                compare, "compare_canonical_pair", side_effect=exact_pair
            ), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(compare.main(argv), 0)

            report = json.loads(fixture.output.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "pass")
            self.assertEqual(
                report["profile_evidence"]["role"], "derived_execution_profile"
            )
            self.assertFalse(compare.contains_absolute_path(report))

    def test_one_pixel_result_fails_closed_and_input_binding_tamper_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="canonical-report-fail-") as directory:
            fixture = SyntheticCanonicalComparison(Path(directory))
            call_index = 0

            def one_mismatch(reference: Path, candidate: Path, *_args: object):
                nonlocal call_index
                call_index += 1
                return fixture.pair_result(reference, candidate, exact=call_index != 1)

            with mock.patch.object(
                compare, "resolve_tool", side_effect=fixture.resolve_tool
            ), mock.patch.object(
                compare, "compare_canonical_pair", side_effect=one_mismatch
            ), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(compare.main(fixture.argv()), 1)
            report = json.loads(fixture.output.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "fail")
            self.assertEqual(report["decoded_exact_clip_count"], 1)
            self.assertFalse(report["results"][0]["decoded_exact"])
            self.assertEqual(
                report["results"][0]["eyes"]["left"]["differing_rgb_values"], 1
            )

        with tempfile.TemporaryDirectory(prefix="canonical-binding-fail-") as directory:
            fixture = SyntheticCanonicalComparison(Path(directory))
            summary = json.loads(fixture.candidate["summary"].read_text(encoding="utf-8"))
            summary["candidate_manifest_sha256"] = "9" * 64
            write_json(fixture.candidate["summary"], summary)
            with mock.patch.object(
                compare, "resolve_tool", side_effect=fixture.resolve_tool
            ), self.assertRaisesRegex(RuntimeError, "summary mismatch"):
                compare.main(fixture.argv())
            self.assertFalse(fixture.output.exists())


if __name__ == "__main__":
    unittest.main()
