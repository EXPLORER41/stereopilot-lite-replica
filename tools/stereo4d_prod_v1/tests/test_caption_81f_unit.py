from __future__ import annotations

import ast
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock


MODULE_ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(MODULE_ROOT))

from caption_81f import (  # noqa: E402
    DECODE_CONTRACT,
    GENERATION_CONTRACT,
    PROTOCOL,
    SAMPLED_FRAME_INDICES,
    build_caption_command,
    contains_absolute_machine_path,
    evenly_spaced_indices,
    normalize_adapter_result,
)
from sharecaptioner_direct_batch_adapter import (  # noqa: E402
    extract_legacy_equivalent_jpegs,
    legacy_named_jpeg_sha256,
)


class Caption81FUnitTests(unittest.TestCase):
    def test_sampling_is_exact_deterministic_and_covers_final_physical_frame(self):
        self.assertEqual(SAMPLED_FRAME_INDICES, evenly_spaced_indices(81, 30))
        self.assertEqual(len(SAMPLED_FRAME_INDICES), 30)
        self.assertEqual(len(set(SAMPLED_FRAME_INDICES)), 30)
        self.assertEqual(SAMPLED_FRAME_INDICES[0], 0)
        self.assertEqual(SAMPLED_FRAME_INDICES[-1], 80)
        self.assertEqual(SAMPLED_FRAME_INDICES, sorted(SAMPLED_FRAME_INDICES))

    def test_command_is_deterministic_and_has_no_overwrite_switch(self):
        with tempfile.TemporaryDirectory(prefix="caption-command-") as directory:
            root = Path(directory)
            python = root / "python"
            tool = root / "adapter.py"
            request = root / "batch.jsonl"
            ffmpeg = root / "ffmpeg"
            ffprobe = root / "ffprobe"
            model = root / ("b" * 40)
            model.mkdir()
            for path in (python, tool, request, ffmpeg, ffprobe):
                path.write_bytes(b"test\n")
            config = {
                "model": {
                    "model_id": "Lin-Chen/ShareCaptioner-Video",
                    "revision": "b" * 40,
                    "tree_sha256": "c" * 64,
                },
                "tools": {
                    "bundle_sha256": "d" * 64,
                    "caption_python": {"sha256": "e" * 64},
                    "entrypoint": {"sha256": "1" * 64},
                },
                "media_binaries": {
                    "ffmpeg": {"sha256": "2" * 64},
                    "ffprobe": {"sha256": "3" * 64},
                },
                "generation_contract": GENERATION_CONTRACT,
            }
            kwargs = {
                "caption_python": python,
                "caption_tool": tool,
                "request_path": request,
                "request_sha256": "f" * 64,
                "batch_id": "batch-0001",
                "expected_results": 3,
                "model_snapshot": model,
                "ffmpeg": ffmpeg,
                "ffprobe": ffprobe,
                "config": config,
            }
            first = build_caption_command(**kwargs)
            second = build_caption_command(**kwargs)
            self.assertEqual(first, second)
            self.assertNotIn("--overwrite", first)
            self.assertNotIn("-y", first)
            self.assertEqual(first[first.index("--protocol") + 1], PROTOCOL)
            self.assertEqual(
                first[first.index("--expected-results") + 1],
                "3",
            )

    def test_adapter_result_is_fail_closed_and_portability_detector_is_recursive(self):
        config = {
            "model": {
                "model_id": "Lin-Chen/ShareCaptioner-Video",
                "revision": "b" * 40,
                "tree_sha256": "c" * 64,
            },
            "tools": {
                "bundle_sha256": "d" * 64,
                "caption_python": {"sha256": "e" * 64},
            },
            "media_binaries": {
                "ffmpeg": {
                    "sha256": "2" * 64,
                    "version": "ffmpeg version frozen-test",
                },
                "ffprobe": {
                    "sha256": "3" * 64,
                    "version": "ffprobe version frozen-test",
                },
            },
        }
        candidate = {"clip_id": "clip-0001", "video_id": "video-0001"}
        payload = {
            "schema_version": 1,
            "status": "pass",
            "protocol": PROTOCOL,
            "batch_id": "batch-0001",
            "batch_position": 0,
            "batch_size": 1,
            "batch_request_sha256": "a" * 64,
            "clip_id": candidate["clip_id"],
            "video_id": candidate["video_id"],
            "input_media_sha256": "f" * 64,
            "physical_frames": 81,
            "sampled_frame_indices": SAMPLED_FRAME_INDICES,
            "decode_contract": DECODE_CONTRACT,
            "model_id": config["model"]["model_id"],
            "model_revision": config["model"]["revision"],
            "model_tree_sha256": config["model"]["tree_sha256"],
            "tool_bundle_sha256": config["tools"]["bundle_sha256"],
            "caption_python_sha256": config["tools"]["caption_python"]["sha256"],
            "generation_contract": GENERATION_CONTRACT,
            "sampled_mjpeg": {
                "sampled_mjpeg_count": 30,
                "sampled_mjpeg_total_bytes": 1234,
                "sampled_mjpeg_sha256": "4" * 64,
            },
            "runtime": {
                "python_version": "test",
                "packages": {"torch": "test", "transformers": "test", "Pillow": "test"},
                "torch_cuda_version": "test",
                "cudnn_version": 1,
                "cuda_available": True,
                "cuda_device_name": "test",
                "cuda_device_capability": [1, 0],
                "ffmpeg_version": config["media_binaries"]["ffmpeg"]["version"],
                "ffprobe_version": config["media_binaries"]["ffprobe"]["version"],
                "ffmpeg_sha256": config["media_binaries"]["ffmpeg"]["sha256"],
                "ffprobe_sha256": config["media_binaries"]["ffprobe"]["sha256"],
            },
            "caption": "A valid stereo-video caption.",
        }
        self.assertEqual(
            normalize_adapter_result(
                payload,
                candidate=candidate,
                media_sha256="f" * 64,
                config=config,
                batch_id="batch-0001",
                batch_position=0,
                batch_size=1,
                batch_request_sha256="a" * 64,
            )["caption"],
            payload["caption"],
        )
        tampered = dict(payload)
        tampered["sampled_frame_indices"] = SAMPLED_FRAME_INDICES[:-1]
        with self.assertRaisesRegex(RuntimeError, "sampled_frame_indices"):
            normalize_adapter_result(
                tampered,
                candidate=candidate,
                media_sha256="f" * 64,
                config=config,
                batch_id="batch-0001",
                batch_position=0,
                batch_size=1,
                batch_request_sha256="a" * 64,
            )
        self.assertFalse(
            contains_absolute_machine_path(
                {"role": "artifacts/caption_81f/right/clip-0001.txt"}
            )
        )
        self.assertTrue(
            contains_absolute_machine_path(
                {"nested": [{"debug_path": "C:\\machine\\caption.txt"}]}
            )
        )

    def test_in_memory_mjpeg_is_byte_exact_to_legacy_folder_command(self):
        try:
            import imageio_ffmpeg
        except ImportError:
            self.skipTest("imageio_ffmpeg is unavailable")
        ffmpeg = Path(imageio_ffmpeg.get_ffmpeg_exe())
        if not ffmpeg.is_file():
            self.skipTest("bundled imageio ffmpeg is unavailable")
        with tempfile.TemporaryDirectory(prefix="caption-mjpeg-equivalence-") as directory:
            root = Path(directory)
            video = root / "physical81.mp4"
            legacy = root / "legacy"
            legacy.mkdir()
            generated = subprocess.run(
                [
                    str(ffmpeg),
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=832x480:rate=16",
                    "-frames:v",
                    "81",
                    "-c:v",
                    "mpeg4",
                    "-q:v",
                    "5",
                    str(video),
                ],
                check=False,
                capture_output=True,
            )
            self.assertEqual(generated.returncode, 0, generated.stderr.decode(errors="replace"))
            expression = "+".join(f"eq(n\\,{index})" for index in SAMPLED_FRAME_INDICES)
            legacy_run = subprocess.run(
                [
                    str(ffmpeg),
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(video),
                    "-vf",
                    f"select={expression},scale=832:480",
                    "-vsync",
                    "0",
                    "-q:v",
                    "2",
                    str(legacy / "%06d.jpg"),
                ],
                check=False,
                capture_output=True,
            )
            self.assertEqual(legacy_run.returncode, 0, legacy_run.stderr.decode(errors="replace"))
            legacy_images = [path.read_bytes() for path in sorted(legacy.glob("*.jpg"))]
            self.assertEqual(len(legacy_images), 30)
            with mock.patch(
                "sharecaptioner_direct_batch_adapter.probe_frame_count",
                return_value=81,
            ):
                piped_images = extract_legacy_equivalent_jpegs(video, ffmpeg, ffmpeg)
            self.assertEqual(piped_images, legacy_images)
            self.assertEqual(
                legacy_named_jpeg_sha256(piped_images),
                legacy_named_jpeg_sha256(legacy_images),
            )

    def test_compact_manifest_schema_is_consumed_by_the_v4_loader(self):
        """Exercise the actual v4 load_sample_manifest function in isolation."""

        workspace_root = MODULE_ROOT.parents[1]
        loader_path = next(
            (
                candidate
                for candidate in (
                    workspace_root
                    / "diffusion-pipe-stereo"
                    / "utils"
                    / "dataset.py",
                    workspace_root
                    / "stereopilot_v4_candidate"
                    / "diffusion-pipe-stereo"
                    / "utils"
                    / "dataset.py",
                )
                if candidate.is_file()
            ),
            None,
        )
        if loader_path is None:
            self.skipTest("the local v4 candidate loader is unavailable")
        tree = ast.parse(loader_path.read_text(encoding="utf-8"), str(loader_path))
        function = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "load_sample_manifest"
        )
        namespace = {"Path": Path, "json": json}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(loader_path), "exec"), namespace)
        with tempfile.TemporaryDirectory(prefix="caption-v4-loader-") as directory:
            manifest = Path(directory) / "caption_manifest.jsonl"
            manifest.write_text(
                json.dumps({"stem": "clip-01", "domain_label": "parallel"}) + "\n"
                + json.dumps({"stem": "clip-03", "domain_label": "parallel"}) + "\n",
                encoding="utf-8",
            )
            loaded = namespace["load_sample_manifest"](manifest)
        self.assertEqual(loaded["stems"], {"clip-01", "clip-03"})
        self.assertEqual(loaded["right_paths"], set())


if __name__ == "__main__":
    unittest.main()
