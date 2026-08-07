#!/usr/bin/env python3
"""One-model-load JSONL adapter for physical-81 Stereo4D caption shards.

This process writes no payload files.  It reads an immutable request JSONL,
loads the pinned ShareCaptioner snapshot once, processes requests in order, and
writes exactly one result JSON object per stdout line.  Each video is sampled by
the same ffmpeg select/scale/vsync/q:v=2 path as the legacy JPEG-folder tool, but
the MJPEG bytes travel through image2pipe and are decoded in memory.  This keeps
the legacy lossy-JPEG/grid semantics without materialising frame directories.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from typing import Any


PROTOCOL = "stereo4d-caption-81f-batch-jsonl-v1"
PHYSICAL_FRAMES = 81
WIDTH = 832
HEIGHT = 480
SAMPLED_FRAME_INDICES = [
    round(index * (PHYSICAL_FRAMES - 1) / (30 - 1)) for index in range(30)
]
GENERATION_CONTRACT = {
    "sampled_frames": 30,
    "grid_width": 5,
    "grid_height": 6,
    "grid_image_width": 800,
    "grid_image_height": 600,
    "hd_num": 16,
    "dtype": "float16",
    "max_new_tokens": 512,
    "do_sample": False,
    "temperature": 1.0,
    "top_p": 0.8,
    "repetition_penalty": 1.005,
    "prompt": "Here are a few key frames of a video, discribe this video in detail.",
}
DECODE_CONTRACT = {
    "mode": "in_memory_ffmpeg_mjpeg_q2_equivalent_to_legacy_frame_folder",
    "sampling": "ffmpeg_select_frozen_zero_based_indices_from_exact_physical81",
    "scale": "832:480",
    "jpeg_encoder": "ffmpeg_mjpeg_q2",
    "transport": "image2pipe_stdout_no_frame_files",
    "grid": "decoded_jpegs_row_major_5x6_then_lanczos_800x600",
    "legacy_equivalence_scope": "same_ffmpeg_binary_filter_q2_and_vsync0",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024**2):
            digest.update(chunk)
    return digest.hexdigest()


def read_requests(path: Path, expected_sha256: str, expected_count: int) -> list[dict[str, Any]]:
    if path.is_symlink() or not path.is_file():
        raise RuntimeError("batch request JSONL is missing or symlinked")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise RuntimeError("batch request JSONL hash mismatch")
    if not payload.endswith(b"\n"):
        raise RuntimeError("batch request JSONL must end with one newline")
    rows = [json.loads(line) for line in payload.decode("utf-8").splitlines()]
    if len(rows) != expected_count or any(not isinstance(row, dict) for row in rows):
        raise RuntimeError("batch request count/schema mismatch")
    clip_ids: set[str] = set()
    for position, row in enumerate(rows):
        expected = {
            "schema_version": 1,
            "protocol": PROTOCOL,
            "batch_position": position,
            "batch_size": expected_count,
            "physical_frames": PHYSICAL_FRAMES,
            "sampled_frame_indices": SAMPLED_FRAME_INDICES,
            "decode_contract": DECODE_CONTRACT,
        }
        for field, value in expected.items():
            if row.get(field) != value:
                raise RuntimeError(f"batch request mismatch at {position}/{field}")
        clip_id = row.get("clip_id")
        video_id = row.get("video_id")
        if not isinstance(clip_id, str) or not clip_id or clip_id in clip_ids:
            raise RuntimeError("batch request contains an invalid/duplicate clip_id")
        if not isinstance(video_id, str) or not video_id:
            raise RuntimeError("batch request contains an invalid video_id")
        clip_ids.add(clip_id)
        media = Path(str(row.get("input_video", "")))
        if media.is_symlink() or not media.is_file():
            raise RuntimeError(f"batch input is missing or symlinked: {clip_id}")
        if sha256_file(media) != row.get("input_media_sha256"):
            raise RuntimeError(f"batch input hash mismatch: {clip_id}")
    return rows


def probe_frame_count(video: Path, ffprobe: Path) -> int:
    completed = subprocess.run(
        [
            str(ffprobe),
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "default=nokey=1:noprint_wrappers=1",
            str(video),
        ],
        check=False,
        capture_output=True,
    )
    if completed.returncode != 0 or completed.stderr.strip():
        raise RuntimeError(f"ffprobe failed for physical-81 input: {video}")
    try:
        count = int(completed.stdout.decode("ascii").strip())
    except (UnicodeDecodeError, ValueError) as exc:
        raise RuntimeError("ffprobe did not return an integer decoded-frame count") from exc
    if count != PHYSICAL_FRAMES:
        raise RuntimeError(f"expected exactly 81 frames, got {count}: {video}")
    return count


def split_mjpeg_stream(payload: bytes) -> list[bytes]:
    images: list[bytes] = []
    cursor = 0
    while cursor < len(payload):
        start = payload.find(b"\xff\xd8", cursor)
        if start < 0:
            if payload[cursor:].strip(b"\0\r\n\t "):
                raise RuntimeError("unexpected bytes after final MJPEG image")
            break
        if payload[cursor:start].strip(b"\0\r\n\t "):
            raise RuntimeError("unexpected bytes before MJPEG image")
        end = payload.find(b"\xff\xd9", start + 2)
        if end < 0:
            raise RuntimeError("truncated JPEG in MJPEG image2pipe output")
        images.append(payload[start : end + 2])
        cursor = end + 2
    return images


def legacy_named_jpeg_sha256(images: list[bytes]) -> str:
    digest = hashlib.sha256()
    for index, payload in enumerate(images, start=1):
        digest.update(f"{index:06d}.jpg".encode("utf-8"))
        digest.update(b"\0")
        digest.update(payload)
    return digest.hexdigest()


def extract_legacy_equivalent_jpegs(video: Path, ffmpeg: Path, ffprobe: Path) -> list[bytes]:
    probe_frame_count(video, ffprobe)
    expression = "+".join(f"eq(n\\,{index})" for index in SAMPLED_FRAME_INDICES)
    command = [
        str(ffmpeg),
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-i",
        str(video),
        "-vf",
        f"select={expression},scale={WIDTH}:{HEIGHT}",
        "-vsync",
        "0",
        "-q:v",
        "2",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "pipe:1",
    ]
    completed = subprocess.run(command, check=False, capture_output=True)
    if completed.returncode != 0 or completed.stderr.strip():
        raise RuntimeError(f"in-memory ffmpeg MJPEG extraction failed: {video}")
    images = split_mjpeg_stream(completed.stdout)
    if len(images) != len(SAMPLED_FRAME_INDICES):
        raise RuntimeError(f"expected 30 in-memory JPEGs, got {len(images)}: {video}")
    return images


def decode_grid(video: Path, ffmpeg: Path, ffprobe: Path):
    # Heavy image dependency stays lazy so protocol/static tests remain light.
    from PIL import Image
    images = extract_legacy_equivalent_jpegs(video, ffmpeg, ffprobe)
    selected = []
    for payload in images:
        with Image.open(BytesIO(payload)) as image:
            converted = image.convert("RGB")
            if converted.size != (WIDTH, HEIGHT):
                raise RuntimeError("in-memory JPEG has an unexpected decoded size")
            selected.append(converted.copy())
    grid = Image.new(
        "RGB",
        (
            GENERATION_CONTRACT["grid_width"] * WIDTH,
            GENERATION_CONTRACT["grid_height"] * HEIGHT,
        ),
    )
    for index, image in enumerate(selected):
        x = (index % GENERATION_CONTRACT["grid_width"]) * WIDTH
        y = (index // GENERATION_CONTRACT["grid_width"]) * HEIGHT
        grid.paste(image, (x, y))
    resampling = getattr(Image, "Resampling", Image).LANCZOS
    grid = grid.resize(
        (
            GENERATION_CONTRACT["grid_image_width"],
            GENERATION_CONTRACT["grid_image_height"],
        ),
        resampling,
    )
    # Force realization before the decoded frame images leave scope.
    return grid.copy(), {
        "sampled_mjpeg_count": len(images),
        "sampled_mjpeg_total_bytes": sum(len(payload) for payload in images),
        "sampled_mjpeg_sha256": legacy_named_jpeg_sha256(images),
    }


def binary_version(path: Path) -> str:
    completed = subprocess.run(
        [str(path), "-version"], check=False, capture_output=True, text=True
    )
    if completed.returncode != 0 or not completed.stdout.strip():
        raise RuntimeError(f"could not capture binary version: {path}")
    return completed.stdout.splitlines()[0].strip()


def runtime_identity(ffmpeg: Path, ffprobe: Path) -> dict[str, Any]:
    import torch

    packages = {}
    for package in ("torch", "transformers", "Pillow"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    cuda_available = bool(torch.cuda.is_available())
    return {
        "python_version": platform.python_version(),
        "packages": packages,
        "torch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cuda_available": cuda_available,
        "cuda_device_name": torch.cuda.get_device_name(0) if cuda_available else None,
        "cuda_device_capability": (
            list(torch.cuda.get_device_capability(0)) if cuda_available else None
        ),
        "ffmpeg_version": binary_version(ffmpeg),
        "ffprobe_version": binary_version(ffprobe),
        "ffmpeg_sha256": sha256_file(ffmpeg),
        "ffprobe_sha256": sha256_file(ffprobe),
    }


def load_model(snapshot: Path, dtype: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if dtype != "float16":
        raise RuntimeError("the frozen production adapter requires float16")
    tokenizer = AutoTokenizer.from_pretrained(
        str(snapshot), trust_remote_code=True, local_files_only=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(snapshot),
        torch_dtype=torch.float16,
        trust_remote_code=True,
        local_files_only=True,
    ).cuda().eval()
    return model, tokenizer


def caption_grid(model: Any, tokenizer: Any, grid: Any) -> str:
    import torch

    model_module = importlib.import_module(model.__class__.__module__)
    image = model_module.HD_transform(grid.convert("RGB"), hd_num=16)
    image = model.vis_processor(image).unsqueeze(0).to(
        model.device, dtype=next(model.parameters()).dtype
    )
    query = "<ImageHere>\n" + GENERATION_CONTRACT["prompt"]
    with torch.inference_mode():
        response, _ = model.chat(
            tokenizer,
            query=query,
            image=image,
            hd_num=GENERATION_CONTRACT["hd_num"],
            do_sample=GENERATION_CONTRACT["do_sample"],
            max_new_tokens=GENERATION_CONTRACT["max_new_tokens"],
            temperature=GENERATION_CONTRACT["temperature"],
            top_p=GENERATION_CONTRACT["top_p"],
            repetition_penalty=GENERATION_CONTRACT["repetition_penalty"],
        )
    text = getattr(response, "text", response)
    return str(text).strip()


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--protocol", required=True)
    result.add_argument("--request-jsonl", type=Path, required=True)
    result.add_argument("--request-sha256", required=True)
    result.add_argument("--batch-id", required=True)
    result.add_argument("--expected-results", type=int, required=True)
    result.add_argument("--model-snapshot", type=Path, required=True)
    result.add_argument("--model-id", required=True)
    result.add_argument("--model-revision", required=True)
    result.add_argument("--model-tree-sha256", required=True)
    result.add_argument("--tool-bundle-sha256", required=True)
    result.add_argument("--caption-tool-sha256", required=True)
    result.add_argument("--caption-python-sha256", required=True)
    result.add_argument("--ffmpeg", type=Path, required=True)
    result.add_argument("--ffmpeg-sha256", required=True)
    result.add_argument("--ffprobe", type=Path, required=True)
    result.add_argument("--ffprobe-sha256", required=True)
    result.add_argument("--grid", required=True)
    result.add_argument("--grid-image-size", required=True)
    result.add_argument("--hd-num", type=int, required=True)
    result.add_argument("--dtype", required=True)
    result.add_argument("--max-new-tokens", type=int, required=True)
    result.add_argument("--do-sample", required=True)
    result.add_argument("--temperature", type=float, required=True)
    result.add_argument("--top-p", type=float, required=True)
    result.add_argument("--repetition-penalty", type=float, required=True)
    result.add_argument("--prompt", required=True)
    result.add_argument("--decode-mode", required=True)
    result.add_argument("--output-format", required=True)
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.protocol != PROTOCOL or args.output_format != "jsonl-stdout":
        raise RuntimeError("unsupported batch adapter protocol/output format")
    if args.decode_mode != DECODE_CONTRACT["mode"]:
        raise RuntimeError("batch adapter decode-mode mismatch")
    if args.grid != "5x6" or args.grid_image_size != "800x600":
        raise RuntimeError("batch adapter grid contract mismatch")
    expected_generation = {
        "hd_num": args.hd_num,
        "dtype": args.dtype,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.do_sample == "true",
        "temperature": args.temperature,
        "top_p": args.top_p,
        "repetition_penalty": args.repetition_penalty,
        "prompt": args.prompt,
    }
    for field, value in expected_generation.items():
        if GENERATION_CONTRACT[field] != value:
            raise RuntimeError(f"batch adapter generation mismatch for {field}")
    snapshot = args.model_snapshot.resolve(strict=True)
    if args.model_snapshot.is_symlink() or not snapshot.is_dir():
        raise RuntimeError("model snapshot must be a real directory")
    if snapshot.name != args.model_revision:
        raise RuntimeError("model snapshot path/revision mismatch")
    if sha256_file(Path(sys.executable).resolve(strict=True)) != args.caption_python_sha256:
        raise RuntimeError("caption Python identity mismatch")
    if sha256_file(Path(__file__).resolve(strict=True)) != args.caption_tool_sha256:
        raise RuntimeError("caption adapter entrypoint identity mismatch")
    ffmpeg = args.ffmpeg.resolve(strict=True)
    ffprobe = args.ffprobe.resolve(strict=True)
    if not ffmpeg.is_file() or sha256_file(ffmpeg) != args.ffmpeg_sha256:
        raise RuntimeError("ffmpeg binary identity mismatch")
    if not ffprobe.is_file() or sha256_file(ffprobe) != args.ffprobe_sha256:
        raise RuntimeError("ffprobe binary identity mismatch")

    requests = read_requests(args.request_jsonl, args.request_sha256, args.expected_results)
    # This is the sole model-loading call for the complete shard batch.
    model, tokenizer = load_model(snapshot, args.dtype)
    runtime = runtime_identity(ffmpeg, ffprobe)
    for position, request in enumerate(requests):
        grid, sampled_mjpeg = decode_grid(Path(request["input_video"]), ffmpeg, ffprobe)
        caption = caption_grid(model, tokenizer, grid)
        result = {
            "schema_version": 1,
            "status": "pass",
            "protocol": PROTOCOL,
            "batch_id": args.batch_id,
            "batch_position": position,
            "batch_size": len(requests),
            "batch_request_sha256": args.request_sha256,
            "clip_id": request["clip_id"],
            "video_id": request["video_id"],
            "input_media_sha256": request["input_media_sha256"],
            "physical_frames": PHYSICAL_FRAMES,
            "sampled_frame_indices": SAMPLED_FRAME_INDICES,
            "decode_contract": DECODE_CONTRACT,
            "sampled_mjpeg": sampled_mjpeg,
            "model_id": args.model_id,
            "model_revision": args.model_revision,
            "model_tree_sha256": args.model_tree_sha256,
            "tool_bundle_sha256": args.tool_bundle_sha256,
            "caption_python_sha256": args.caption_python_sha256,
            "generation_contract": GENERATION_CONTRACT,
            "runtime": runtime,
            "caption": caption,
        }
        sys.stdout.write(
            json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n"
        )
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
