#!/usr/bin/env python3
"""Prepare ShareCaptioner-Video frame folders from StereoPilot left-eye clips.

This keeps the StereoPilot convention intact: captions are generated from the
left-eye video, then later written next to the right-eye target video because
that is how diffusion-pipe discovers captions for a paired directory.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-left", type=Path, required=True, help="Directory containing left/clip_*.mp4")
    parser.add_argument("--target-right", type=Path, required=True, help="Directory containing right/clip_*.mp4 and right/clip_*.txt")
    parser.add_argument("--work-dir", type=Path, required=True, help="Output work directory for frames and manifests")
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of clips to prepare")
    parser.add_argument("--start-index", type=int, default=1, help="1-based clip index to start from after sorting")
    parser.add_argument("--frames", type=int, default=30, help="Number of keyframes per clip for ShareCaptioner fast mode")
    parser.add_argument("--image-width", type=int, default=832, help="Frame jpg width passed to ShareCaptioner")
    parser.add_argument("--image-height", type=int, default=480, help="Frame jpg height passed to ShareCaptioner")
    parser.add_argument("--overwrite", action="store_true", help="Recreate existing frame folders")
    return parser.parse_args()


def run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def require_executable(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise SystemExit(f"Required executable not found: {name}")
    return path


def probe_frame_count(ffprobe: str, video: Path) -> int:
    cmd = [
        ffprobe,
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
    ]
    out = run(cmd).stdout.strip().splitlines()
    for line in out:
        line = line.strip()
        if line and line != "N/A":
            return int(line)
    raise RuntimeError(f"Could not determine frame count for {video}")


def evenly_spaced_indices(total: int, wanted: int) -> list[int]:
    if total < wanted:
        raise RuntimeError(f"Need at least {wanted} frames, got {total}")
    if wanted == 1:
        return [0]
    return sorted({round(i * (total - 1) / (wanted - 1)) for i in range(wanted)})


def extract_frames(ffmpeg: str, src: Path, dst_dir: Path, frames: int, width: int, height: int, overwrite: bool) -> None:
    if dst_dir.exists():
        existing = sorted(dst_dir.glob("*.jpg"))
        if len(existing) == frames and not overwrite:
            return
        if overwrite:
            shutil.rmtree(dst_dir)
        else:
            raise FileExistsError(f"Frame dir exists but is incomplete: {dst_dir}")
    dst_dir.mkdir(parents=True, exist_ok=True)

    total = probe_frame_count(require_executable("ffprobe"), src)
    indices = evenly_spaced_indices(total, frames)
    if len(indices) != frames:
        # This should be rare, but keeps the official 30-frame grid contract exact.
        missing = frames - len(indices)
        tail = [min(total - 1, indices[-1] + i + 1) for i in range(missing)]
        indices = sorted((indices + tail)[:frames])
    expr = "+".join(f"eq(n\\,{i})" for i in indices)
    vf = f"select={expr},scale={width}:{height}"
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src),
        "-vf",
        vf,
        "-vsync",
        "0",
        "-q:v",
        "2",
        str(dst_dir / "%06d.jpg"),
    ]
    run(cmd)
    produced = sorted(dst_dir.glob("*.jpg"))
    if len(produced) != frames:
        raise RuntimeError(f"Expected {frames} frames in {dst_dir}, got {len(produced)}")


def read_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace").strip()


def main() -> int:
    args = parse_args()
    ffmpeg = require_executable("ffmpeg")
    require_executable("ffprobe")

    frames_root = args.work_dir / "frames"
    args.work_dir.mkdir(parents=True, exist_ok=True)
    frames_root.mkdir(parents=True, exist_ok=True)

    left_videos = sorted(args.input_left.glob("*.mp4"))
    if args.start_index < 1:
        raise ValueError("--start-index must be 1-based")
    left_videos = left_videos[args.start_index - 1:]
    if args.limit is not None:
        left_videos = left_videos[: args.limit]

    manifest_path = args.work_dir / "prepared_manifest.jsonl"
    backup_path = args.work_dir / "old_captions_backup.jsonl"
    videos_json_path = args.work_dir / "videos_to_describe.json"

    frame_dirs: list[str] = []
    prepared = 0
    with manifest_path.open("w", encoding="utf-8") as manifest, backup_path.open("w", encoding="utf-8") as backup:
        for left_video in left_videos:
            clip = left_video.stem
            right_video = args.target_right / f"{clip}.mp4"
            right_txt = args.target_right / f"{clip}.txt"
            if not right_video.exists():
                raise FileNotFoundError(f"Missing matching right video: {right_video}")
            frame_dir = frames_root / clip
            extract_frames(ffmpeg, left_video, frame_dir, args.frames, args.image_width, args.image_height, args.overwrite)
            old_caption = read_text(right_txt)
            record = {
                "clip": clip,
                "left_video": str(left_video),
                "right_video": str(right_video),
                "right_caption_txt": str(right_txt),
                "frame_dir": str(frame_dir),
                "old_caption": old_caption,
                "frames": args.frames,
                "image_width": args.image_width,
                "image_height": args.image_height,
            }
            manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
            backup.write(json.dumps({"clip": clip, "old_caption": old_caption, "right_caption_txt": str(right_txt)}, ensure_ascii=False) + "\n")
            frame_dirs.append(str(frame_dir))
            prepared += 1

    videos_json_path.write_text(json.dumps(frame_dirs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"prepared_clips={prepared}")
    print(f"videos_json={videos_json_path}")
    print(f"manifest={manifest_path}")
    print(f"backup={backup_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
