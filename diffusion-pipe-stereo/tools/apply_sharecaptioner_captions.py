#!/usr/bin/env python3
"""Create a captioned StereoPilot training dataset from ShareCaptioner outputs."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path

FAILURE_PATTERNS = [
    "unable to view",
    "cannot view",
    "can't view",
    "i do not have access",
    "no video",
]

FAILURE_REGEXES = [
    re.compile(r"\bas an ai(?:\s+(?:language\s+model|assistant|model)\b|[,.])"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared-manifest", type=Path, required=True)
    parser.add_argument("--caption-json-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True, help="New dataset root with left/ and right/ subdirs")
    parser.add_argument("--link-mode", choices=["hardlink", "symlink", "copy"], default="hardlink")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--min-words", type=int, default=8)
    return parser.parse_args()


def load_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def normalize_caption(text: str) -> str:
    text = text.replace("\r", " ").replace("\n", " ").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def read_caption(path: Path) -> str:
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("response", "summary_prompt", "caption"):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            return normalize_caption(value)
    raise RuntimeError(f"No caption-like field found in {path}")


def link_file(src: Path, dst: Path, mode: str, overwrite: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if overwrite:
            dst.unlink()
        else:
            return
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            mode = "symlink"
    if mode == "symlink":
        dst.symlink_to(src)
    elif mode == "copy":
        shutil.copy2(src, dst)
    else:
        raise ValueError(mode)


def caption_failure_patterns(caption: str) -> list[str]:
    low = caption.lower()
    problems = [pattern for pattern in FAILURE_PATTERNS if pattern in low]
    problems.extend(regex.pattern for regex in FAILURE_REGEXES if regex.search(low))
    return problems


def validate_caption(clip: str, caption: str, min_words: int) -> list[str]:
    problems = []
    words = caption.split()
    if len(words) < min_words:
        problems.append(f"too_short:{len(words)}")
    for pattern in caption_failure_patterns(caption):
        problems.append(f"failure_pattern:{pattern}")
    return problems


def main() -> int:
    args = parse_args()
    out_left = args.output_root / "left"
    out_right = args.output_root / "right"
    out_left.mkdir(parents=True, exist_ok=True)
    out_right.mkdir(parents=True, exist_ok=True)

    manifest_out = args.output_root / "sharecaptioner_manifest.jsonl"
    applied = 0
    skipped = 0
    with manifest_out.open("w", encoding="utf-8") as out:
        for record in load_jsonl(args.prepared_manifest):
            clip = record["clip"]
            caption_json = args.caption_json_dir / f"{clip}.json"
            if not caption_json.exists():
                skipped += 1
                out.write(json.dumps({**record, "status": "missing_caption_json", "caption_json": str(caption_json)}, ensure_ascii=False) + "\n")
                continue
            caption = read_caption(caption_json)
            problems = validate_caption(clip, caption, args.min_words)
            if problems:
                skipped += 1
                out.write(json.dumps({**record, "status": "bad_caption", "caption_json": str(caption_json), "caption": caption, "problems": problems}, ensure_ascii=False) + "\n")
                continue

            left_src = Path(record["left_video"])
            right_src = Path(record["right_video"])
            link_file(left_src, out_left / left_src.name, args.link_mode, args.overwrite)
            link_file(right_src, out_right / right_src.name, args.link_mode, args.overwrite)
            (out_right / f"{clip}.txt").write_text(caption + "\n", encoding="utf-8")
            out.write(json.dumps({**record, "status": "ok", "caption_json": str(caption_json), "new_caption": caption}, ensure_ascii=False) + "\n")
            applied += 1

    print(f"applied={applied}")
    print(f"skipped={skipped}")
    print(f"output_root={args.output_root}")
    print(f"manifest={manifest_out}")
    if applied == 0:
        raise SystemExit("No captions were applied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
