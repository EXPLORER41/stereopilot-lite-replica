#!/usr/bin/env python3
"""Validate generated ShareCaptioner captions for a StereoPilot dataset."""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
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


def caption_failure_patterns(caption: str) -> list[str]:
    low = caption.lower()
    problems = [pattern for pattern in FAILURE_PATTERNS if pattern in low]
    problems.extend(regex.pattern for regex in FAILURE_REGEXES if regex.search(low))
    return problems


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--left", type=Path, default=None)
    parser.add_argument("--right", type=Path, default=None)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--sample", type=int, default=5)
    parser.add_argument("--min-words", type=int, default=8)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    left = args.left or (args.data_root / "left" if args.data_root else None)
    right = args.right or (args.data_root / "right" if args.data_root else None)
    if left is None or right is None:
        raise SystemExit("Pass --data-root or both --left/--right")

    left_mp4 = {p.stem: p for p in left.glob("*.mp4")}
    right_mp4 = {p.stem: p for p in right.glob("*.mp4")}
    captions = {p.stem: p for p in right.glob("*.txt")}
    all_keys = sorted(set(left_mp4) | set(right_mp4) | set(captions))

    problems = []
    word_counts = []
    caption_texts = []
    for key in all_keys:
        if key not in left_mp4:
            problems.append({"clip": key, "problem": "missing_left_mp4"})
        if key not in right_mp4:
            problems.append({"clip": key, "problem": "missing_right_mp4"})
        if key not in captions:
            problems.append({"clip": key, "problem": "missing_caption_txt"})
            continue
        text = captions[key].read_text(encoding="utf-8", errors="replace").strip()
        words = text.split()
        word_counts.append(len(words))
        caption_texts.append(text)
        if len(words) < args.min_words:
            problems.append({"clip": key, "problem": "caption_too_short", "words": len(words), "caption": text})
        for pattern in caption_failure_patterns(text):
            problems.append({"clip": key, "problem": "failure_pattern", "pattern": pattern, "caption": text})

    duplicates = Counter(caption_texts)
    duplicate_examples = [
        {"count": count, "caption": caption}
        for caption, count in duplicates.most_common(10)
        if count > 1
    ]
    report = {
        "left_mp4": len(left_mp4),
        "right_mp4": len(right_mp4),
        "captions": len(captions),
        "problems": problems,
        "duplicate_examples": duplicate_examples,
        "word_count": {
            "min": min(word_counts) if word_counts else 0,
            "max": max(word_counts) if word_counts else 0,
            "mean": statistics.mean(word_counts) if word_counts else 0,
            "median": statistics.median(word_counts) if word_counts else 0,
        },
    }

    print(f"left_mp4={len(left_mp4)} right_mp4={len(right_mp4)} captions={len(captions)}")
    print(f"problems={len(problems)} duplicate_caption_kinds={len(duplicate_examples)}")
    print("word_count", report["word_count"])
    for p in problems[:10]:
        print("problem", json.dumps(p, ensure_ascii=False))
    print("samples")
    for key in sorted(captions)[: args.sample]:
        text = captions[key].read_text(encoding="utf-8", errors="replace").strip()
        print(f"--- {key}\n{text[:500]}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote_json={args.json}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
