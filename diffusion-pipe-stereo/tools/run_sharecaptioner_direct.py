#!/usr/bin/env python3
"""Run ShareCaptioner-Video with the native transformers chat interface.

This keeps the official ShareGPT4Video fast-caption data logic: 30 sampled
keyframes are tiled into a 5x6 grid, resized to 800x600, and captioned by
Lin-Chen/ShareCaptioner-Video. It is slower than lmdeploy but avoids Turbomind
CUDA kernel incompatibilities on newer GPUs such as RTX 5090.
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from run_sharecaptioner_fast import ImageGridDataset, response_text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos-json", type=Path, required=True, help="JSON list of frame directories")
    parser.add_argument("--save-path", type=Path, required=True, help="Directory for caption JSON files")
    parser.add_argument("--model-name", default="Lin-Chen/ShareCaptioner-Video")
    parser.add_argument("--img-grid-w", type=int, default=5)
    parser.add_argument("--img-grid-h", type=int, default=6)
    parser.add_argument("--img-w", type=int, default=800)
    parser.add_argument("--img-h", type=int, default=600)
    parser.add_argument("--hd-num", type=int, default=16, help="HD_transform tile budget; official lmdeploy fast path uses 16")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--repetition-penalty", type=float, default=1.005)
    parser.add_argument("--do-sample", action="store_true", help="Use sampling; omitted by default for reproducible captions")
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument(
        "--prompt",
        default="Here are a few key frames of a video, discribe this video in detail.",
        help="Prompt sent to ShareCaptioner-Video. Default intentionally matches the official fast captioner typo.",
    )
    return parser.parse_args()


def torch_dtype(name: str) -> torch.dtype:
    return {"float16": torch.float16, "bfloat16": torch.bfloat16}[name]


def caption_grid(model, tokenizer, grid_image, prompt: str, hd_num: int, args: argparse.Namespace) -> str:
    model_module = importlib.import_module(model.__class__.__module__)
    image = model_module.HD_transform(grid_image.convert("RGB"), hd_num=hd_num)
    image = model.vis_processor(image).unsqueeze(0).to(model.device, dtype=next(model.parameters()).dtype)
    query = "<ImageHere>\n" + prompt
    with torch.inference_mode():
        response, _ = model.chat(
            tokenizer,
            query=query,
            image=image,
            hd_num=hd_num,
            do_sample=args.do_sample,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
        )
    return response_text(response)


def main() -> int:
    args = parse_args()
    args.save_path.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch_dtype(args.dtype),
        trust_remote_code=True,
    ).cuda().eval()

    dataset = ImageGridDataset(args.videos_json, args.img_grid_w, args.img_grid_h, args.img_h, args.img_w, args.prompt)
    total = 0
    skipped = 0
    for idx in range(len(dataset)):
        (prompt, grid_image), frame_dir = dataset[idx]
        clip = Path(frame_dir).name
        out_path = args.save_path / f"{clip}.json"
        if args.skip_existing and out_path.exists():
            skipped += 1
            continue
        caption = caption_grid(model, tokenizer, grid_image, prompt, args.hd_num, args)
        finish_data = {"filename": frame_dir, "clip": clip, "response": caption}
        out_path.write_text(json.dumps(finish_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"captioned\t{clip}\t{out_path}", flush=True)
        total += 1
    print(f"captioned_total={total}", flush=True)
    print(f"skipped_existing={skipped}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
