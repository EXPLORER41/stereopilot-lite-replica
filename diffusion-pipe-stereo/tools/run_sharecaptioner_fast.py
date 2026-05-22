#!/usr/bin/env python3
"""Run ShareCaptioner-Video fast captioning on prepared frame folders.

This mirrors the official ShareGPT4Video captioner fast path: each clip is a
folder of 30 keyframes, arranged as a 5x6 grid and passed to
Lin-Chen/ShareCaptioner-Video through lmdeploy.
"""

from __future__ import annotations

import argparse
import json
import os
from contextlib import contextmanager
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos-json", type=Path, required=True, help="JSON list of frame directories")
    parser.add_argument("--save-path", type=Path, required=True, help="Directory for caption JSON files")
    parser.add_argument("--model-name", default="Lin-Chen/ShareCaptioner-Video")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--backend", choices=["pytorch", "turbomind"], default="pytorch")
    parser.add_argument("--session-len", type=int, default=16384)
    parser.add_argument("--max-prefill-token-num", type=int, default=8192)
    parser.add_argument("--img-grid-w", type=int, default=5)
    parser.add_argument("--img-grid-h", type=int, default=6)
    parser.add_argument("--img-w", type=int, default=800)
    parser.add_argument("--img-h", type=int, default=600)
    parser.add_argument(
        "--prompt",
        default="Here are a few key frames of a video, discribe this video in detail.",
        help="Prompt sent to ShareCaptioner-Video. Default follows the official fast captioner intent.",
    )
    return parser.parse_args()


def _forward_4khd_7b(self, images):
    outputs = [x.convert("RGB") for x in images]
    outputs = [self.HD_transform(x, hd_num=16) for x in outputs]
    outputs = [self.model.vis_processor(x).unsqueeze(0).to(dtype=torch.half) for x in outputs]
    embeds, split = self.model.vit(outputs, self.model.plora_glb_GN, self.model.plora_sub_GN)
    embeds = self.model.vision_proj(embeds)
    embeds = torch.split(embeds, split, dim=1)
    embeds = [x.squeeze() for x in embeds]
    return embeds


@contextmanager
def custom_forward():
    from lmdeploy.vl.model.utils import rewrite_ctx

    origin_func_path = ["lmdeploy.vl.model.xcomposer2.Xcomposer2VisionModel._forward_4khd_7b"]
    rewrite_func = [_forward_4khd_7b]
    with rewrite_ctx(origin_func_path, rewrite_func):
        yield


class ImageGridDataset(Dataset):
    def __init__(self, videos_json: Path, img_grid_w: int, img_grid_h: int, img_h: int, img_w: int, prompt: str):
        self.video_dir_list = json.loads(videos_json.read_text(encoding="utf-8"))
        self.img_grid_w = img_grid_w
        self.img_grid_h = img_grid_h
        self.img_h = img_h
        self.img_w = img_w
        self.prompt = prompt

    def __len__(self):
        return len(self.video_dir_list)

    def __getitem__(self, idx):
        video_img_dir = Path(self.video_dir_list[idx])
        img_path_list = sorted(video_img_dir.glob("*.jpg"))
        expected = self.img_grid_w * self.img_grid_h
        if len(img_path_list) != expected:
            raise RuntimeError(f"{video_img_dir} must contain exactly {expected} jpg frames, got {len(img_path_list)}")
        images = [Image.open(path).convert("RGB") for path in img_path_list]
        img_width, img_height = images[0].size
        grid_image = Image.new("RGB", (self.img_grid_w * img_width, self.img_grid_h * img_height))
        for index, image in enumerate(images):
            x = (index % self.img_grid_w) * img_width
            y = (index // self.img_grid_w) * img_height
            grid_image.paste(image, (x, y))
        resample = getattr(Image, "Resampling", Image).LANCZOS
        grid_image = grid_image.resize((self.img_w, self.img_h), resample)
        return (self.prompt, grid_image), str(video_img_dir)


def custom_collate_fn(batch):
    input_list = []
    filename_list = []
    for item in batch:
        input_list.append(item[0])
        filename_list.append(item[1])
    return input_list, filename_list


def response_text(response) -> str:
    text = getattr(response, "text", None)
    if text is not None:
        return str(text).strip()
    return str(response).strip()


def main() -> int:
    args = parse_args()
    args.save_path.mkdir(parents=True, exist_ok=True)

    from lmdeploy import pipeline, ChatTemplateConfig, PytorchEngineConfig, TurbomindEngineConfig

    if args.backend == "pytorch":
        backend_config = PytorchEngineConfig(
            session_len=args.session_len,
            max_batch_size=args.batch_size,
            max_prefill_token_num=args.max_prefill_token_num,
        )
    else:
        backend_config = TurbomindEngineConfig(
            session_len=args.session_len,
            max_batch_size=args.batch_size,
            max_prefill_token_num=args.max_prefill_token_num,
        )

    model = pipeline(
        args.model_name,
        backend_config=backend_config,
        chat_template_config=ChatTemplateConfig(model_name="internlm-xcomposer2-4khd"),
        trust_remote_code=True,
    )
    dataset = ImageGridDataset(args.videos_json, args.img_grid_w, args.img_grid_h, args.img_h, args.img_w, args.prompt)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=custom_collate_fn)

    total = 0
    for batch_data, filenames in dataloader:
        with custom_forward():
            final_responses = model(batch_data)
        for filename, response in zip(filenames, final_responses):
            clip = Path(filename).name
            finish_data = {"filename": filename, "clip": clip, "response": response_text(response)}
            out_path = args.save_path / f"{clip}.json"
            out_path.write_text(json.dumps(finish_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"captioned\t{clip}\t{out_path}")
            total += 1
    print(f"captioned_total={total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
