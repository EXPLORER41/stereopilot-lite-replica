#!/usr/bin/env python3
"""Profile WanVAE internals inside the StereoPilot inference path.

This script is intentionally standalone so it can be copied into an isolated
remote sandbox without changing the official StereoPilot code. It times both
coarse WanVAE stages and selected decoder sublayers with CUDA synchronization
around hooks. The hook timings are diagnostic, not production timings.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import toml
import torch
import torch.cuda.amp as amp

REPO_ROOT = Path(__file__).resolve().parents[2]
ACCEL_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(os.environ.get("STEREOPILOT_ROOT", REPO_ROOT / "StereoPilot")).resolve()
for import_root in (Path(__file__).resolve().parent, ACCEL_ROOT, PROJECT_ROOT):
    import_root_str = str(import_root)
    if import_root_str not in sys.path:
        sys.path.insert(0, import_root_str)

from utils.common import DTYPE_MAP  # noqa: E402


def cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def time_call(fn):
    cuda_sync()
    start = time.perf_counter()
    result = fn()
    cuda_sync()
    return result, (time.perf_counter() - start) * 1000.0


def dtype_from_name(name: str) -> torch.dtype:
    if name == "fp32":
        return torch.float32
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    raise ValueError(f"Unsupported VAE dtype: {name}")


def set_config_defaults(config: dict[str, Any]) -> None:
    model_config = config["model"]
    model_config["dtype"] = DTYPE_MAP[model_config["dtype"]]
    if "transformer_dtype" in model_config:
        model_config["transformer_dtype"] = DTYPE_MAP[model_config["transformer_dtype"]]


def apply_vae_dtype(model, device: str, vae_dtype_name: str) -> torch.dtype:
    dtype = dtype_from_name(vae_dtype_name)
    model.vae.dtype = dtype
    model.vae.model.to(device=device, dtype=dtype)
    model.vae.mean = model.vae.mean.to(device=device, dtype=dtype)
    model.vae.std = model.vae.std.to(device=device, dtype=dtype)
    model.vae.scale = [model.vae.mean, 1.0 / model.vae.std]
    return dtype


def read_prompt(input_path: str) -> str:
    prompt_path = input_path.rsplit(".mp4", 1)[0] + ".txt"
    if not os.path.exists(prompt_path):
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
    with open(prompt_path, "r", encoding="utf-8") as handle:
        return handle.readline().strip()


class ModuleTimer:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []
        self.summary: dict[str, dict[str, float]] = defaultdict(
            lambda: {"calls": 0, "total_ms": 0.0, "max_ms": 0.0}
        )
        self._starts: dict[int, tuple[str, float]] = {}

    def add_module(self, module: torch.nn.Module, name: str):
        def pre_hook(_module, _inputs):
            cuda_sync()
            self._starts[id(_module)] = (name, time.perf_counter())

        def post_hook(_module, _inputs, output):
            cuda_sync()
            stored = self._starts.pop(id(_module), None)
            if stored is None:
                return output
            module_name, start = stored
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            shape = None
            if isinstance(output, torch.Tensor):
                shape = list(output.shape)
            rec = {"name": module_name, "elapsed_ms": elapsed_ms, "output_shape": shape}
            self.records.append(rec)
            item = self.summary[module_name]
            item["calls"] += 1
            item["total_ms"] += elapsed_ms
            item["max_ms"] = max(item["max_ms"], elapsed_ms)
            return output

        return [module.register_forward_pre_hook(pre_hook), module.register_forward_hook(post_hook)]


def install_vae_hooks(vae_model, include_detail: bool) -> tuple[ModuleTimer, list[Any]]:
    timer = ModuleTimer()
    handles: list[Any] = []

    coarse_modules = {
        "encoder.conv1": vae_model.encoder.conv1,
        "encoder.downsamples": vae_model.encoder.downsamples,
        "encoder.middle": vae_model.encoder.middle,
        "encoder.head": vae_model.encoder.head,
        "post_encoder.conv1": vae_model.conv1,
        "pre_decoder.conv2": vae_model.conv2,
        "decoder.conv1": vae_model.decoder.conv1,
        "decoder.middle": vae_model.decoder.middle,
        "decoder.upsamples": vae_model.decoder.upsamples,
        "decoder.head": vae_model.decoder.head,
    }
    for name, module in coarse_modules.items():
        handles.extend(timer.add_module(module, name))

    if include_detail:
        for idx, module in enumerate(vae_model.decoder.upsamples):
            handles.extend(timer.add_module(module, f"decoder.upsamples.{idx:02d}.{module.__class__.__name__}"))

    return timer, handles


def summarize_timer(timer: ModuleTimer) -> list[dict[str, Any]]:
    rows = []
    for name, item in timer.summary.items():
        calls = int(item["calls"])
        total = float(item["total_ms"])
        rows.append(
            {
                "name": name,
                "calls": calls,
                "total_ms": total,
                "avg_ms": total / calls if calls else 0.0,
                "max_ms": float(item["max_ms"]),
            }
        )
    return sorted(rows, key=lambda r: r["total_ms"], reverse=True)


def write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = []
    lines.append("# WanVAE Internal Profile")
    lines.append("")
    lines.append(f"Input: `{report['input']}`")
    lines.append(f"VAE dtype: `{report['vae_dtype']}`")
    lines.append(f"Latent shape: `{report['latent_shape']}`")
    lines.append("")
    lines.append("## Stage Timing")
    lines.append("")
    lines.append("| stage | ms |")
    lines.append("|---|---:|")
    for key, value in report["stage_timings_ms"].items():
        lines.append(f"| {key} | {value:.3f} |")
    lines.append("")
    lines.append("## VAE Module Timing")
    lines.append("")
    lines.append("| module | calls | total ms | avg ms | max ms |")
    lines.append("|---|---:|---:|---:|---:|")
    for row in report["module_summary"]:
        lines.append(
            f"| {row['name']} | {row['calls']} | {row['total_ms']:.3f} | "
            f"{row['avg_ms']:.3f} | {row['max_ms']:.3f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile WanVAE internals in StereoPilot inference")
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--vae-dtype", choices=["fp32", "bf16", "fp16"], default="bf16")
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--frames", type=int, default=81)
    parser.add_argument("--domain-label", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--detail", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as handle:
        config = json.loads(json.dumps(toml.load(handle)))
    set_config_defaults(config)

    from models import StereoPilot  # noqa: E402

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_grad_enabled(False)

    model = StereoPilot.StereoPilotPipeline(config)
    model.load_diffusion_model()
    model.register_custom_op()
    model.transformer.to(args.device)
    model.text_encoder.model.to(args.device)
    apply_vae_dtype(model, args.device, args.vae_dtype)

    timer, handles = install_vae_hooks(model.vae.model, include_detail=args.detail)
    stage: dict[str, float] = {}
    prompt = read_prompt(args.input)
    preprocessor = model.get_preprocess_media_file_fn()

    try:
        tensor, stage["preprocess_video_ms"] = time_call(
            lambda: preprocessor(
                (None, args.input),
                mask_filepath=None,
                size_bucket=(args.width, args.height, args.frames),
            )[0][0].unsqueeze(0)
        )

        vae_dtype = dtype_from_name(args.vae_dtype)
        def encode_video():
            with amp.autocast(enabled=vae_dtype != torch.float32, dtype=vae_dtype):
                return model.vae.model.encode(
                    tensor.to(device=args.device, dtype=vae_dtype),
                    model.vae.scale,
                ).float().squeeze()

        latents_video_condition, stage["vae_encode_ms"] = time_call(encode_video)

        target_shape = latents_video_condition.shape
        seq_len = (
            math.ceil(
                (target_shape[2] * target_shape[3])
                / (model.patch_size[1] * model.patch_size[2])
                * target_shape[1]
                / model.sp_size
            )
            * model.sp_size
        )
        context, stage["text_encode_ms"] = time_call(lambda: model.text_encoder([prompt], args.device))

        @contextmanager
        def noop_no_sync():
            yield

        no_sync = getattr(model.transformer, "no_sync", noop_no_sync)
        with amp.autocast(dtype=config["model"]["dtype"]), torch.no_grad(), no_sync():
            def transformer_forward():
                timestep = torch.tensor([1], device=args.device)
                return model.transformer(
                    [latents_video_condition],
                    t=timestep,
                    domain_label=args.domain_label,
                    context=context,
                    seq_len=seq_len,
                )[0]

            noise_pred_cond, stage["transformer_forward_ms"] = time_call(transformer_forward)

        def decode_video():
            with amp.autocast(enabled=vae_dtype != torch.float32, dtype=vae_dtype):
                return (
                    model.vae.model.decode(noise_pred_cond.unsqueeze(0), model.vae.scale)
                    .float()
                    .clamp_(-1, 1)
                    .squeeze(0)
                )

        with torch.no_grad():
            videos, stage["vae_decode_ms"] = time_call(
                decode_video
            )

        stage["total_profiled_ms"] = sum(stage.values())
        report = {
            "config": args.config,
            "input": args.input,
            "vae_dtype": args.vae_dtype,
            "vae_param_dtype": str(next(model.vae.model.parameters()).dtype),
            "stage_timings_ms": stage,
            "latent_shape": list(latents_video_condition.shape),
            "decoded_shape": list(videos.shape),
            "seq_len": int(seq_len),
            "module_summary": summarize_timer(timer),
            "module_records": timer.records,
            "detail": args.detail,
        }
    finally:
        for handle in handles:
            handle.remove()

    out_json = Path(args.output_json)
    out_md = Path(args.output_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown(out_md, report)
    print(out_md)
    print(out_json)


if __name__ == "__main__":
    main()
