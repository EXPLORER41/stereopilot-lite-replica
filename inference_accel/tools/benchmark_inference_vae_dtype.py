#!/usr/bin/env python3
"""Benchmark StereoPilot inference with both attention backend and VAE dtype controls."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import sys
import time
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

from attention_backend_patch import get_attention_records, install_attention_backend, reset_attention_records  # noqa: E402
from utils.common import DTYPE_MAP, cache_video  # noqa: E402


def read_prompt(input_path: str) -> str:
    prompt_path = input_path.rsplit(".mp4", 1)[0] + ".txt"
    if not os.path.exists(prompt_path):
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
    with open(prompt_path, "r", encoding="utf-8") as handle:
        return handle.readline().strip()


def set_config_defaults(config: dict[str, Any]) -> None:
    model_config = config["model"]
    model_config["dtype"] = DTYPE_MAP[model_config["dtype"]]
    if "transformer_dtype" in model_config:
        model_config["transformer_dtype"] = DTYPE_MAP[model_config["transformer_dtype"]]


def cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def time_call(fn):
    cuda_sync()
    start = time.perf_counter()
    result = fn()
    cuda_sync()
    return result, (time.perf_counter() - start) * 1000.0


def resolve_cli_path(path_value: str, base_dir: Path) -> str:
    path = Path(path_value)
    if not path.is_absolute():
        path = base_dir / path
    return str(path.resolve())


def dtype_from_name(name: str) -> torch.dtype:
    if name == "fp32":
        return torch.float32
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    raise ValueError(f"Unsupported VAE dtype: {name}")


def apply_vae_dtype(model, device: str, vae_dtype_name: str, memory_format_name: str = "contiguous") -> torch.dtype:
    dtype = dtype_from_name(vae_dtype_name)
    model.vae.dtype = dtype
    model.vae.model.to(device=device, dtype=dtype)
    if memory_format_name == "channels_last_3d":
        for module in model.vae.model.modules():
            if isinstance(module, torch.nn.Conv3d):
                module.to(memory_format=torch.channels_last_3d)
    elif memory_format_name != "contiguous":
        raise ValueError(f"Unsupported VAE memory format: {memory_format_name}")
    model.vae.mean = model.vae.mean.to(device=device, dtype=dtype)
    model.vae.std = model.vae.std.to(device=device, dtype=dtype)
    model.vae.scale = [model.vae.mean, 1.0 / model.vae.std]
    return dtype


def compile_vae_modules(model, compile_target: str, compile_mode: str, fullgraph: bool, dynamic: bool) -> list[str]:
    """Optionally compile WanVAE submodules.

    Compilation is deliberately opt-in. The default path remains identical to
    the original benchmark so FP32/BF16/Sage baselines stay comparable.
    """
    if compile_target == "none":
        return []
    if not hasattr(torch, "compile"):
        raise RuntimeError("torch.compile is not available in this PyTorch build")

    compiled: list[str] = []

    def do_compile(module, name: str):
        compiled_module = torch.compile(
            module,
            mode=compile_mode,
            fullgraph=fullgraph,
            dynamic=dynamic,
        )
        compiled.append(name)
        return compiled_module

    if compile_target == "encoder":
        model.vae.model.encoder = do_compile(model.vae.model.encoder, "vae.model.encoder")
    elif compile_target == "decoder":
        model.vae.model.decoder = do_compile(model.vae.model.decoder, "vae.model.decoder")
    elif compile_target == "decoder_heavy_blocks":
        heavy_indices = [8, 9, 10, 11, 12, 13, 14]
        for idx in heavy_indices:
            module = model.vae.model.decoder.upsamples[idx]
            model.vae.model.decoder.upsamples[idx] = do_compile(
                module,
                f"vae.model.decoder.upsamples.{idx}",
            )
    elif compile_target == "decoder_upsample_children":
        for idx, module in enumerate(model.vae.model.decoder.upsamples):
            model.vae.model.decoder.upsamples[idx] = do_compile(
                module,
                f"vae.model.decoder.upsamples.{idx}",
            )
    elif compile_target == "encoder_decoder":
        model.vae.model.encoder = do_compile(model.vae.model.encoder, "vae.model.encoder")
        model.vae.model.decoder = do_compile(model.vae.model.decoder, "vae.model.decoder")
    elif compile_target == "vae_model":
        model.vae.model = do_compile(model.vae.model, "vae.model")
    else:
        raise ValueError(f"Unsupported compile target: {compile_target}")
    return compiled


def decode_vae_model_list_accumulate(vae_model, z: torch.Tensor, scale) -> torch.Tensor:
    """WanVAE decode with official one-frame causal calls and one final cat.

    The upstream implementation repeatedly concatenates along time inside the
    decode loop. This keeps the exact one-latent-step decoder semantics but
    avoids repeatedly copying the growing output tensor.
    """
    vae_model.clear_cache()
    if isinstance(scale[0], torch.Tensor):
        z = z / scale[1].view(1, vae_model.z_dim, 1, 1, 1) + scale[0].view(1, vae_model.z_dim, 1, 1, 1)
    else:
        z = z / scale[1] + scale[0]

    x = vae_model.conv2(z)
    outs = []
    for i in range(x.shape[2]):
        vae_model._conv_idx = [0]
        outs.append(
            vae_model.decoder(
                x[:, :, i : i + 1, :, :],
                feat_cache=vae_model._feat_map,
                feat_idx=vae_model._conv_idx,
            )
        )
    out = torch.cat(outs, dim=2)
    vae_model.clear_cache()
    return out


def maybe_channels_last_3d(x: torch.Tensor, memory_format_name: str) -> torch.Tensor:
    if memory_format_name == "channels_last_3d" and x.dim() == 5:
        return x.contiguous(memory_format=torch.channels_last_3d)
    return x


def decode_vae_model_chunked(vae_model, z: torch.Tensor, scale, chunk_size: int) -> torch.Tensor:
    """Experimental WanVAE decode with multiple latent frames per decoder call.

    Official WanVAE decodes one latent timestep per decoder invocation while
    carrying causal feature caches. The decoder itself accepts T > 1, so this
    tests whether larger chunks can reduce repeated Python/module overhead while
    preserving the same causal-cache semantics.
    """
    if chunk_size <= 1:
        return vae_model.decode(z, scale)

    vae_model.clear_cache()
    if isinstance(scale[0], torch.Tensor):
        z = z / scale[1].view(1, vae_model.z_dim, 1, 1, 1) + scale[0].view(1, vae_model.z_dim, 1, 1, 1)
    else:
        z = z / scale[1] + scale[0]

    x = vae_model.conv2(z)
    outs = []
    for start in range(0, x.shape[2], chunk_size):
        vae_model._conv_idx = [0]
        chunk = x[:, :, start : start + chunk_size, :, :]
        outs.append(
            vae_model.decoder(
                chunk,
                feat_cache=vae_model._feat_map,
                feat_idx=vae_model._conv_idx,
            )
        )
    out = torch.cat(outs, dim=2)
    vae_model.clear_cache()
    return out


def has_bad_values(value) -> bool:
    if isinstance(value, torch.Tensor):
        return bool(torch.isnan(value).any().item() or torch.isinf(value).any().item())
    if isinstance(value, (list, tuple)):
        return any(has_bad_values(item) for item in value)
    return False


def collect_env() -> dict[str, Any]:
    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        env["cuda_device"] = torch.cuda.get_device_name(0)
        env["cuda_capability"] = torch.cuda.get_device_capability(0)
    for module_name in ("flash_attn", "flash_attn_interface", "sageattention", "xformers"):
        try:
            module = __import__(module_name)
            env[f"{module_name}_available"] = True
            env[f"{module_name}_version"] = getattr(module, "__version__", "unknown")
        except Exception:
            env[f"{module_name}_available"] = False
    return env


def profiled_sample(model, config: dict[str, Any], prompt: str, input_path: str, args):
    device = args.device
    stage: dict[str, float] = {}
    vae_dtype = dtype_from_name(args.vae_dtype)

    model.transformer.eval()
    model.vae.scale = [model.vae.mean, 1.0 / model.vae.std]
    preprocessor = model.get_preprocess_media_file_fn()

    def preprocess_video():
        return preprocessor(
            (None, input_path),
            mask_filepath=None,
            size_bucket=(args.width, args.height, args.frames),
        )[0][0].unsqueeze(0)

    tensor, stage["preprocess_video_ms"] = time_call(preprocess_video)

    def encode_video():
        return model.vae.model.encode(
            maybe_channels_last_3d(tensor.to(device=device, dtype=vae_dtype), args.vae_memory_format),
            model.vae.scale,
        ).squeeze()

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

    seed = args.seed if args.seed >= 0 else random.randint(0, sys.maxsize)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    context, stage["text_encode_ms"] = time_call(lambda: model.text_encoder([prompt], device))

    @contextmanager
    def noop_no_sync():
        yield

    no_sync = getattr(model.transformer, "no_sync", noop_no_sync)
    latents = [latents_video_condition]
    arg_c = {"context": context, "seq_len": seq_len}

    with amp.autocast(dtype=config["model"]["dtype"]), torch.no_grad(), no_sync():
        def transformer_forward():
            timestep = torch.tensor([1], device=device)
            return model.transformer(
                latents,
                t=timestep,
                domain_label=args.domain_label,
                **arg_c,
            )[0]

        noise_pred_cond, stage["transformer_forward_ms"] = time_call(transformer_forward)
        def decode_video():
            if args.vae_decode_accumulate == "list" and args.vae_decode_chunk_size <= 1:
                with amp.autocast(dtype=model.vae.dtype):
                    decoded = decode_vae_model_list_accumulate(
                        model.vae.model,
                        maybe_channels_last_3d(noise_pred_cond.unsqueeze(0), args.vae_memory_format),
                        model.vae.scale,
                    )
                    return [decoded.float().clamp_(-1, 1).squeeze(0)]
            if args.vae_decode_chunk_size <= 1:
                return model.vae.decode(noise_pred_cond.unsqueeze(0))
            with amp.autocast(dtype=model.vae.dtype):
                decoded = decode_vae_model_chunked(
                    model.vae.model,
                    maybe_channels_last_3d(noise_pred_cond.unsqueeze(0), args.vae_memory_format),
                    model.vae.scale,
                    args.vae_decode_chunk_size,
                )
                return [decoded.float().clamp_(-1, 1).squeeze(0)]

        videos, stage["vae_decode_ms"] = time_call(decode_video)

    bad_values = {
        "input_tensor": has_bad_values(tensor),
        "latent_condition": has_bad_values(latents_video_condition),
        "transformer_output": has_bad_values(noise_pred_cond),
        "decoded_video": has_bad_values(videos),
    }

    output_path = None
    if not args.no_save:
        output_path = os.path.join(args.output_dir, os.path.basename(input_path))
        _, stage["save_video_ms"] = time_call(
            lambda: cache_video(
                tensor=videos[0][None],
                save_file=output_path,
                fps=16,
                nrow=1,
                normalize=True,
                value_range=(-1, 1),
            )
        )
    else:
        stage["save_video_ms"] = 0.0

    return videos[0], stage, {
        "output": output_path,
        "latent_shape": list(latents_video_condition.shape),
        "seq_len": int(seq_len),
        "bad_values": bad_values,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark StereoPilot inference with VAE dtype and attention backend")
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backend", default="native", choices=["native", "sdpa", "sageattention"])
    parser.add_argument("--vae-dtype", default="fp32", choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--vae-memory-format", default="contiguous", choices=["contiguous", "channels_last_3d"])
    parser.add_argument(
        "--compile-vae",
        default="none",
        choices=["none", "encoder", "decoder", "decoder_heavy_blocks", "decoder_upsample_children", "encoder_decoder", "vae_model"],
    )
    parser.add_argument("--compile-mode", default="reduce-overhead", choices=["default", "reduce-overhead", "max-autotune"])
    parser.add_argument("--compile-fullgraph", action="store_true")
    parser.add_argument("--compile-dynamic", action="store_true")
    parser.add_argument("--vae-decode-chunk-size", type=int, default=1)
    parser.add_argument("--vae-decode-accumulate", default="official", choices=["official", "list"])
    parser.add_argument("--profile-attention", action="store_true")
    parser.add_argument("--max-attention-records", type=int, default=10000)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--frames", type=int, default=81)
    parser.add_argument("--domain-label", type=int, default=1)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--json", default=None)
    args = parser.parse_args()

    invocation_cwd = Path.cwd()
    args.config = resolve_cli_path(args.config, invocation_cwd)
    args.input = resolve_cli_path(args.input, invocation_cwd)
    args.output_dir = resolve_cli_path(args.output_dir, invocation_cwd)
    if args.json:
        args.json = resolve_cli_path(args.json, invocation_cwd)

    os.makedirs(args.output_dir, exist_ok=True)
    reset_attention_records()

    with open(args.config, "r", encoding="utf-8") as handle:
        config = json.loads(json.dumps(toml.load(handle)))
    set_config_defaults(config)

    # StereoPilot's official TOML uses relative checkpoint paths such as
    # ./ckpt/Wan2.1-T2V-1.3B. Run model construction from the StereoPilot
    # checkout so commands work from either the repository root or StereoPilot/.
    os.chdir(PROJECT_ROOT)

    from models import StereoPilot  # noqa: WPS433

    install_attention_backend(
        args.backend,
        profile=args.profile_attention,
        max_records=args.max_attention_records,
        fallback_to_native=True,
    )

    def load_model():
        model = StereoPilot.StereoPilotPipeline(config)
        model.load_diffusion_model()
        model.register_custom_op()
        model.transformer.eval()
        torch.set_grad_enabled(False)
        return model

    model, load_model_ms = time_call(load_model)
    compiled_modules: list[str] = []

    def move_model():
        model.transformer.to(args.device)
        apply_vae_dtype(model, args.device, args.vae_dtype, args.vae_memory_format)
        model.text_encoder.model.to(args.device)

    _, move_model_ms = time_call(move_model)
    if args.compile_vae != "none":
        print(
            f"Compiling VAE target={args.compile_vae}, mode={args.compile_mode}, "
            f"fullgraph={args.compile_fullgraph}, dynamic={args.compile_dynamic}"
        )
        compiled_modules = compile_vae_modules(
            model,
            args.compile_vae,
            args.compile_mode,
            fullgraph=args.compile_fullgraph,
            dynamic=args.compile_dynamic,
        )
    prompt = read_prompt(args.input)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    runs = []
    total_runs = args.warmup + args.repeat
    last_video = None
    for run_idx in range(total_runs):
        is_warmup = run_idx < args.warmup
        video, stage_timings, extra = profiled_sample(model, config, prompt, args.input, args)
        last_video = video
        runs.append(
            {
                "run_index": run_idx,
                "warmup": is_warmup,
                "stage_timings_ms": stage_timings,
                **extra,
            }
        )
        print(f"run={run_idx} warmup={is_warmup} backend={args.backend} vae_dtype={args.vae_dtype} stages={stage_timings}")

    result = {
        "config": args.config,
        "input": args.input,
        "output_dir": args.output_dir,
        "invocation_cwd": str(invocation_cwd),
        "stereopilot_root": str(PROJECT_ROOT),
        "backend": args.backend,
        "vae_dtype": args.vae_dtype,
        "vae_memory_format": args.vae_memory_format,
        "compile_vae": args.compile_vae,
        "compile_mode": args.compile_mode,
        "compile_fullgraph": args.compile_fullgraph,
        "compile_dynamic": args.compile_dynamic,
        "compiled_modules": compiled_modules,
        "vae_decode_chunk_size": args.vae_decode_chunk_size,
        "vae_decode_accumulate": args.vae_decode_accumulate,
        "vae_param_dtype": str(next(model.vae.model.parameters()).dtype),
        "vae_mean_dtype": str(model.vae.mean.dtype),
        "model_dtype": str(config["model"]["dtype"]),
        "transformer_dtype": str(config["model"].get("transformer_dtype")),
        "load_model_ms": load_model_ms,
        "move_model_ms": move_model_ms,
        "runs": runs,
        "attention_records": get_attention_records(),
        "env": collect_env(),
        "peak_memory_mb": (torch.cuda.max_memory_allocated() / 1024 / 1024) if torch.cuda.is_available() else None,
    }

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"backend": args.backend, "vae_dtype": args.vae_dtype, "peak_memory_mb": result["peak_memory_mb"]}, indent=2))


if __name__ == "__main__":
    main()
