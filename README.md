# StereoPilot-lite Replica: FullFT + Inference Acceleration

> **Version status:** This branch is **v3 / current recommended release**. It is the preferred entry point for group members who want to reproduce the latest training pipeline and inference acceleration workflow.


中文说明请见 [README.zh-CN.md](README.zh-CN.md).

This branch, `FullFT-InferAccel-v3`, is a public-safe research framework for StereoPilot-lite. It combines the latest full-parameter training replication pipeline with the latest inference acceleration tooling.

The repository contains code, configuration templates, runbooks, and placeholder directories only. It does **not** include model weights, prepared datasets, caches, checkpoints, exported safetensors, raw movies, or generated videos.

## Repository Layout

| Path | Purpose |
|---|---|
| `StereoPilot/` | Public StereoPilot inference skeleton, including `sample.py`, `models/`, `toml/`, `utils/`, and small official sample inputs. Download checkpoints into `StereoPilot/ckpt/` before inference. |
| `diffusion-pipe-stereo/` | Main full-parameter training replicate code. Includes Wan/StereoPilot training, `cycle_recon` loss, ShareCaptioner caption tools, fixed-seed subset manifests, QA, cache generation, and official-format exporter. |
| `inference_accel/` | Inference acceleration overlay. Includes SageAttention backend patching, BF16 VAE, `channels_last_3d`, VAE encoder/decoder `torch.compile`, stage profiling, and multi-sample quality evaluation. |
| `docs/` | Runbooks and notes for installation, training replication, inference acceleration, data layout, model/data placement, and experiment conclusions. |
| `envs/` | Reference Conda environment files for the RTX 5090 / CUDA 12.8 setup. |
| `data/` | Placeholder for prepared training datasets. Real `left/*.mp4`, `right/*.mp4`, captions, and caches are not committed. |
| `datasets/` | Placeholder for raw or externally downloaded datasets. Raw data is not committed. |
| `models/` | Placeholder notes for external model assets. Real weights are not committed. |
| `runs/` | Placeholder for training outputs. Real logs, checkpoints, and DeepSpeed states are not committed. |
| `stereopilot_exports/` | Placeholder for exported official-format safetensors and inference outputs. Real exports are not committed. |
| `scripts/` | Repository safety and layout checks. Use these before committing or pushing. |

## External Artifacts Required

This repository does not ship model weights. Download the official checkpoints from their original sources and place them under `StereoPilot/ckpt/`.

| Artifact | Official source | Local path |
|---|---|---|
| StereoPilot model weights | [KlingTeam/StereoPilot](https://huggingface.co/KlingTeam/StereoPilot) | `StereoPilot/ckpt/StereoPilot.safetensors` |
| Wan2.1 base model | [Wan-AI/Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) | `StereoPilot/ckpt/Wan2.1-T2V-1.3B/` |

Recommended download commands:

```bash
pip install "huggingface_hub[cli]"
huggingface-cli download KlingTeam/StereoPilot StereoPilot.safetensors --local-dir StereoPilot/ckpt
huggingface-cli download Wan-AI/Wan2.1-T2V-1.3B --local-dir StereoPilot/ckpt/Wan2.1-T2V-1.3B
```

Do not commit downloaded checkpoints to this repository.

Prepared training data should follow this layout:

```text
data/<dataset_name>/
  left/
    clip_000001.mp4
  right/
    clip_000001.mp4
    clip_000001.txt
    cache/wan_stereo/cache_<bucket>/
```

## Processed Dataset Release

For internal research sharing, a prepared after-caption / before-cache dataset release is available on Google Drive:

```text
Link: https://drive.google.com/drive/folders/1bKKTdAPXoXW0pweWmVxcyxafQJ9Bwopb?usp=drive_link
```

The shared folder contains two dataset archives and their SHA256 checksum files:

| Archive | Contents | Extract under | Resulting local path |
|---|---|---|---|
| `stereo4d_hf_all_usable_832x480_sharecaptioner_after_caption_before_cache.tar.zst` | Stereo4D-derived parallel data, 6241 captioned left/right pairs | repository `data/` | `data/stereo4d_hf_all_usable_832x480_sharecaptioner/` |
| `3dmovie_all_832x480_sharecaptioner_84f_after_caption_before_cache.tar.zst` | 3D Movie converged data, 6858 captioned left/right pairs | repository `data/` | `data/3dmovie_all_832x480_sharecaptioner_84f/` |

Example extraction workflow:

```bash
cd /path/to/downloaded/StereoPilot_release
sha256sum -c stereo4d_hf_all_usable_832x480_sharecaptioner_after_caption_before_cache.tar.zst.sha256
sha256sum -c 3dmovie_all_832x480_sharecaptioner_84f_after_caption_before_cache.tar.zst.sha256

mkdir -p /path/to/stereopilot-lite-replica/data
tar -I zstd -xf stereo4d_hf_all_usable_832x480_sharecaptioner_after_caption_before_cache.tar.zst \
  -C /path/to/stereopilot-lite-replica/data
tar -I zstd -xf 3dmovie_all_832x480_sharecaptioner_84f_after_caption_before_cache.tar.zst \
  -C /path/to/stereopilot-lite-replica/data
```

These archives intentionally do **not** include cache files. The public default recipe uses the official-aligned `832x480x81` bucket; the `512x288x81` configs are kept as faster low-cost variants.

### Captioner Source Note

The released data packages already include `right/*.txt` captions, so normal training reproduction does not need to run the captioner again. If you add new videos and want to regenerate captions, use the repo's ShareCaptioner tools with these external upstream assets:

| Asset | Source |
|---|---|
| ShareGPT4Video official code | https://github.com/ShareGPT4Omni/ShareGPT4Video |
| ShareCaptioner-Video model | https://huggingface.co/Lin-Chen/ShareCaptioner-Video |
| Paper | https://arxiv.org/abs/2406.04325 |

These external code/model assets are not bundled in this repository. See `diffusion-pipe-stereo/docs/sharecaptioner_captioning.md` and `envs/share4video_caption_optional_5090.yml` if you want to run caption generation yourself.

## Training Replicate

The current training replicate targets a full-parameter StereoPilot-style pipeline rather than LoRA. It includes:

- ShareCaptioner-based video captions.
- Stereo4D parallel + 3D Movie converged mixed-domain training.
- `stereo_loss_mode = 'cycle_recon'`.
- `cycle_loss_weight = 0.5`.
- `cycle_detach = false`.
- Fixed-seed `sample_manifest` filtering for reproducible balanced subsets.
- Balanced 5000 Stereo4D + 5000 3D Movie training.
- Public default bucket is `832x480x81`; `512x288x81` is kept as a fast variant.
- `gradient_accumulation_steps = 16`, giving effective batch size 16 on one GPU.
- 10 epochs, with checkpoints saved every 2 epochs.
- Export to official StereoPilot-compatible safetensors.

Start with:

```text
docs/INSTALL.md
docs/training_replicate_runbook.md
docs/data_layout.md
docs/model_and_data_downloads.md
```

Key example configs:

```text
# Public default, official-aligned bucket
diffusion-pipe-stereo/examples/wan_stereo_dataset.balanced5k_832_ga16.toml
diffusion-pipe-stereo/examples/wan_stereo_fullft_balanced5k_832_ga16_10epoch.toml

# Faster low-cost variant
diffusion-pipe-stereo/examples/wan_stereo_dataset.balanced5k_512_ga16.toml
diffusion-pipe-stereo/examples/wan_stereo_fullft_balanced5k_512_ga16_10epoch.toml
```

## Inference Acceleration

The current practical acceleration path is:

```text
SageAttention + BF16 VAE + channels_last_3d + torch.compile(encoder_decoder)
```

The inference overlay supports comparisons among:

- Original native StereoPilot inference.
- SageAttention-only transformer acceleration.
- BF16 Wan VAE.
- BF16 Wan VAE + `channels_last_3d`.
- BF16 Wan VAE + `channels_last_3d` + VAE encoder/decoder compile.

The evaluation tools record:

- Stage timing: preprocess, VAE encode, text encode, transformer forward, VAE decode, save video.
- End-to-end latency.
- Peak VRAM.
- Optimized-vs-original output fidelity as an acceleration guardrail.
- Output-vs-GT metrics when a right-eye ground truth video is available.
- Multi-sample manifests and summaries.

Start with:

```text
docs/INSTALL.md
docs/inference_acceleration_runbook.md
docs/attention_and_vae_accel_notes.md
```

Key tools:

```text
inference_accel/tools/attention_backend_patch.py
inference_accel/tools/benchmark_inference_vae_dtype.py
inference_accel/tools/run_vae_accel_multisample_eval.py
inference_accel/tools/compare_video_outputs.py
inference_accel/tools/profile_stereopilot_inference.py
inference_accel/tools/profile_wan_vae_internal.py
```

## What Is Not Included

The following artifacts are intentionally excluded from Git:

```text
*.safetensors
*.pt / *.pth / *.ckpt
training videos (*.mp4 / *.mkv)
cache/
runs/
caption_runs/
accel_outputs/
real files under stereopilot_exports/
raw movie files
prepared datasets
DeepSpeed global_step*
```

This keeps the repository lightweight, public-safe, and reproducible. To run experiments, prepare the external assets according to the docs and generate caches locally.

## Safety Checks

Before committing or pushing, run:

```bash
bash scripts/pre_push_safety_check.sh
bash scripts/check_workspace_layout.sh
```

These scripts check for accidental weights, videos, caches, runs, large files, local paths, and missing essential files.
