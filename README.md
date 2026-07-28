# StereoPilot-lite Replica: Dual FullFT + Inference Acceleration

> **Version status:** This tree is the **FullFT-InferAccel-v4** branch. The 512-cache
> dual + standard AdamW + GA1 cold run, step-2-to-3 resume, and official L2R
> inference smoke passed on one RTX 5090 32 GiB.


中文说明请见 [README.zh-CN.md](README.zh-CN.md).

The `FullFT-InferAccel-v4` branch is a public-safe research framework
for StereoPilot-lite. It adds an independent L2R/R2L dual-backbone FullFT path,
keeps the v3 shared-backbone baseline, and preserves the inference acceleration
tooling.

## What changed from v3

| Area | v3 | v4 |
|---|---|---|
| Training topology | `wan_stereo`: one shared Transformer used for both directions | Adds `wan_stereo_dual`: independent L2R/R2L Transformers, closer to the paper's dual-generator topology; the v3 path remains available |
| Cache identity | Model and VAE/text-cache identity both use `wan_stereo` | Dual keeps `name = 'wan_stereo_dual'` for runs and checkpoints while using `cache_namespace = 'wan_stereo'` for compatible caches |
| Saving and validation | Shared-backbone export path | Separate L2R/R2L exports, `dual_backbone_manifest.json`, fixed experiment/rank initial seeding, artifact validation, contract tests, and VRAM monitoring |
| Inference acceleration | SageAttention and Wan VAE acceleration tools | Unchanged from v3; v4 reuses the same acceleration overlay and official inference skeleton |

v4 is an engineering replica with a topology closer to the public paper description,
not a claim of complete reproduction of the unpublished official training system.

## Choose and resolve a dual configuration

| Intended use | Training config | Dataset config | Evidence status |
|---|---|---|---|
| RTX 5090 engineering smoke: 512, standard AdamW, GA1 | [`wan_stereo_dual_fullft_smoke_512_ga1_adamw.toml`](diffusion-pipe-stereo/examples/wan_stereo_dual_fullft_smoke_512_ga1_adamw.toml) | [`wan_stereo_dataset.balanced5k_512_ga16.toml`](diffusion-pipe-stereo/examples/wan_stereo_dataset.balanced5k_512_ga16.toml) | Passed two cold updates, step-2-to-3 resume, and official L2R inference; this validates execution, not convergence or quality |
| High-memory target: 832, standard AdamW, GA16 | [`wan_stereo_dual_fullft_832_ga16_adamw_high_vram_unvalidated.toml`](diffusion-pipe-stereo/examples/wan_stereo_dual_fullft_832_ga16_adamw_high_vram_unvalidated.toml) | [`wan_stereo_dataset.balanced5k_832_ga16.toml`](diffusion-pipe-stereo/examples/wan_stereo_dataset.balanced5k_832_ga16.toml) | Configuration and contract checks passed; hardware feasibility and long-run stability are not yet validated |
| v3 shared-backbone baseline | Existing `wan_stereo_*` examples | Matching 512 or 832 dataset template | Retained for controlled shared-vs-dual comparisons |

The 512/GA16 dual path with standard AdamW is known to exceed a 32 GiB RTX 5090:
update 1 completed, then update 2 failed during the second microbatch backward.

### Where to edit the configuration

Copy the selected training and dataset TOMLs to a machine-local directory
outside the Git checkout, resolve all machine-specific paths there, and do not
commit those resolved copies. The runbook calls this external location
`$LOCAL_ROOT/configs`; keeping configs and raw telemetry outside the checkout
prevents an accidental `git add` from collecting machine paths or credentials.

- In the training TOML, set `output_dir`, `dataset` (the resolved dataset TOML,
  not a data directory), and `[model].ckpt_path`.
- In the dataset TOML, verify `size_buckets`; set every `[[directory]].path` to
  the right-eye directory, `control_path` to the matching left-eye directory,
  and `sample_manifest` to the intended manifest.
- The two balanced-5k manifests are not bundled; generate them with the fixed
  seed and domain labels documented in the dual runbook before caching.
- Gradient accumulation is controlled only by
  `gradient_accumulation_steps` in the training TOML. The `_ga16` suffix in the
  historical dataset filename does not control GA or change cache contents.
- Keep the current dual constraints: `model.type = 'wan_stereo_dual'`,
  `pipeline_stages = 1`, `model.cache_text_embeddings = true`,
  `model.stereo_loss_mode = 'cycle_recon'`, `blocks_to_swap = 0`, and no
  adapter/LoRA section.

Do **not** create a long GA16 run by changing only GA1 to GA16 in the smoke
file. The GA1 file also contains `max_steps = 2`, `warmup_steps = 0`, and
step-based saving. Start from the published 832/GA16 target template for a
long-run configuration.

### 832/GA16 on high-memory compute

The 832/GA16 template is provided so users with suitable high-memory compute can
evaluate the intended configuration; it is not an end-to-end validated recipe.
Before a long run, prepare a matching 832 cache and derive a separate two-update
preflight config with its own output directory. Only use `--trust_cache` when
videos, captions, manifests, bucket/frame count, and base VAE/text encoders all
match the existing cache.

`pipeline_stages = 1` is a hard requirement and does not split the two
Transformers across GPUs. Every data-parallel rank must have enough memory for
the complete dual parameters, gradients, activations, runtime buffers, and
unsharded standard AdamW state. With data parallelism, effective global batch
is:

```text
micro_batch_size_per_gpu x gradient_accumulation_steps x data_parallel_world_size
```

Therefore MB1 + GA16 on `N` data-parallel ranks gives global batch `16N`, not
16. A single data-parallel rank is the cleanest validation of the published
GA16 configuration. Changing GA to `16/N` (when integral) preserves global
batch 16 but creates a separately labeled experiment, not the published GA16
configuration. No minimum GPU memory for 832/GA16 is claimed; run the short
preflight first. See the
[`832/GA16 high-memory quick start`](docs/dual_backbone_training_runbook.md#7-high-memory-832ga16-quick-start)
for path resolution, cache generation, preflight validation, and long-run
handoff.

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

Prepared after-caption / before-cache data is available from the shared
[Google Drive release folder](https://drive.google.com/drive/folders/1bKKTdAPXoXW0pweWmVxcyxafQJ9Bwopb?usp=drive_link).
The Drive folder is authoritative for archive names, checksums, layouts, and QA
scope. See [`docs/model_and_data_downloads.md`](docs/model_and_data_downloads.md)
for full download and extraction instructions.

### Expanded 3D Movie Release

The current converged-stereo 3D Movie release contains **31,251 captioned
clips** in three immutable `.tar.zst` archives: Batch1 (6,858), Batch2 (6,242),
and Batch3 (18,151). In the shared Drive folder, open
`3dmovie_release_all_31251clips/`; it provides:

- `release_manifest.json`: archive names, SHA256 values, clip counts, layouts,
  and QA scope.
- `README.md`: verification, extraction, QA, cache, and training instructions.
- `wan_stereo_dataset_3dmovie_all_31251.toml`: a seven-directory dataset
  template for the current release layout.

Download all three archives and their `.sha256` sidecars, verify them, and
extract them under a common data parent without flattening `left/` or `right/`
directories. The archives do **not** include cache files; generate cache locally
for the bucket used by the selected training config. The existing fixed-seed
5k/5k runbook remains a smaller recipe and does not automatically consume the
expanded 31,251-clip release.

### Captioner Source Note

The released data packages already include `right/*.txt` captions, so normal training reproduction does not need to run the captioner again. If you add new videos and want to regenerate captions, use the repo's ShareCaptioner tools with these external upstream assets:

| Asset | Source |
|---|---|
| ShareGPT4Video official code | https://github.com/ShareGPT4Omni/ShareGPT4Video |
| ShareCaptioner-Video model | https://huggingface.co/Lin-Chen/ShareCaptioner-Video |
| Paper | https://arxiv.org/abs/2406.04325 |

These external code/model assets are not bundled in this repository. See `diffusion-pipe-stereo/docs/sharecaptioner_captioning.md` and `envs/share4video_caption_optional_5090.yml` if you want to run caption generation yourself.

## Training Replicate

The repository now exposes two explicitly different FullFT model types:

- `wan_stereo`: the v3 shared-backbone engineering baseline.
- `wan_stereo_dual`: the v4 topology with independent L2R and R2L Transformers,
  bidirectional reconstruction, and cycle loss, closer to the paper's public
  dual-generator description.

Both use the same compatible VAE/text cache namespace, `wan_stereo`; the dual
model keeps its distinct identity in logs, checkpoints, and manifests. The
training framework includes:

- ShareCaptioner-based video captions.
- Stereo4D parallel + 3D Movie converged mixed-domain training.
- `stereo_loss_mode = 'cycle_recon'`.
- `cycle_loss_weight = 0.5`.
- `cycle_detach = false`.
- Fixed-seed `sample_manifest` filtering for reproducible balanced subsets.
- Balanced 5000 Stereo4D + 5000 3D Movie training.
- Separate L2R `model.safetensors` and R2L `r2l_model.safetensors` exports.
- A dual manifest and full DeepSpeed checkpoint path.

Configuration choice, path resolution, and the GA1/GA16 evidence boundary are
summarized near the top of this README. See
[`docs/validation/dual_adamw_ga1_5090.md`](docs/validation/dual_adamw_ga1_5090.md)
for the sanitized 5090 evidence and exact supported claim, and
[`docs/dual_backbone_training_runbook.md`](docs/dual_backbone_training_runbook.md)
for the complete dual workflow.

Start with:

```text
docs/INSTALL.md
docs/training_replicate_runbook.md
docs/dual_backbone_training_runbook.md
docs/data_layout.md
docs/model_and_data_downloads.md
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
