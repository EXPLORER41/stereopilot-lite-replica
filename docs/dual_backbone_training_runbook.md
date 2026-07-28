# Dual-Backbone FullFT Runbook

This runbook covers the v4 `wan_stereo_dual` path. It keeps independent L2R
and R2L Wan Transformers, while the existing `wan_stereo` path remains the v3
shared-backbone baseline.

## Scope and limits

The current dual implementation:

- supports FullFT only;
- requires `pipeline_stages = 1`;
- requires cached text embeddings and `stereo_loss_mode = 'cycle_recon'`;
- saves L2R as `model.safetensors`, R2L as `r2l_model.safetensors`, and writes
  `dual_backbone_manifest.json`;
- uses `name = 'wan_stereo_dual'` for model identity and
  `cache_namespace = 'wan_stereo'` for compatible VAE/text caches.

`pipeline_stages = 1` means the two Transformers are not automatically split
across GPUs. A multi-GPU machine still needs sufficient memory per participating
rank unless a separate sharding/partition implementation is added.

## Public configurations

```text
diffusion-pipe-stereo/examples/wan_stereo_dual_fullft_smoke_512_ga1_adamw.toml
diffusion-pipe-stereo/examples/wan_stereo_dual_fullft_832_ga16_adamw_high_vram_unvalidated.toml
```

The first config is a two-update engineering smoke for a 32 GiB RTX 5090. The
second preserves the intended 832/GA16/AdamW training target, but is explicitly
unvalidated and requires a high-memory execution environment.

The existing dataset template contains `_ga16` in its historical filename, but
gradient accumulation is controlled by the training config. It can therefore
also be used by the GA1 smoke without changing cache contents.

## 1. Materialize local paths

From the repository root, make local copies and replace the public placeholder:

```bash
export WORKSPACE=$(pwd)
mkdir -p local_configs runs validation/dual_ga1

sed "s#/path/to/workspace#$WORKSPACE#g" \
  diffusion-pipe-stereo/examples/wan_stereo_dataset.balanced5k_512_ga16.toml \
  > local_configs/wan_stereo_dataset.balanced5k_512_ga16.toml

sed "s#/path/to/workspace#$WORKSPACE#g" \
  diffusion-pipe-stereo/examples/wan_stereo_dual_fullft_smoke_512_ga1_adamw.toml \
  > local_configs/wan_stereo_dual_fullft_smoke_512_ga1_adamw.toml
```

Do not commit the resolved configs: they contain machine-specific paths.

## 2. Prepare or verify the 512 cache

The dual path intentionally reuses `cache/wan_stereo/...`. If a cache already
matches the videos, captions, bucket, frame count, and base VAE/text encoders,
use `--trust_cache`. Otherwise generate it from the resolved config:

```bash
cd "$WORKSPACE/diffusion-pipe-stereo"
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 deepspeed --num_gpus=1 train.py --deepspeed \
  --config "$WORKSPACE/local_configs/wan_stereo_dual_fullft_smoke_512_ga1_adamw.toml" \
  --cache_only --regenerate_cache
```

## 3. Preflight the RTX 5090

The historical GA1 run peaked close to the 32 GiB limit. Use an otherwise idle
GPU and reserve at least 25 GiB of free disk for a cold two-update run. A resume
test that keeps both step-2 and step-3 states needs substantially more space.

```bash
nvidia-smi
df -h "$WORKSPACE"
```

## 4. Run the cold two-update smoke

The launcher sets the CUDA allocator before Python starts, records VRAM, and
accepts extra `train.py` arguments after the evidence directory:

```bash
cd "$WORKSPACE"
bash scripts/run_dual_512_adamw_ga1_smoke.sh \
  "$WORKSPACE/local_configs/wan_stereo_dual_fullft_smoke_512_ga1_adamw.toml" \
  "$WORKSPACE/validation/dual_ga1/cold"
```

Success requires two optimizer updates with no skipped steps and these outputs
inside the timestamped run directory:

```text
step2/model.safetensors
step2/r2l_model.safetensors
step2/dual_backbone_manifest.json
global_step2/
```

Validate both directional exports and the DeepSpeed state:

```bash
cd "$WORKSPACE/diffusion-pipe-stereo"
python tools/validate_wan_stereo_dual_artifacts.py \
  "$RUN_DIR/step2" \
  --checkpoint-dir "$RUN_DIR/global_step2"
```

## 5. Resume from step 2 to step 3

Create a local resume config by changing only `max_steps = 2` to
`max_steps = 3`; keep the same output directory and every training
hyperparameter. Then pass the timestamped run directory name, not a different
checkpoint format:

```bash
run_name=$(basename "$RUN_DIR")
bash scripts/run_dual_512_adamw_ga1_smoke.sh \
  "$WORKSPACE/local_configs/wan_stereo_dual_fullft_smoke_512_ga1_adamw_resume3.toml" \
  "$WORKSPACE/validation/dual_ga1/resume" \
  --resume_from_checkpoint "$run_name"
```

Do not describe resume as bitwise-identical reproduction: the current framework
does not persist every Python, NumPy, Torch, and CUDA RNG state. The engineering
check establishes that AdamW moments, scheduler, dataloader state, and training
can continue without resetting.

## 6. L2R inference smoke

Normal StereoPilot inference consumes the L2R `model.safetensors`. R2L remains
available for cycle training and directional evaluation. Point the official
`StereoPilot/sample.py` inference config at the validated L2R export, run the
bundled sample video, and confirm that the output is non-empty and decodable.

Do not upload the resolved configs, caches, checkpoints, safetensors, logs, or
generated videos. Record only a sanitized validation summary with source commit,
config hash, result, peak VRAM, and the supported-claim boundary.
