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
rank unless a separate sharding/partition implementation is added. The public
v4 configuration does not enable model or optimizer sharding. With data
parallelism, effective global batch is
`micro_batch_size_per_gpu * gradient_accumulation_steps * data_parallel_world_size`.

## Public configurations

```text
diffusion-pipe-stereo/examples/wan_stereo_dual_fullft_smoke_512_ga1_adamw.toml
diffusion-pipe-stereo/examples/wan_stereo_dual_fullft_832_ga16_adamw_high_vram_unvalidated.toml
```

The first config is a two-update engineering smoke for a 32 GiB RTX 5090. The
second preserves the intended 832/GA16/AdamW training target, but is explicitly
unvalidated. It is a structurally checked starting point for high-memory
evaluation, not evidence that a particular accelerator can run it or that it is
stable for ten epochs.

The existing dataset template contains `_ga16` in its historical filename, but
gradient accumulation is controlled by the training config. It can therefore
also be used by the GA1 smoke without changing cache contents.

## Keep machine-local artifacts outside the Git checkout

Run this initialization once from the repository root for either the 512 or 832
path. A custom `STEREOPILOT_LOCAL_ROOT` must be absolute. Canonicalization with
`pwd -P` also rejects a symlink or `..` path that resolves back inside the Git
checkout:

```bash
export WORKSPACE="$(pwd -P)"
task_local_root="${STEREOPILOT_LOCAL_ROOT:-$(dirname "$WORKSPACE")/stereopilot-v4-local}"
case "$task_local_root" in
  /*) ;;
  *) echo 'STEREOPILOT_LOCAL_ROOT must be an absolute path' >&2; exit 1 ;;
esac
mkdir -p "$task_local_root"
export LOCAL_ROOT="$(cd "$task_local_root" && pwd -P)"
case "$LOCAL_ROOT/" in
  "$WORKSPACE/"*) echo 'LOCAL_ROOT must be outside the Git checkout' >&2; exit 1 ;;
esac
unset task_local_root
```

## 1. Materialize the 512/GA1 local paths

From the repository root, make local copies and replace the public placeholder:

```bash
export DATASET_CONFIG_512="$LOCAL_ROOT/configs/wan_stereo_dataset.balanced5k_512_ga16.toml"
export TRAIN_CONFIG_512="$LOCAL_ROOT/configs/wan_stereo_dual_fullft_smoke_512_ga1_adamw.toml"
mkdir -p \
  "$LOCAL_ROOT/configs" \
  "$LOCAL_ROOT/manifests" \
  "$LOCAL_ROOT/runs" \
  "$LOCAL_ROOT/validation/dual_ga1"

sed "s#/path/to/workspace#$WORKSPACE#g" \
  diffusion-pipe-stereo/examples/wan_stereo_dataset.balanced5k_512_ga16.toml \
  > "$DATASET_CONFIG_512"

sed "s#/path/to/workspace#$WORKSPACE#g" \
  diffusion-pipe-stereo/examples/wan_stereo_dual_fullft_smoke_512_ga1_adamw.toml \
  > "$TRAIN_CONFIG_512"
```

In the resolved training TOML, set `output_dir` to an absolute path below
`$LOCAL_ROOT/runs` and `dataset` to `$DATASET_CONFIG_512`. The two balanced-5k
manifests are not bundled. Follow
[`Create fixed-seed subset manifests`](training_replicate_runbook.md#2-create-fixed-seed-subset-manifests),
write both outputs under `$LOCAL_ROOT/manifests`, and update the two
`sample_manifest` entries in `$DATASET_CONFIG_512`.

Before caching, verify every resolved reference and keep all configs/evidence
outside the checkout:

```bash
python - "$TRAIN_CONFIG_512" "$DATASET_CONFIG_512" "$WORKSPACE" <<'PY'
import sys
import tomllib
from pathlib import Path

train_path = Path(sys.argv[1]).resolve()
dataset_path = Path(sys.argv[2]).resolve()
repo_path = Path(sys.argv[3]).resolve()

with open(train_path, 'rb') as handle:
    train = tomllib.load(handle)
with open(dataset_path, 'rb') as handle:
    dataset = tomllib.load(handle)

assert Path(train['dataset']).resolve() == dataset_path
assert Path(train['model']['ckpt_path']).is_dir()
output_dir = Path(train['output_dir']).resolve()
assert output_dir != repo_path and repo_path not in output_dir.parents
assert dataset['size_buckets'] == [[512, 288, 81]]
for entry in dataset['directory']:
    assert Path(entry['path']).is_dir(), entry['path']
    assert Path(entry['control_path']).is_dir(), entry['control_path']
    assert Path(entry['sample_manifest']).is_file(), entry['sample_manifest']
print('resolved 512 paths OK')
PY
```

Resolved configs contain machine-specific paths and raw telemetry can contain
the launched command; neither may be committed.

## 2. Prepare or verify the 512 cache

The dual path intentionally reuses `cache/wan_stereo/...`. If a cache already
matches the videos, captions, bucket, frame count, and base VAE/text encoders,
use `--trust_cache`. Otherwise generate it from the resolved config:

```bash
cd "$WORKSPACE/diffusion-pipe-stereo"
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 deepspeed --num_gpus=1 train.py --deepspeed \
  --config "$TRAIN_CONFIG_512" \
  --cache_only --regenerate_cache
```

## 3. Preflight the RTX 5090

The validated GA1 cold run peaked at 31,108 MiB, close to the 32 GiB limit. Use
an otherwise idle GPU and reserve at least 25 GiB of free disk for a cold
two-update run. Keeping both step-2 and step-3 states needs about another 23 GB;
check free space again before resume.

```bash
nvidia-smi
df -h "$LOCAL_ROOT"
```

## 4. Run the cold two-update smoke

The launcher sets the CUDA allocator before Python starts, records VRAM, and
accepts extra `train.py` arguments after the evidence directory:

```bash
cd "$WORKSPACE"
bash scripts/run_dual_512_adamw_ga1_smoke.sh \
  "$TRAIN_CONFIG_512" \
  "$LOCAL_ROOT/validation/dual_ga1/cold"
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
export RUN_DIR='/absolute/path/to/the/timestamped/cold-run-directory'
test -d "$RUN_DIR/step2"
test -d "$RUN_DIR/global_step2"

cd "$WORKSPACE/diffusion-pipe-stereo"
python tools/validate_wan_stereo_dual_artifacts.py \
  "$RUN_DIR/step2" \
  --checkpoint-dir "$RUN_DIR/global_step2" \
  --expected-step 2 \
  --require-standard-adamw-state
```

For DeepSpeed stage 0, optimizer state is embedded in
`mp_rank_00_model_states.pt`; a separate `*optim_states.pt` file is not
expected. The validator checks either supported layout and, for this standard
AdamW smoke, verifies non-empty moments, step counters, scheduler state, and no
skipped updates.

## 5. Resume from step 2 to step 3

Create a local resume config by changing only `max_steps = 2` to
`max_steps = 3`; keep the same output directory and every training
hyperparameter. Then pass the timestamped run directory name, not a different
checkpoint format:

```bash
run_name=$(basename "$RUN_DIR")
bash "$WORKSPACE/scripts/run_dual_512_adamw_ga1_smoke.sh" \
  "$LOCAL_ROOT/configs/wan_stereo_dual_fullft_smoke_512_ga1_adamw_resume3.toml" \
  "$LOCAL_ROOT/validation/dual_ga1/resume" \
  --resume_from_checkpoint "$run_name"
```

Hash the step-2 checkpoint and both directional exports before and after the
resume. The source hashes must remain unchanged. Then validate step 3:

```bash
cd "$WORKSPACE/diffusion-pipe-stereo"
python tools/validate_wan_stereo_dual_artifacts.py \
  "$RUN_DIR/step3" \
  --checkpoint-dir "$RUN_DIR/global_step3" \
  --expected-step 3 \
  --require-standard-adamw-state
```

Do not describe resume as bitwise-identical reproduction: the current framework
does not persist every Python, NumPy, Torch, and CUDA RNG state. The engineering
check establishes that AdamW moments, scheduler, dataloader state, and training
can continue without resetting.

## 6. L2R inference smoke

Normal StereoPilot inference consumes the L2R `model.safetensors`. R2L remains
available for cycle training and directional evaluation. Export only L2R and
check it against the official checkpoint schema:

```bash
cd "$WORKSPACE/diffusion-pipe-stereo"
python tools/export_wan_stereo_full_model.py \
  --input "$RUN_DIR/step3" \
  --output "$LOCAL_ROOT/validation/dual_ga1/StereoPilot_dual_L2R_step3.safetensors" \
  --reference "$WORKSPACE/StereoPilot/ckpt/StereoPilot.safetensors" \
  --save-dtype reference
```

The exporter must report 827 input/reference keys with zero missing, extra, or
shape-mismatched keys. Point both `transformer_path` and `pretrained_path` in a
local inference TOML at that exported L2R file, run the bundled sample with
`StereoPilot/sample.py`, and verify a non-empty, decodable 832 x 480, 81-frame,
16-fps output. Do not point normal inference at `r2l_model.safetensors`.

## 7. High-memory 832/GA16 quick start

This path lets a user with suitable high-memory compute evaluate the published
832/GA16/standard-AdamW target. It has passed configuration and contract tests,
but it has not completed an end-to-end hardware run. Do not describe it as a
validated recipe until the preflight, artifact checks, and a long run have
actually succeeded on the target system.

The single-GPU `scripts/run_dual_512_adamw_ga1_smoke.sh` launcher is tied to the
validated 512 evidence path and hard-codes `deepspeed --num_gpus=1`. Use the
cluster's scheduler/DeepSpeed launcher for 832 after completing the single-rank
preflight below.

### 7.1 Resolve the 832 training and dataset configs

From the repository root, create machine-local copies:

```bash
# If this is a new shell, run the common WORKSPACE/LOCAL_ROOT initialization
# above before continuing.
export DATASET_CONFIG="$LOCAL_ROOT/configs/wan_stereo_dataset.balanced5k_832_ga16.toml"
export TRAIN_CONFIG="$LOCAL_ROOT/configs/wan_stereo_dual_fullft_832_ga16_adamw_high_vram_unvalidated.toml"
mkdir -p \
  "$LOCAL_ROOT/configs" \
  "$LOCAL_ROOT/manifests" \
  "$LOCAL_ROOT/runs" \
  "$LOCAL_ROOT/validation/dual_ga16"

sed "s#/path/to/workspace#$WORKSPACE#g" \
  diffusion-pipe-stereo/examples/wan_stereo_dataset.balanced5k_832_ga16.toml \
  > "$DATASET_CONFIG"

sed "s#/path/to/workspace#$WORKSPACE#g" \
  diffusion-pipe-stereo/examples/wan_stereo_dual_fullft_832_ga16_adamw_high_vram_unvalidated.toml \
  > "$TRAIN_CONFIG"
```

If weights, data, manifests, or outputs live outside the repository, edit those
resolved copies rather than forcing everything under `$WORKSPACE`.

In the training TOML, verify:

- `output_dir` is a new absolute directory below `$LOCAL_ROOT/runs` with ample
  space;
- `dataset` points to `$DATASET_CONFIG`;
- `[model].ckpt_path` points to the Wan2.1-T2V-1.3B directory;
- `gradient_accumulation_steps = 16`, `micro_batch_size_per_gpu = 1`, and
  `pipeline_stages = 1` remain set.

In the dataset TOML, verify `size_buckets = [[832, 480, 81]]` and set each
right-eye `path`, matching left-eye `control_path`, and 5k `sample_manifest`.
Preserve Stereo4D as `domain_label = 'parallel'` and 3D Movie as
`domain_label = 'converged'` for the published balanced recipe. Do not commit
resolved TOMLs or any W&B key.

The two 5k manifests are not bundled in the repository. Follow
[`Create fixed-seed subset manifests`](training_replicate_runbook.md#2-create-fixed-seed-subset-manifests)
for the exact inputs, domains, sample count, and seed, but write both `--output`
files under `$LOCAL_ROOT/manifests`. Then point the two `sample_manifest` values
in the resolved dataset TOML at those external JSONL files.

Before launch, ensure no public placeholder remains:

```bash
if grep -n '/path/to/workspace' \
  "$DATASET_CONFIG" \
  "$TRAIN_CONFIG"; then
  echo 'unresolved workspace placeholder' >&2
  exit 1
fi
```

Then check that the resolved references exist and the output stays outside the
checkout:

```bash
python - "$TRAIN_CONFIG" "$DATASET_CONFIG" "$WORKSPACE" <<'PY'
import sys
import tomllib
from pathlib import Path

train_path = Path(sys.argv[1]).resolve()
dataset_path = Path(sys.argv[2]).resolve()
repo_path = Path(sys.argv[3]).resolve()

with open(train_path, 'rb') as handle:
    train = tomllib.load(handle)
with open(dataset_path, 'rb') as handle:
    dataset = tomllib.load(handle)

assert Path(train['dataset']).resolve() == dataset_path
assert Path(train['model']['ckpt_path']).is_dir()
output_dir = Path(train['output_dir']).resolve()
assert output_dir != repo_path and repo_path not in output_dir.parents
assert dataset['size_buckets'] == [[832, 480, 81]]
for entry in dataset['directory']:
    assert Path(entry['path']).is_dir(), entry['path']
    assert Path(entry['control_path']).is_dir(), entry['control_path']
    assert Path(entry['sample_manifest']).is_file(), entry['sample_manifest']
print('resolved 832 paths OK')
PY
```

### 7.2 Prepare or verify the 832 cache

Cache reuse depends on content compatibility, not only the shared
`cache_namespace = 'wan_stereo'`. A 512 cache is not an 832 cache. Videos,
captions, manifests, bucket/frame count, and base VAE/text encoders must all
match. When in doubt, regenerate from the resolved 832 config:

```bash
cd "$WORKSPACE/diffusion-pipe-stereo"
deepspeed --num_gpus=1 train.py --deepspeed \
  --config "$TRAIN_CONFIG" \
  --cache_only --regenerate_cache
```

Use `--trust_cache` for training only after this compatibility check.

### 7.3 Derive and run a two-update 832/GA16 preflight

Do not launch the ten-epoch template first. Copy the resolved training TOML to
a separate preflight file and give it a separate `output_dir`:

```bash
export PREFLIGHT_CONFIG="$LOCAL_ROOT/configs/wan_stereo_dual_fullft_832_ga16_adamw_preflight2.toml"
cp \
  "$TRAIN_CONFIG" \
  "$PREFLIGHT_CONFIG"
```

Edit the existing top-level fields in the preflight copy before the first
`[model]` table. Do not append them at the end of the file, where TOML would
place them inside `[monitoring]`. Replace the existing `output_dir`,
`save_every_n_epochs`, `checkpoint_every_n_epochs`, and `steps_per_print`
entries; do not leave duplicate keys:

```toml
# Top-level preflight-only values; keep these before [model].
output_dir = '/absolute/path/outside/the/git/checkout/runs/wan_stereo_dual_832_ga16_preflight2'
max_steps = 2
save_every_n_steps = 2
checkpoint_every_n_minutes = 999999
steps_per_print = 1
```

Keep standard AdamW, MB1, GA16, 832, and every dual model constraint unchanged.
Before launch, assert that the edited fields really remained at top level:

```bash
python - "$PREFLIGHT_CONFIG" "$WORKSPACE" <<'PY'
import sys
import tomllib
from pathlib import Path

with open(sys.argv[1], 'rb') as handle:
    config = tomllib.load(handle)

repo_path = Path(sys.argv[2]).resolve()
output_dir = Path(config['output_dir']).resolve()

assert config['max_steps'] == 2
assert config['save_every_n_steps'] == 2
assert config['checkpoint_every_n_minutes'] == 999999
assert config['steps_per_print'] == 1
assert 'save_every_n_epochs' not in config
assert 'checkpoint_every_n_epochs' not in config
assert config['micro_batch_size_per_gpu'] == 1
assert config['gradient_accumulation_steps'] == 16
assert config['pipeline_stages'] == 1
assert config['model']['type'] == 'wan_stereo_dual'
assert config['optimizer']['type'] == 'AdamW'
assert Path(config['dataset']).is_file()
assert output_dir != repo_path and repo_path not in output_dir.parents
print('832/GA16 preflight config contract OK')
PY
```

For the first check, use one high-memory rank so GA16 still means global batch
16. The following records GPU telemetry; adapt only the outer launcher to the
site scheduler when necessary. `GPU_INDEX` is passed to `nvidia-smi --id`; set
it to the allocated physical index reported by `nvidia-smi`, which may differ
from logical CUDA index 0 after scheduler/container remapping.

```bash
set -euo pipefail
cd "$WORKSPACE/diffusion-pipe-stereo"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

python tools/run_with_vram_monitor.py \
  --csv "$LOCAL_ROOT/validation/dual_ga16/preflight_gpu.csv" \
  --summary-json "$LOCAL_ROOT/validation/dual_ga16/preflight_gpu_summary.json" \
  --gpu-index "${GPU_INDEX:-0}" \
  -- \
  deepspeed --num_gpus=1 train.py --deepspeed \
    --config "$PREFLIGHT_CONFIG" \
    --trust_cache \
  2>&1 | tee "$LOCAL_ROOT/validation/dual_ga16/preflight_train.log"

python - "$LOCAL_ROOT/validation/dual_ga16/preflight_gpu_summary.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding='utf-8') as handle:
    summary = json.load(handle)
assert summary['return_code'] == 0, summary
print('monitored command return_code = 0')
PY
```

Success requires two non-skipped optimizer updates plus L2R, R2L, manifest, and
DeepSpeed checkpoint outputs. Point `RUN_DIR` at the timestamped output and
validate the result:

```bash
export RUN_DIR='/absolute/path/to/the/timestamped/832-ga16-preflight-run'
test -d "$RUN_DIR/step2"
test -d "$RUN_DIR/global_step2"

cd "$WORKSPACE/diffusion-pipe-stereo"
python tools/validate_wan_stereo_dual_artifacts.py \
  "$RUN_DIR/step2" \
  --checkpoint-dir "$RUN_DIR/global_step2" \
  --expected-step 2 \
  --require-standard-adamw-state
```

This exact step-aware validator command targets the first single-rank,
non-ZeRO/sharded, embedded stage-0 optimizer layout. If the target environment
writes separate `*optim_states.pt` files, the validator currently rejects
`--expected-step`/`--require-standard-adamw-state`; that is a validator coverage
limit, not by itself a training failure. Confirm the optimizer type and
hyperparameters from the resolved config and DeepSpeed log. The validator checks
that AdamW-compatible moments, steps, scheduler counters, and skipped-step
counters are present and advancing; it does not independently identify the
optimizer class or re-check every optimizer hyperparameter.

There is no validated minimum memory claim for 832/GA16. Each participating
rank must hold the complete dual parameters, gradients, activations, runtime
buffers, and unsharded standard AdamW state. If `N` data-parallel ranks keep MB1
and GA16, global batch becomes `16N`; increasing GPU count does not reduce
per-rank memory in this implementation. A single data-parallel rank is the
cleanest validation of the published GA16 setup. Changing GA to `16/N` (when
integral) keeps global batch 16 but creates a separately labeled experiment,
not the published GA16 configuration.

Also check storage before starting. Full dual checkpoints are large, and the
published epoch-2/4/6/8/10 schedule can require well over 100 GB before 832
cache, logs, and temporary save space are counted.

### 7.4 Hand off to the long run

After the preflight and artifact validation pass, return to the resolved public
832/GA16 training config at `$TRAIN_CONFIG`, choose a fresh long-run
`output_dir`, and launch it
through the site's scheduler. Do not carry `max_steps = 2` or the preflight's
step-based save fields into the ten-epoch config. Preserve the source commit,
resolved-config hash, dataset-manifest hashes, cache hash, base-model hash,
DeepSpeed/world-size settings, and peak-memory evidence with the result.

For a single high-memory rank, the direct long-run entry point is:

```bash
set -euo pipefail
cd "$WORKSPACE/diffusion-pipe-stereo"
deepspeed --num_gpus=1 train.py --deepspeed \
  --config "$TRAIN_CONFIG" \
  --trust_cache \
  2>&1 | tee "$LOCAL_ROOT/validation/dual_ga16/long_run.log"
```

For multiple ranks or nodes, replace only the outer launcher with the site's
scheduler integration, keep `pipeline_stages = 1`, and record the resulting
data-parallel world size and global batch as a separately characterized run.

Do not upload the resolved configs, raw monitor CSV/JSON, caches, checkpoints,
safetensors, logs, or generated videos. The raw monitor summary includes the
resolved command and machine path. Record only a sanitized validation summary
with source commit, config hash, result, peak VRAM, and the supported-claim
boundary.
