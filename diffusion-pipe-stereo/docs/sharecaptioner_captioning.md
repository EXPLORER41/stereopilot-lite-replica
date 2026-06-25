# ShareCaptioner Captioning Runbook

This runbook adds the captioning step described by StereoPilot for UniStereo:
caption the **left-eye** training clip with ShareGPT4Video/ShareCaptioner-Video,
then use that text as the condition for the paired left-to-right training sample.

The original Stereo4D-derived dataset is not modified. The captioned dataset is
created as a new root using hardlinks for mp4 files and new `.txt` caption files.

## External Sources

The captioning code and model are external upstream assets and are not bundled with this repository:

| Asset | Source |
|---|---|
| ShareGPT4Video official code | https://github.com/ShareGPT4Omni/ShareGPT4Video |
| ShareCaptioner-Video model | https://huggingface.co/Lin-Chen/ShareCaptioner-Video |
| Paper | https://arxiv.org/abs/2406.04325 |

If you use the released after-caption datasets from `docs/model_and_data_downloads.md`, you can skip this whole captioning workflow. Use it only when adding new videos or rebuilding captions.

## What Matches The Official Logic

- Uses the official ShareGPT4Video / ShareCaptioner-Video model:
  `Lin-Chen/ShareCaptioner-Video`.
- Uses the official fast-caption structure: 30 sampled frames per clip.
- Tiles frames into a `5 x 6` image grid and resizes to `800 x 600`.
- Uses the official fast-caption prompt, including the original typo:
  `Here are a few key frames of a video, discribe this video in detail.`
- Captions are generated from the left-eye clip only, matching the StereoPilot
  paper description.

## 5090 Compatibility Note

The official ShareGPT4Video captioner uses `lmdeploy`. On this RTX 5090 machine,
`lmdeploy` Turbomind kernels from the compatible 2024-era stack fail with:
`no kernel image is available for execution on the device`. The repo therefore
keeps two runners:

- `tools/run_sharecaptioner_fast.py`: lmdeploy-style runner, closest to the
  official script, kept for machines where Turbomind works.
- `tools/run_sharecaptioner_direct.py`: recommended on RTX 5090. It uses the
  same model, frame grid, resize, and prompt, but calls the model's native
  `transformers` `chat()` interface instead of Turbomind.

## Layout

```text
/path/to/workspace/ShareGPT4Video/                         # official ShareGPT4Video repo
/path/to/workspace/caption_runs/stereo4d_832_smoke/        # smoke frames, outputs, manifests
/path/to/workspace/data/stereo4d_hf_all_usable_832x480/    # original dataset, keep unchanged
/path/to/workspace/data/stereo4d_hf_all_usable_832x480_sharecaptioner_smoke/
  left/                                                # hardlinked left mp4s
  right/                                               # hardlinked right mp4s + generated txt captions
```

## Environment

Use an isolated env. Do not install ShareGPT4Video dependencies into the
StereoPilot training env.

```bash
. /opt/miniconda3/etc/profile.d/conda.sh
conda create -n share4video python=3.10 -y
conda activate share4video
python -m pip install -U pip wheel ninja packaging setuptools
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install pillow tqdm decord accelerate 'transformers==4.37.2' 'tokenizers==0.15.1'

# Optional only for the lmdeploy runner. On RTX 5090, direct runner is preferred.
pip install --no-deps 'lmdeploy==0.5.3'
```

The validated remote smoke env used:

```text
torch 2.10.0+cu128
transformers 4.37.2
tokenizers 0.15.1
lmdeploy 0.5.3 optional
decord 0.6.0
```

Clone the official repo if needed:

```bash
cd /path/to/workspace
git clone https://github.com/ShareGPT4Omni/ShareGPT4Video ShareGPT4Video
```

## Smoke Captioning

Prepare frame folders from the left-eye training clips. The fast captioner
expects one folder per video, each with exactly 30 keyframes.

```bash
conda activate share4video
cd /path/to/workspace/diffusion-pipe-stereo-fullft

python tools/prepare_sharecaptioner_inputs.py \
  --input-left /path/to/workspace/data/stereo4d_hf_all_usable_832x480/left \
  --target-right /path/to/workspace/data/stereo4d_hf_all_usable_832x480/right \
  --work-dir /path/to/workspace/caption_runs/stereo4d_832_smoke \
  --limit 3 \
  --frames 30 \
  --image-width 832 \
  --image-height 480 \
  --overwrite
```

Run ShareCaptioner-Video direct captioning on RTX 5090:

```bash
python -u tools/run_sharecaptioner_direct.py \
  --videos-json /path/to/workspace/caption_runs/stereo4d_832_smoke/videos_to_describe.json \
  --save-path /path/to/workspace/caption_runs/stereo4d_832_smoke/caption_outputs_direct \
  --model-name Lin-Chen/ShareCaptioner-Video \
  --dtype float16 \
  --max-new-tokens 256
```

Create an isolated captioned dataset root:

```bash
python tools/apply_sharecaptioner_captions.py \
  --prepared-manifest /path/to/workspace/caption_runs/stereo4d_832_smoke/prepared_manifest.jsonl \
  --caption-json-dir /path/to/workspace/caption_runs/stereo4d_832_smoke/caption_outputs_direct \
  --output-root /path/to/workspace/data/stereo4d_hf_all_usable_832x480_sharecaptioner_smoke \
  --link-mode hardlink \
  --overwrite
```

Validate captions:

```bash
python tools/validate_sharecaptioner_captions.py \
  --data-root /path/to/workspace/data/stereo4d_hf_all_usable_832x480_sharecaptioner_smoke \
  --json /path/to/workspace/caption_runs/stereo4d_832_smoke/sharecaptioner_smoke_qa.json
```

Validate the paired video dataset for training:

```bash
conda activate StereoPilot
python tools/wan_stereo_dataset_qa.py \
  --right /path/to/workspace/data/stereo4d_hf_all_usable_832x480_sharecaptioner_smoke/right \
  --left /path/to/workspace/data/stereo4d_hf_all_usable_832x480_sharecaptioner_smoke/left \
  --min-frames 81 \
  --min-width 832 \
  --min-height 480 \
  --json /path/to/workspace/caption_runs/stereo4d_832_smoke/wan_stereo_sharecaptioner_smoke_qa.json
```

Optional cache-only integration test:

```bash
conda activate StereoPilot
cd /path/to/workspace/diffusion-pipe-stereo-fullft
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 deepspeed --num_gpus=1 train.py --deepspeed \
  --config examples/wan_stereo_fullft_sharecaptioner_smoke.toml \
  --cache_only --regenerate_cache
```

## Full Dataset

After smoke captions are manually checked, remove `--limit 3` and use a new
work/output root:

```bash
conda activate share4video
cd /path/to/workspace/diffusion-pipe-stereo-fullft

python tools/prepare_sharecaptioner_inputs.py \
  --input-left /path/to/workspace/data/stereo4d_hf_all_usable_832x480/left \
  --target-right /path/to/workspace/data/stereo4d_hf_all_usable_832x480/right \
  --work-dir /path/to/workspace/caption_runs/stereo4d_832_all \
  --frames 30 \
  --image-width 832 \
  --image-height 480 \
  --overwrite

python -u tools/run_sharecaptioner_direct.py \
  --videos-json /path/to/workspace/caption_runs/stereo4d_832_all/videos_to_describe.json \
  --save-path /path/to/workspace/caption_runs/stereo4d_832_all/caption_outputs_direct \
  --model-name Lin-Chen/ShareCaptioner-Video \
  --dtype float16 \
  --max-new-tokens 256 \
  --skip-existing

python tools/apply_sharecaptioner_captions.py \
  --prepared-manifest /path/to/workspace/caption_runs/stereo4d_832_all/prepared_manifest.jsonl \
  --caption-json-dir /path/to/workspace/caption_runs/stereo4d_832_all/caption_outputs_direct \
  --output-root /path/to/workspace/data/stereo4d_hf_all_usable_832x480_sharecaptioner \
  --link-mode hardlink \
  --overwrite
```

Then point a new dataset TOML at the captioned root and regenerate text cache.
The mp4 contents are hardlinks to the original videos, but the `.txt` captions
are ShareCaptioner-generated.
