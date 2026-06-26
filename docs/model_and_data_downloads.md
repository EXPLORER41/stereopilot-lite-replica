# Model And Data Placement

This repository does not include checkpoints, prepared datasets, or caches. Download external artifacts separately and place them in the expected workspace layout.

## Model Checkpoints

| Artifact | Source | Local path |
|---|---|---|
| StereoPilot official weights | [KlingTeam/StereoPilot](https://huggingface.co/KlingTeam/StereoPilot) | `StereoPilot/ckpt/StereoPilot.safetensors` |
| Wan2.1 base model | [Wan-AI/Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) | `StereoPilot/ckpt/Wan2.1-T2V-1.3B/` |

```bash
pip install "huggingface_hub[cli]"
huggingface-cli download KlingTeam/StereoPilot StereoPilot.safetensors --local-dir StereoPilot/ckpt
huggingface-cli download Wan-AI/Wan2.1-T2V-1.3B --local-dir StereoPilot/ckpt/Wan2.1-T2V-1.3B
```

## Processed Dataset Release

For internal research sharing, the current after-caption / before-cache training data is available on Google Drive:

```text
Link: https://drive.google.com/drive/folders/1bKKTdAPXoXW0pweWmVxcyxafQJ9Bwopb?usp=drive_link
```

Download the two `.tar.zst` archives and their `.sha256` files, then extract them under the repository `data/` directory:

| Archive | Resulting local path | Domain label |
|---|---|---|
| `stereo4d_hf_all_usable_832x480_sharecaptioner_after_caption_before_cache.tar.zst` | `data/stereo4d_hf_all_usable_832x480_sharecaptioner/` | `parallel` |
| `3dmovie_all_832x480_sharecaptioner_84f_after_caption_before_cache.tar.zst` | `data/3dmovie_all_832x480_sharecaptioner_84f/` | `converged` |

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

The archives do not include cache files. Generate cache locally for the bucket used by the training config, preferably `832x480x81` for the official-aligned recipe.

## Optional Captioner Sources

The processed release is already after-caption / before-cache, so users do not need these assets for normal reproduction. They are only needed when generating captions for newly added videos.

| Asset | Source | Notes |
|---|---|---|
| ShareGPT4Video official code | https://github.com/ShareGPT4Omni/ShareGPT4Video | Upstream captioner/project code. Not vendored here. |
| ShareCaptioner-Video model | https://huggingface.co/Lin-Chen/ShareCaptioner-Video | The model used by `run_sharecaptioner_direct.py` and `run_sharecaptioner_fast.py`. |
| ShareGPT4Video paper | https://arxiv.org/abs/2406.04325 | Reference for the ShareGPT4Video / ShareCaptioner captioning method. |

See `diffusion-pipe-stereo/docs/sharecaptioner_captioning.md` for the optional caption-generation workflow and `envs/share4video_caption_optional_5090.yml` for the reference RTX 5090 captioning environment.

## Optional: Stereo4D HF Pre-Rectified Source

If you want to rebuild the captioned Stereo4D dataset yourself instead of using the processed release, download the third-party Hugging Face pre-rectified left/right perspective clips:

- Left eye: [KevinMathew/stereo4d-lefteye-perspective](https://huggingface.co/datasets/KevinMathew/stereo4d-lefteye-perspective)
- Right eye: [KevinMathew/stereo4d-righteye-perspective](https://huggingface.co/datasets/KevinMathew/stereo4d-righteye-perspective)

Place them as:

```text
data/stereo4d_hf_all_usable_832x480/left/*.mp4
data/stereo4d_hf_all_usable_832x480/right/*.mp4
```

Then generate captions with the ShareCaptioner tools and write the captioned training dataset to:

```text
data/stereo4d_hf_all_usable_832x480_sharecaptioner/
  left/*.mp4
  right/*.mp4
  right/*.txt
```
