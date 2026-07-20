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

## Processed 3D Movie Dataset Release

For internal research sharing, the prepared after-caption / before-cache 3D
Movie release is available on [Google Drive](https://drive.google.com/drive/folders/1bKKTdAPXoXW0pweWmVxcyxafQJ9Bwopb?usp=drive_link).
The Drive folder is authoritative for its current archive names, SHA256 values,
and release layouts.

### Separate Stereo4D Requirement For The Fixed-Seed Recipe

The existing balanced 5k/5k replicate recipe also requires the following
parallel-data root when it is separately provided. It is not contained in the
three 3D Movie archives described below:

| Archive | Resulting local path | Domain label |
|---|---|---|
| `stereo4d_hf_all_usable_832x480_sharecaptioner_after_caption_before_cache.tar.zst` | `data/stereo4d_hf_all_usable_832x480_sharecaptioner/` | `parallel` |

### Expanded 3D Movie Converged Release

The current 3D Movie release contains **31,251 captioned converged-stereo
clips** distributed as three immutable archives. Download all three archives and
their `.sha256` sidecars. In the shared Drive folder, the
`3dmovie_release_all_31251clips/` index directory contains
`release_manifest.json`, `README.md`, and
`wan_stereo_dataset_3dmovie_all_31251.toml`; read those files before extracting.

| Release | Clips | Archive | Extracted dataset roots |
|---|---:|---|---|
| Batch1 | 6,858 | `3dmovie_all_832x480_sharecaptioner_84f_after_caption_before_cache.tar.zst` | one root: `3dmovie_all_832x480_sharecaptioner_84f/` |
| Batch2 | 6,242 | `3dmovie_incremental_captain_batch8_12_832x480_sharecaptioner_84f_after_caption_before_cache.tar.zst` | one root: `3dmovie_incremental_captain_batch8_12_832x480_sharecaptioner_84f/` |
| Batch3 | 18,151 | `3dmovie_release_batch3_18151clips_batches13_17_sharecaptioner_after_caption_before_cache.tar.zst` | five roots: Batch13 through Batch17 under the release container |

All 3D Movie roots use `domain_label = 'converged'`. Each root contains paired
`left/*.mp4`, `right/*.mp4`, and `right/*.txt`; `right/` is the target path and
`left/` is the control path. Do not flatten or merge `left/` and `right/`
directories across roots because clip stems are only unique within a root.

Verify each archive by comparing the first token in its sidecar with the
archive's SHA256. This form is portable even if a sidecar retains the original
creation path:

```bash
archive='3dmovie_all_832x480_sharecaptioner_84f_after_caption_before_cache.tar.zst'
sidecar="${archive}.sha256"
expected=$(awk '{print $1}' "$sidecar")
actual=$(sha256sum "$archive" | awk '{print $1}')
test "$expected" = "$actual" && echo 'SHA256 OK'
```

Repeat the check for all three 3D Movie archives. Extract them under one common
data parent without flattening the archive structure:

```bash
mkdir -p /path/to/stereopilot-lite-replica/data/3dmovie
tar -I zstd -xf 3dmovie_all_832x480_sharecaptioner_84f_after_caption_before_cache.tar.zst \
  -C /path/to/stereopilot-lite-replica/data/3dmovie
tar -I zstd -xf 3dmovie_incremental_captain_batch8_12_832x480_sharecaptioner_84f_after_caption_before_cache.tar.zst \
  -C /path/to/stereopilot-lite-replica/data/3dmovie
tar -I zstd -xf 3dmovie_release_batch3_18151clips_batches13_17_sharecaptioner_after_caption_before_cache.tar.zst \
  -C /path/to/stereopilot-lite-replica/data/3dmovie
```

Use the supplied `wan_stereo_dataset_3dmovie_all_31251.toml` as the seven-root
dataset template. Replace its data-parent placeholder, run
`diffusion-pipe-stereo/tools/wan_stereo_dataset_qa.py` for every root, and then
generate cache locally. The release is after-caption / before-cache: it does
not contain `right/cache/wan_stereo/cache_<bucket>/`.

The existing balanced 5k/5k configs remain a separate fixed-seed recipe. Do not
substitute the outer Batch3 release container for a dataset root or assume that
those configs automatically consume the expanded 31,251-clip release.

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
