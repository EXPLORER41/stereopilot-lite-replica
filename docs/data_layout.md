# Data Layout

Each dataset directory is a pair of left/right video folders. Captions are stored next to the right-eye video because the training loader treats the right side as the supervised target.

```text
data/<dataset_name>/
  left/
    clip_000001.mp4
  right/
    clip_000001.mp4
    clip_000001.txt
    cache/wan_stereo/cache_512x288x81/
```

Use `domain_label = 'parallel'` for Stereo4D-derived data and `domain_label = 'converged'` for 3D Movie data. New 3D Movie batches can be captioned and cached independently, then added as additional `[[directory]]` entries in the dataset TOML.

For balanced experiments, generate fixed-seed JSONL manifests with `diffusion-pipe-stereo/tools/create_wan_stereo_subset_manifest.py` and reference them through `sample_manifest` in each dataset directory entry.
