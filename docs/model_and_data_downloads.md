# Model And Data Placement

This repository does not include checkpoints or datasets. Download them separately and place them in the expected workspace layout.

```text
StereoPilot/ckpt/Wan2.1-T2V-1.3B/
StereoPilot/ckpt/StereoPilot.safetensors
data/<dataset_name>/left/*.mp4
data/<dataset_name>/right/*.mp4
data/<dataset_name>/right/*.txt
```

After captions are in place, generate caches with the diffusion-pipe training script and keep them under each dataset's `right/cache/wan_stereo/` folder. Do not commit caches or checkpoints to Git.

## Stereo4D HF Pre-Rectified Data

This replica currently uses third-party Hugging Face pre-rectified Stereo4D-derived left/right perspective clips for the parallel-domain Stereo4D portion:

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

Use `domain_label = 'parallel'` for this dataset.
