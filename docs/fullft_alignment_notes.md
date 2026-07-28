# FullFT Alignment Notes

The v4 candidate adds a dual-backbone topology that more closely matches the
paper's independent left-to-right and right-to-left generators. The existing
`wan_stereo` implementation remains a shared-backbone engineering baseline;
`wan_stereo_dual` is the independent-backbone path.

This is still an engineering replica, not a claim of complete paper
reproduction. The official training code and several data/training details are
not public.

Aligned pieces:

- Wan2.1-T2V-1.3B backbone path.
- Full-parameter training path with no LoRA adapter.
- Left latent input and right latent supervision.
- `parallel` and `converged` domain embeddings.
- Mixed-domain dataset config with multiple `[[directory]]` entries.
- ShareCaptioner-style per-clip captions from left-eye videos.
- Cycle reconstruction objective with `cycle_loss_weight = 0.5` and optional `cycle_detach = false`.
- Independent L2R/R2L Transformer parameters in `wan_stereo_dual`.
- Separate L2R/R2L exports with an explicit dual-backbone manifest.
- L2R export in the normal StereoPilot inference-facing key format.

Remaining non-official gaps:

- The official training code, sampler ratio, and full data-cleaning scripts are not public.
- The public replica does not include the official UniStereo dataset.
- 3D Movie data must be supplied by the user with proper rights and quality filtering.
- The current dual implementation keeps both Transformers in one pipeline
  layer and does not automatically partition them across GPUs.
- Evaluation metrics should be added separately for paper-level reporting.
