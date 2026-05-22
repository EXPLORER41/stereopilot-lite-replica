# FullFT Alignment Notes

The latest public FullFT branch aligns the engineering replica with the official StereoPilot paper/code as far as public information allows.

Aligned pieces:

- Wan2.1-T2V-1.3B backbone path.
- Full-parameter training path with no LoRA adapter.
- Left latent input and right latent supervision.
- `parallel` and `converged` domain embeddings.
- Mixed-domain dataset config with multiple `[[directory]]` entries.
- ShareCaptioner-style per-clip captions from left-eye videos.
- Cycle reconstruction objective with `cycle_loss_weight = 0.5` and optional `cycle_detach = false`.
- Exporter that writes official StereoPilot-compatible transformer key format.

Remaining non-official gaps:

- The official training code, sampler ratio, and full data-cleaning scripts are not public.
- The public replica does not include the official UniStereo dataset.
- 3D Movie data must be supplied by the user with proper rights and quality filtering.
- Evaluation metrics should be added separately for paper-level reporting.
