# Dual + Standard AdamW + GA1 Validation

## Current status

**Pending on the final v4 candidate.** This page must not be changed to
`validated` until the code in the release candidate itself completes the cold
two-update run and the required artifact checks.

## Historical control

A pre-release implementation completed two optimizer updates with standard
AdamW, microbatch 1, GA1, BF16, and a 512 cache on one RTX 5090 32 GiB. It also
saved L2R/R2L exports and a full `global_step2` state, with an observed NVML peak
of 31,107 MiB.

That historical result is a control, not v4 release evidence: the historical
source reused the cache by presenting the dual model as `wan_stereo`. The v4
candidate correctly separates:

```text
model identity:  wan_stereo_dual
cache namespace: wan_stereo
```

The final candidate therefore needs a same-condition bridge run before release.

## Acceptance criteria

- exact release-candidate commit and tree recorded;
- standard `AdamW`, microbatch 1, GA1, BF16, 512 cache;
- two optimizer updates, no skipped steps, exit status 0;
- L2R, R2L, manifest, and `global_step2` present;
- directional schemas equal, storages independent, exported hashes different;
- peak VRAM and elapsed time recorded;
- optional resume step 2 to step 3 recorded separately;
- optional L2R `sample.py` inference result recorded separately.

## Claim boundary

Even after this smoke passes, it establishes an engineering execution, save,
and optionally resume/inference path. It does not establish long-run stability,
convergence, paper-level quality, 832 feasibility on a 5090, or automatic
multi-GPU partitioning.
