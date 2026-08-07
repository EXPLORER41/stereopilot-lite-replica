# Stereo4D production v1: official-alignment boundary

This document distinguishes what is copied from the public StereoPilot data
recipe, what has been demonstrated equivalent, and what is a local production
contract.  The resulting dataset must be called **StereoPilot-compatible
Stereo4D**.  It is not a claim to reproduce the authors' undisclosed final 58k
manifest byte for byte.

## Source boundary

The public sources are frozen in `config/official_sources.lock.json`:

- StereoPilot commit `ec87563542eafda33f667da3215e1f4d8b078f49`;
- the public Stereo4D NPZ metadata and original VR180 source videos;
- StereoPilot `Stereo4D/rectify_832.py` at the locked Git blob;
- ShareCaptioner-Video revision
  `b59e7f65811bf91150508bbfbb49ce7a59226ec9`.

The authors have not published the exact final 58k selection manifest, its
complete rejection ledger, their final Stereo4D 16-fps/81-frame encoder
implementation, or the exact caption text for every selected clip.  Those
items cannot be asserted as official identities.

## Alignment matrix

| Stage | Public StereoPilot statement/code | Production-v1 decision | Evidence status |
|---|---|---|---|
| Inventory | Download Stereo4D NPZ files and raw VR180 videos; official guide estimates 9-10 TB for the complete material | Build an immutable candidate inventory, group/split only by `video_id`, and retain failures instead of silently omitting them | Public-source aligned; final 58k membership is unknown |
| Rectification | Run the public `rectify_832.py`; perspective geometry is 832x480 and configurable HFOV | Freeze 832x480/HFOV90/native30. Keep the official implementation approved. Permit the pilot-compatible implementation only within this exact stage/scope | Fixed-10 r1 passed exact `i/30` PTS and decoded RGB24 equality for all 3,980 corresponding frame pairs |
| Canonical clip | The public 3D-Movie recipe converts to 16 fps and creates 81-frame segments; the public Stereo4D page does not publish its final encoder | Create exactly 81 physical frames at 16 fps, 832x480, paired and PTS-synchronous | Local compatibility contract; synthetic contract tests pass, but the real-data two-arm gate has not yet run |
| QA | Public release does not specify a complete executable rejection policy | Add technical decode, black-border/freeze, stereo-feature and vertical-residual checks. Review flags are not automatic acceptance decisions | Local quality-control extension; accepted/rejected decisions and their exact source receipts are immutable. A resolved rejection is a valid gate result |
| Caption | Stereo4D points to the 3D-Movie caption step; the 3D-Movie guide uses ShareGPT4Video/ShareCaptioner-Video with default parameters | Caption the final canonical **left-eye** clip, sample 30 frames, use the frozen 5x6/800x600 prompt path, then bind the same text to the stereo pair | The project's offline snapshot identity is owner-approved and anchored in the source lock by manifest SHA256 `80f9a009fe8c30b059596c97eef8d049a85b2873b1650064e00c757651947d51`. This does not establish that StereoPilot used the same snapshot or runtime. Caption execution still fails closed if the live snapshot differs. The in-memory FFmpeg MJPEG path is byte-exact to the legacy frame-folder command in local regression. Direct Transformers execution is not the original LMDeploy runtime and remains disclosed |
| Training cache | Not part of the public dataset-construction recipe | Build the V4 dual-backbone 832x480x81 cache only after upstream gates pass, from a hash-locked one-domain dataset template and V4 832/GA16/standard-AdamW target template | Project-specific derived artifact. Local tests bind the real V4 metadata layout, complete code/model trees and actual launcher Python/package/CUDA identity; no real-GPU multi-sample production cache has yet been accepted |

## Reusable scale model

The implementation is frozen once.  Dataset scale is selected by a named
release profile and immutable manifests, not by editing stage scripts:

- `rectifier_compare10`: exact 10-clip end-to-end acceptance;
- `pilot100`: exact 100-clip regression;
- `interruption500`: a nominal 500-clip (490-510 while preserving complete
  source groups) interruption/bad-item recovery test;
- `production`: a nominal 5,000-clip release window (4,900-5,100 only to keep
  each source video intact).

A 5,000-clip release is **not** one execution job.  It is a dataset release
wave composed of disk-bounded, source-aware shards.  With the current 8 GiB
predicted-work cap, a shard may contain only roughly 10-20 clips.  Completed
shards can later be archived only through a separately approved transfer and
deletion procedure.

## Required promotion order

1. The native30 rectifier equivalence gate must be complete and scoped-approved.
2. Both rectifier arms must be canonicalized in fresh workspaces; require 81
   physical frames, exact `i/16` PTS and decoded-RGB24 equality.
3. Run and pass the explicit two-arm canonical comparison before QA; a pair of
   independently passing single-arm gates is insufficient.
4. Run technical QA, then record an explicit reviewed acceptance decision for
   every flagged item.
5. Caption only accepted canonical left-eye clips and independently verify all
   caption receipts.
6. Create a fresh single-writer cache generation and independently verify its
   receipts and live artifacts.
7. Seal a non-authorizing evidence index.  Each independent gate retains its
   own authority; the index has `promotion_authorized=false`.  A missing or
   changed upstream gate prevents finalization, and failed immutable workspaces
   are preserved.

Passing a smaller profile demonstrates the chain and recovery semantics.  It
does not establish the quality, yield, storage budget, or runtime of a later
5,000-clip release.

## Current implementation boundary

The fixed-10 rectifier runner and its evidence adapter are deliberately scoped
to the already reviewed promotion cohort.  They do not execute rectification
for an arbitrary release-plan shard.  Consequently, even after the fixed-10
canonical/downstream acceptance passes, `pilot100`, `interruption500`, and 5k
remain blocked on a generic approved-candidate rectification runner with
per-clip atomic state, failure isolation, explicit retry, and interruption
recovery.  This distinction prevents local downstream readiness from being
misreported as a complete full-scale data-production system.
