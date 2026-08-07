# Fixed-10 canonical/downstream acceptance runbook

Status: **the fixed-10 Phase-B bundle and both rectification evidence adapters
passed; canonical, QA, caption, and cache payload execution remain pending and
are not authorized by this document.**

This runbook continues from the already accepted native-30 rectifier r1
evidence.  It is intentionally limited to the same frozen ten clips.  It does
not authorize `pilot100`, `interruption500`, a 5k wave, data cleanup, cloud
transfer, or promotion of the complete production pipeline.

## Site-local path roles

Resolve these roles privately before any execution.  They are not public
defaults, and setting them does not authorize a write:

```text
SITE_ARTIFACT_ROOT=<absolute site artifact root>
SITE_HF_HUB_ROOT=<absolute site Hugging Face hub root>
RECTIFIER_R1_RUN_ROOT=${SITE_ARTIFACT_ROOT}/stereo4d_prod_v1_rectifier_compare10_20260805_r1
RECTIFIER_R1_BUNDLE_ROOT=${SITE_ARTIFACT_ROOT}/stereo4d_prod_v1_compare10_bundle_20260805
CAPTION_PREFLIGHT_R2_ROOT=${SITE_ARTIFACT_ROOT}/stereo4d_prod_v1_fixed10_identity_preflight_20260806_r2
CAPTION_SNAPSHOT_ROOT=${SITE_HF_HUB_ROOT}/models--Lin-Chen--ShareCaptioner-Video/snapshots/b59e7f65811bf91150508bbfbb49ce7a59226ec9
```

The immutable hashes below, rather than these path spellings, identify the
reviewed evidence.  A new site must independently verify its resolved paths.

## Frozen upstream evidence

- r1 run-root role: `${RECTIFIER_R1_RUN_ROOT}`
- r1 source tooling/contract role: `${RECTIFIER_R1_BUNDLE_ROOT}`
- run ID: `4ad98a3fbb1be9323e561a8fb6b3908b`
- generation receipt SHA256:
  `1864d082c1d95302dcaa0e60f968a5348f013e1dcbdc4baa324afef478fb7380`
- native-30 comparison SHA256:
  `5dffa339969780e6b3c90fa53f40b5cd4c7deece667c352d943c8d9479b80606`
- final envelope SHA256:
  `31e0ba952e94a2b4f3a71812bd356f73046bbf6b4ebcba07c865d5ab5a327d7f`
- frozen selection SHA256:
  `2433f62072b9c443f13056adf5c814df648c4c935e1eb94e1d3373ff41e3bfd6`

The current contract duplicates the ordered ten `clip_id/video_id` pairs and
their selection hash.  The inventory builder, release planner, plan validator,
and downstream evidence controller all reject a different cohort or order.

## Why execution has two approval phases

The ShareCaptioner model ID and Git revision do not prove the local bytes that
will execute with `trust_remote_code=True`.  Phase A therefore inventories the
complete local snapshot, compares it with an independent trusted source, and
requires explicit owner approval.  Phase B performs the payload run and always
requires separate approval.

Phase A is complete.  The promoted source lock now contains
`caption.snapshot_approval.status = owner_approved`; its SHA256 is
`046b21116e8e56f55fb9facf0e177a2abe703a7d7c5be1457951f586410c321d`.
This does not authorize Phase B.  All inventory, release-plan, adapter, and
bundle metadata for Phase B must be rebuilt against this final lock.

## Phase A - completed metadata-only identity preflight

The first r1 attempt is preserved as failed evidence: Python 3.10 stopped at
the missing standard-library `tomllib` import before reading the snapshot.  A
fresh r2 retry used Python 3.11 and completed successfully at:

```text
${CAPTION_PREFLIGHT_R2_ROOT}/
  sharecaptioner.snapshot.manifest.json
  stdout.log
  stderr.log
  exitcode.txt
```

The reviewed input snapshot is:

```text
${CAPTION_SNAPSHOT_ROOT}
```

The r2 probe recorded 19 files, 19 permitted same-repository HF blob symlinks,
17,197,017,494 total bytes, manifest SHA256
`80f9a009fe8c30b059596c97eef8d049a85b2873b1650064e00c757651947d51`,
and tree SHA256
`714defcd790f79afe592e6fb1289ce089a7d3291ddcc25277d5102c21c5ab7f2`.
All paths and sizes, 15 Git blob IDs, and four LFS SHA256/size identities were
matched to the Hugging Face exact-revision API.  The owner then approved this
snapshot for this project's caption execution identity only.  The approval
does not claim exact StereoPilot captioner revision, implementation, runtime,
or caption-mode equivalence.

## Phase B - rectification adapters complete; payload acceptance pending

The metadata and rectification-adapter boundary was separately authorized and
completed on 2026-08-07.  The historical site-resolved bundle r3 passed its
independent verifier with 31 payload files (32 including the manifest),
698,346 payload bytes, manifest SHA256
`61d98773d7f54217e0d0f36d925e53adeacbf8b003d65a5a3f77f73c07b401b8`,
and tree SHA256
`8ed017e19be1b69d43783604ff40d0d51e3b0f3bf07a7c0cff4b9c0cb0ff5bef`.
Its site-resolved contract SHA256 was
`10632c48dffd252f3c55f42807d17ad2553c09c8191870f5f8005109211d6f0c`.
The public contract example is intentionally site-neutral and cannot reproduce
this byte identity; a new bundle must record its own resolved contract hash.
The reference and candidate adapters each passed all ten clips in fresh,
separate roots.  Their path-independent NPZ and stereo-video identities were
then independently compared and found equal.

This completed step did not create or modify MP4/NPZ payloads and did not run
canonicalization, QA, captioning, or cache generation.  Before any such payload
execution, its exact fresh roots, commands, live free-space reading, and
expected writes require separate approval.  The run must stop before creating
payload outputs unless free space is at least the 80-GiB floor plus the frozen
8-GiB shard reservation.  The reservation is a cap, not an empirical size
claim.  No old output may be reused, overwritten, repaired, or removed.

For any new site-resolved bundle, first build with an exact private contract
and its independently calculated SHA256:

```bash
python build_phaseb_bundle.py \
  --metadata-root "${METADATA_ROOT}" \
  --output-dir "${BUNDLE_ROOT}" \
  --pipeline-contract "${PIPELINE_CONTRACT}" \
  --expected-pipeline-contract-sha256 "${CONTRACT_SHA256}"
```

Record the manifest and tree SHA256 values emitted by that successful build in
an external transfer record.  Verification is fail-closed unless all three
anchors are supplied independently:

```bash
python build_phaseb_bundle.py \
  --verify-only \
  --bundle-dir "${BUNDLE_ROOT}" \
  --expected-pipeline-contract-sha256 "${CONTRACT_SHA256}" \
  --expected-manifest-sha256 "${MANIFEST_SHA256}" \
  --expected-tree-sha256 "${TREE_SHA256}"
```

The r3 contract/manifest/tree hashes above identify only the preserved
historical r3 bundle and are not reusable for a newly resolved contract.

### 1. Build immutable metadata

**Completed for the fixed-10 acceptance cohort.**  The resulting release plan
is SHA256
`782d6e2b5da2e3e0c0bd4182100c338c37099eb4518d81e349be8a080fce57fb`;
the shard manifest is SHA256
`a9b4b798822ff3eb564d0fe1d10dda33b25f98eb20b33144ef1bd042b2ea64ae`.

For this fixed-10 release, `build_compare10_inventory.py` was run in a fresh
metadata directory.  It derived the exact cohort from
`config/rectifier_compare10_selection.json` and divided the entire 8-GiB
reservation across the ten rows.  `build_release_plan.py` was then run with:

```text
acceptance_profile = rectifier_compare10
release_id         = fixed10-downstream-20260806-r1
seed               = rectifier-compare10-frozen-v1
expected shard     = shard-0001, exactly 10 clips and 10 source videos
```

The planner must preserve the frozen selection order and bind the final
contract and source-lock hashes.

### 2. Adapt both immutable native-30 arms

**Completed.**  The reference manifest SHA256 is
`b424b9e7445ea6b0d2f85b55c8e9deacf3ab4a1369959d7d71c337c9864166f9`;
the candidate manifest SHA256 is
`ab6083486bf2c908fb568091e76143c6689e385d280e9d366f3af833b39fee00`.
Their manifest bytes differ because implementation provenance is intentionally
different.  An independent audit nevertheless confirmed identical cohort order
and identical path-independent NPZ/left/right payload identities for all ten
clips.

`build_rectification_manifest.py` was run twice, once with `--arm reference`
and once with `--arm candidate`.  Both calls consumed the same r1 generation
receipt, comparison report, final envelope, new release plan, and the old r1
pipeline contract through `--source-pipeline-contract`.

Each adapter writes to its own new directory and must prove:

- the r1 evidence files still have the three frozen hashes above;
- the source/current lock transition is anchored by the scoped approved gate;
- rectification geometry is unchanged across the old and current contracts;
- all native inputs and final perspective outputs still match r1 identities.

### 3. Canonicalize both arms and run independent gates

**Next real-data acceptance step; not yet executed or authorized.**

Run `canonicalize_81f.py` in two fresh workspaces.  Both use the same candidate
shard and final contract but different rectification manifests/native roots.
Then persist the pure-JSON output of `check_canonical_gate.py` inside each
corresponding workspace.

Each arm must have exactly ten pairs with:

- 832x480;
- 16 fps;
- 81 physical frames, not 84 files with loader truncation;
- exact rational PTS `i/16` for frames 0 through 80;
- distinct left/right files with synchronized PTS;
- immutable per-clip receipts and aggregate manifest/summary.

### 4. Require the two-arm canonical comparison

Run `compare_canonical_outputs.py` before QA.  Its profile is derived from the
release plan; a caller-supplied profile cannot change it.  Passing requires all
ten clips and both eyes to have identical PTS and `numpy.array_equal` decoded
RGB24 frames for all 81 frames.

`downstream_evidence.py` will not accept QA evidence unless this comparison
report is present, hash-bound, and passing.

### 5. Run technical QA, then stop for human decisions

Run `strict_stereo_qa_81f.py` on the candidate canonical workspace.  A
`hard_pass` here means only that the technical/decode contract is valid.
Black-border, freeze, feature, and vertical-residual thresholds create review
flags; they are not automatic quality decisions.

Inspect every flagged contact sheet.  Each flagged clip requires one JSONL
decision containing:

```json
{
  "clip_id": "...",
  "decision": "accept or reject",
  "reviewer_id": "...",
  "rationale": "non-empty reason",
  "qa_receipt_sha256": "exact reviewed receipt hash"
}
```

Run `review_qa_81f.py`, then `check_qa_review_gate_81f.py`.  A reviewed
rejection is a resolved data outcome, not a broken gate.  Only the accepted,
candidate-order-preserving manifest proceeds.  Report selected, accepted,
rejected, and unresolved counts separately.

### 6. Caption only the accepted subset

Run `caption_81f.py` with the owner-approved snapshot, the final canonical
left-eye clips, the direct batch adapter, and the pinned media tools.  It loads
the model once for the shard, samples the frozen 30 indices from the physical
81 frames, and creates an accepted-only `left/right/txt` dataset view.

Before and after the batch, the exact approved snapshot file set, every file
hash, symlink layout, model/tool/media identities, and runtime identity must be
unchanged.  Then run `check_caption_gate_81f.py` independently.

### 7. Generate and independently audit a fresh V4 dual cache

Run `cache_dual_81f.py` with:

- the accepted-only caption manifest and dataset view;
- the frozen 832x480x81 dataset template;
- the frozen dual/GA16/standard-AdamW target template;
- the complete V4 code root and complete Wan model root;
- the actual V4 Python/DeepSpeed launcher;
- a brand-new `right/cache/wan_stereo` reservation created atomically by the
  controller.

The user-supplied environment JSON is configuration input, not trusted package
identity.  The actual launcher probes Python, PyTorch, Transformers, Datasets,
PyArrow, DeepSpeed, CUDA, cuDNN, torch build and GPU identity before/after; the
independent gate probes them again.  It also verifies the complete code/model
trees and the actual V4 `metadata_intermediate`, `metadata.arrow`, grouping,
SQLite, and tensor-to-stem layout.

Run `check_cache_gate_81f.py` only after generation succeeds.  Any cache-root
race, extra metadata, missing tree member, runtime drift, tensor mismatch, or
caption/cache seal mismatch is a hard failure.

### 8. Build a non-authorizing evidence index

Record stages in exactly this order:

```text
rectification
canonical_81f
canonical_compare
qa_reviewed
caption
cache
```

`downstream_evidence.py` validates the full gate schemas, identities, artifact
roles, hashes, sample scopes, and transitions.  Its final object is deliberately
`authority = e2e_evidence_index` with `promotion_authorized = false`.  It is an
index over the independent stage gates, not a replacement for them and not an
automatic promotion decision.

## Failure and retry rules

- Stop at the first nonzero command, hash mismatch, failed gate, insufficient
  space, missing decision, model/runtime drift, or unexpected existing path.
- Preserve the complete failed workspace and logs in place.
- Do not clean, move, upload, overwrite, or repair the failed workspace.
- A retry uses a separately approved new run/generation root.
- A running state can be abandoned only after the operator independently
  verifies that the exact process is absent and supplies the exact attempt ID
  and a non-empty reason.  There is no timeout-based lease stealing.

## What a pass would and would not establish

A complete pass establishes that this exact fixed cohort can traverse the
approved candidate rectifier, physical-81 canonicalization, reviewed QA,
ShareCaptioner, and V4 dual-cache interfaces under the recorded environment.

It does **not** establish full-scale throughput, 5k yield, storage sufficiency,
interruption recovery at scale, or arbitrary-shard rectification.  Before
`pilot100`, `interruption500`, or 5k, implement a generic approved-candidate
rectifier executor with per-clip receipts, source-aware scheduling, failure
isolation, explicit retry/abandon semantics, and interruption tests.
