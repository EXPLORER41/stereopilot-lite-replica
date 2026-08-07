# Stereo4D production pipeline v1

This directory is the reusable, manifest-driven successor to the frozen
`stereo4d_pilot100` experiment.  It is intentionally a separate code path:
the completed 84-frame pilot remains evidence and is never used as a writable
production workspace.

## Scope of v1

The production contract is:

- official StereoPilot rectification geometry pinned by commit and Git blob;
- the official implementation remains approved, and the frozen
  `pilot100-compat-rectifier` is additionally owner-approved only for the
  832x480/HFOV90/native30 rectification stage;
- perspective output at HFOV 90 degrees and 832x480;
- canonical output at 16 fps with **81 physical frames**;
- captions sampled only from the final 81-frame left-eye video;
- source-aware shards that never split one `video_id` across shards;
- per-clip atomic receipts and immutable release/shard manifests;
- no cleanup, move, upload, or remote-delete operation in this code package.

The exact official 58k manifest, its complete selection policy, and the
authors' final 16-fps/81-frame encoding implementation are not public.  The
result must therefore be described as `StereoPilot-compatible Stereo4D`, not
as a byte-identical copy of the official 58k release.

## Three independent units

1. **Pipeline release**: `stereo4d-prod-v1`.  Code, official-source lock,
   model revisions, prompts, and output contracts are frozen once.
2. **Dataset release wave**: about 5,000 planned candidate clips.  A wave may
   contain 4,900-5,100 clips when keeping a source video intact would otherwise
   cross the nominal boundary.  The accepted count is reported only after QA;
   a later immutable supplement wave can backfill failures.
3. **Execution shard**: the retry and disk-pressure unit.  With the currently
   observed free space and an 80 GiB free-space floor, the active 8 GiB cap is
   expected to yield roughly 10-20 clips per shard.  Only after storage is
   separately verified and released may the byte cap and shard size rise.

Changing to a new 5,000-clip release changes only the input inventory,
`release_id`, and generated shard manifests.  It does not rebuild the
rectification, canonicalization, QA, caption, or cache implementation.

## Files

- `config/official_sources.lock.json`: immutable upstream identities.
  It also records scoped implementation approvals and their immutable gate
  evidence; a rectifier approval does not approve downstream stages.
- `config/pipeline_contract.example.toml`: public, site-neutral contract
  template.  Copy it to the ignored `config/pipeline_contract.toml` (or another
  private path), replace every site root, record its new SHA256, and pass that
  path explicitly to each runtime command.  The public template is not the
  machine-resolved contract used by any historical bundle.
- `build_compare10_inventory.py`: metadata-only builder that derives the exact
  frozen ten-row inventory and full 8-GiB reservation from the reviewed
  selection; it does not inspect dataset payloads.
- `build_release_plan.py`: deterministic `video_id`-aware release and shard
  planner.  For `rectifier_compare10` it additionally enforces the frozen
  cohort membership and order.  It writes metadata only.
- `build_rectification_manifest.py`: converts the immutable fixed-10
  rectifier evidence into canonicalizer inputs while verifying the old/current
  lock and contract transition.  This is an evidence adapter, not a generic
  rectification executor.
- `canonicalize_81f.py`: atomic, receipt-backed physical-81-frame encoder.
- `check_canonical_gate.py`: fail-closed independent canonical gate.
- `strict_stereo_qa_81f.py`: receipt-backed QA using frames 0/40/80.
- `review_qa_81f.py` and `check_qa_review_gate_81f.py`: immutable human-review
  ledger.  A resolved rejection is a valid gate outcome; only the accepted,
  candidate-order-preserving subset proceeds.
- `caption_81f.py`, `sharecaptioner_direct_batch_adapter.py`, and
  `check_caption_gate_81f.py`: one-model-load shard captioning from the final
  left-eye physical-81 clip, plus an accepted-only `left/right/txt` dataset
  view.  The view reserves only `right/cache/wan_stereo` for the next stage.
- `probe_caption_snapshot.py`, `caption_snapshot_identity.py`, and
  `CAPTION_MODEL_SNAPSHOT_APPROVAL.md`: read-only complete snapshot identity,
  constrained Hugging Face blob-symlink policy, and explicit owner-approval
  gate.  A revision-named directory alone never authorizes model loading.
- `cache_dual_81f.py` and `check_cache_gate_81f.py`: fresh-only V4 dual cache
  generation and independent SQLite/Arrow/tensor audit.  Per-shard TOMLs are
  rendered from two hash-locked templates by changing only six path fields;
  the real launcher runtime plus complete code/model trees are independently
  sealed and rechecked.
- `compare_canonical_outputs.py`: exact two-arm 81-frame/PTS/RGB24 comparison;
  its execution profile is derived from the release plan and shard manifest.
- `downstream_evidence.py`: fixed-10-only, pathless stage-evidence index for
  rectification -> canonical -> canonical comparison -> reviewed QA -> caption
  -> cache.  It cannot authorize promotion and does not replace stage gates.
- `state_store.py`: token-bound state transitions, including explicit manual
  abandonment after an interrupted process has independently been shown absent.
- `compare_rectifier_outputs.py`: decoded-frame comparison for the fixed
  10-clip official/current rectifier regression.
- `run_rectifier_compare10.py`: fail-closed two-arm generator and immutable
  evidence-envelope runner for that fixed cohort.
- `RECTIFIER_COMPARE10_RUNBOOK.md`: parameterized site roles, approval
  boundary, space budget, execution contract, and exact acceptance rule.
- `FIXED10_DOWNSTREAM_ACCEPTANCE_RUNBOOK.md`: next real-data canonical and
  downstream acceptance wave; it is documentation only until separately
  approved for remote deployment/execution.

## Contract and bundle invocation

Every runtime command receives a site-resolved private contract through an
explicit `--pipeline-contract`; the public example is not executable as-is.
The Phase-B bundle builder additionally requires the caller to pin the SHA256
of those exact contract bytes:

```bash
python build_phaseb_bundle.py \
  --metadata-root "${METADATA_ROOT}" \
  --output-dir "${BUNDLE_ROOT}" \
  --pipeline-contract "${PIPELINE_CONTRACT}" \
  --expected-pipeline-contract-sha256 "${CONTRACT_SHA256}"
```

The successful build emits a new manifest SHA256 and tree SHA256.  Record both
outside the bundle before transfer.  A verifier must receive all three
independently trusted anchors; values read only from the bundle are not trust
anchors:

```bash
python build_phaseb_bundle.py \
  --verify-only \
  --bundle-dir "${BUNDLE_ROOT}" \
  --expected-pipeline-contract-sha256 "${CONTRACT_SHA256}" \
  --expected-manifest-sha256 "${MANIFEST_SHA256}" \
  --expected-tree-sha256 "${TREE_SHA256}"
```

The historical r3 anchors are recorded below for audit only.  They must not be
substituted when building or verifying a bundle from a different site
contract.

## Safety boundary

The completed pilot root and existing datasets are protected inputs.  This
package contains no deletion or cloud-transfer command.  Before any future
remote deployment, dataset upload, move, archive cleanup, or removal, present
the exact source and destination paths, byte counts, hashes, recovery evidence,
and command to the owner and wait for explicit approval.

## Acceptance sequence

1. Preserve and independently verify the historical Phase-B r3 bundle and
   upstream lock identities. **Complete for r3 only.** Any newly built bundle,
   including one made from this public refactor, receives and records a new
   identity.
2. Run both rectifiers from raw WebM + NPZ in fresh isolated directories for a
   fixed 10-clip cohort, then compare decoded frames and PTS. **Complete:** r1
   passed exact rational PTS and decoded-RGB24 equality for all 20 clip/eye
   pairs.  The run generated 80 MP4 files in total and the evidence envelope
   verified the 40 final perspective MP4 files.
3. Run a real-data canonical regression in a new workspace and require
   832x480, 16 fps, **81 physical frames**, PTS `i/16`, and cross-arm decoded
   equality.  This is a separate gate from the completed native30 test.
4. Complete fixed-10 candidate QA/review, accepted-subset caption and fresh V4
   dual-cache gates under the same evidence chain.
5. Run the 81-frame path on the frozen 100-clip cohort.  Every selected item
   must be reviewed; only the accepted subset is required to caption/cache.
   Report selected, accepted, rejected, and failed counts separately.
6. Run a 500-clip acceptance wave in disk-safe source-aware shards with
   injected interruption and bad-item recovery tests.
7. Only then start the first approximately 5,000-clip release.

## Current readiness

The remote fixed-10 r1 gate passed with run ID
`4ad98a3fbb1be9323e561a8fb6b3908b`.  Its immutable evidence identities are:

- generation receipt:
  `1864d082c1d95302dcaa0e60f968a5348f013e1dcbdc4baa324afef478fb7380`;
- exact comparison report:
  `5dffa339969780e6b3c90fa53f40b5cd4c7deece667c352d943c8d9479b80606`;
- final envelope:
  `31e0ba952e94a2b4f3a71812bd356f73046bbf6b4ebcba07c865d5ab5a327d7f`.

The owner-approved result is deliberately scoped to the frozen candidate's
832x480/HFOV90/native30 rectification behavior.  It does **not** establish that
canonical81, QA, caption, cache, or the full-scale production chain is ready.
The local physical-81 and fail-closed contract suite is green (`111/111` tests on
2026-08-07).  This includes accepted-subset propagation, the real V4
`sample_manifest` loader interface, byte-exact legacy-folder versus in-memory
MJPEG extraction, owner-gated snapshot identity, caption/cache dataset-view
seal equality, real V4 cache metadata-layout fixtures, complete code/model and
launcher-runtime identity, fixed-cohort enforcement, mandatory two-arm
canonical comparison, interruption state transitions, and corruption/forgery
tests.  These are synthetic/contract tests; they are not a substitute for the
next real-GPU, real-model fixed-10 run.

The fixed-10 Phase-B metadata boundary was then exercised on the frozen real
rectification outputs.  The historical, machine-bound bundle r3 passed its
independent 32-file verifier with manifest SHA256
`61d98773d7f54217e0d0f36d925e53adeacbf8b003d65a5a3f77f73c07b401b8`
and tree SHA256
`8ed017e19be1b69d43783604ff40d0d51e3b0f3bf07a7c0cff4b9c0cb0ff5bef`.
Its site-resolved pipeline-contract SHA256 was
`10632c48dffd252f3c55f42807d17ad2553c09c8191870f5f8005109211d6f0c`.
These three hashes identify that preserved historical artifact.  The public
contract example intentionally has different storage roots and identity, so it
cannot and must not be presented as a byte-for-byte r3 rebuild input.
Both reference and candidate adapters passed all ten clips.  A separate
read-only audit verified identical clip order and identical path-independent
NPZ/left/right identities, including video byte hashes, frame counts, exact
PTS hashes, and first/last PTS.  This validates the rectification evidence
transition only; it did not execute canonicalization, QA, captioning, or cache
generation.  See
`../../docs/validation/stereo4d_prod_v1_fixed10_rectification_adapter.md`.

The caption snapshot identity gate is now owner-approved.  The reviewed
manifest pins `Lin-Chen/ShareCaptioner-Video` revision
`b59e7f65811bf91150508bbfbb49ce7a59226ec9`, manifest SHA256
`80f9a009fe8c30b059596c97eef8d049a85b2873b1650064e00c757651947d51`,
and tree SHA256
`714defcd790f79afe592e6fb1289ce089a7d3291ddcc25277d5102c21c5ab7f2`.
This approval establishes the byte identity chosen by this project; it does
not assert that StereoPilot used the same revision, runtime, implementation,
or caption mode.

The lock promotion changed the official source-lock SHA256 to
`046b21116e8e56f55fb9facf0e177a2abe703a7d7c5be1457951f586410c321d`.
Existing release metadata bound to the prior lock cannot authorize a new run.
The fixed-10 inventory, release plan, evidence adapters, and Phase-B bundle
have now been rebuilt against that promoted lock, and both rectification
adapters passed.  The next separately approved payload action is to
canonicalize the two arms in fresh workspaces, run both independent canonical
gates, and require exact cross-arm 81-frame/PTS/RGB24 equality as described in
`FIXED10_DOWNSTREAM_ACCEPTANCE_RUNBOOK.md`.  No canonical, QA, caption, cache,
or larger-cohort execution is authorized merely by this README.

Another hard production blocker remains after that acceptance run: there is no
generic rectification executor for an arbitrary release-plan shard.  The
fixed-10 runner is intentionally locked to its promotion cohort.  Before
`pilot100`, `interruption500`, or a 5k release, implement and test a generic
approved-candidate rectification stage with per-clip atomic receipts, failure
isolation, explicit retry/abandon semantics, and interruption recovery.
Invalid immutable artifacts are never repaired in place; recovery uses a new
workspace while preserving the failed workspace as evidence.
