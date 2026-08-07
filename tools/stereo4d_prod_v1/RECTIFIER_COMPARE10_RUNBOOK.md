# Fixed-10 rectifier equivalence runbook

Status: **r1 PASS; owner-approved only for scoped native30 rectification**.

This gate compares the official StereoPilot `rectify_832.py` with the frozen
pilot-compatible `rectify_stereopilot.py`.  It is a native 30-fps rectification
test only.  Canonical 16-fps/81-frame, QA, caption, and cache acceptance remain
separate downstream gates.

## Owner-approval boundary

The r1 tooling transfer and execution were separately owner-approved.  Any
future remote write must again present the exact paths and planned operations
to the owner and wait for explicit approval.  This includes a retry root,
canonical81 regression, directory creation, code/config transfer, and new
experiment outputs.

No step in this run deletes, moves, archives, uploads to cloud storage,
overwrites, or edits an existing dataset/evidence file.  A failed run remains
in place.  A retry uses a newly approved `r2` root; it never repairs or clears
`r1` in place.

## Site-local path roles

Resolve these variables privately and verify every target before execution.
They are documentation roles, not public defaults or authorization:

```text
SITE_ARTIFACT_ROOT=<absolute site artifact root>
FROZEN_PILOT_ROOT=<absolute frozen pilot input root>
CANDIDATE_CODE_ROOT=<absolute candidate rectifier code root>
RECTIFY_PYTHON=<absolute rectification Python executable>
FFMPEG_BIN=<absolute FFmpeg executable>
FFPROBE_BIN=<absolute FFprobe executable>
RECTIFIER_R1_BUNDLE_ROOT=${SITE_ARTIFACT_ROOT}/stereo4d_prod_v1_compare10_bundle_20260805
RECTIFIER_R1_RUN_ROOT=${SITE_ARTIFACT_ROOT}/stereo4d_prod_v1_rectifier_compare10_20260805_r1
```

## Read-only preflight evidence (2026-08-05)

- Frozen input-root role: `${FROZEN_PILOT_ROOT}`
- Candidate code-root role: `${CANDIDATE_CODE_ROOT}`
- All 10 NPZ files and all 10 unique raw VR180 files exist.
- Raw input bytes: 7,404,910,283; NPZ bytes: 401,546,802.
- Candidate Git revision:
  `3f40d4139d6ed4126b50ae13cea80e77bd2affd9`.
- Candidate script SHA256:
  `2d7b413ec5f7ca54cd9a2a08548f94ccb6c3421be666a3ae27d1efcebd190dd5`.
- Shared `utils.py` SHA256:
  `16572c2812eb5c17aaf0685bb1ccc33e25f01780b5135eed28540bf4558449d1`.
- Official script SHA256:
  `d46528a7f31c4207fb7aaa81936dfd87b652e95b141e0b77560d2284395365ea`.
- The candidate reads `<video_id>.mp4`; the official implementation reads
  `<video_id>.webm`.  For all 10 sources the frozen pilot `.mp4` aliases are
  symlinks whose resolved inode and size equal the corresponding `.webm`.
- Free bytes: 97,776,611,328 (about 91.1 GiB), leaving about 11.1 GiB above
  the mandatory 80-GiB floor.
- One observed candidate arm occupies 154,180,766 bytes.  A linear two-arm
  estimate is 308,361,532 bytes (about 294 MiB).  The run reserves a
  conservative 1-GiB budget and must not start unless
  `free_bytes - 1 GiB >= 80 GiB`.

## r1 immutable remote paths

The small immutable tooling bundle is separate from the r1 run root so the
runner could enforce a no-replace directory creation as its execution commit
point:

```text
${RECTIFIER_R1_BUNDLE_ROOT}/
    run_rectifier_compare10.py
    compare_rectifier_outputs.py
    contract_utils.py
    config/
      rectifier_compare10_selection.json
      pipeline_contract.toml
      official_sources.lock.json
    reference/rectify_832.py

${RECTIFIER_R1_RUN_ROOT}/
    reference/
    candidate/
    logs/
    receipts/
    preflight_plan.json
    generation_receipt.json
    exact_comparison_report.json
    final_envelope.json
    run_result.json        # pass only
    failure.json           # failure only
```

The only payload generated was 80 new MP4 files: four intermediates/finals per
clip, for 10 clips and two arms.  The input videos and NPZ files are neither
copied nor relinked.  The runner reads the frozen pilot's existing `.webm` and
`.mp4`-alias roots directly and proves `samefile`, size, and SHA256 equality.
The candidate script and `utils.py` are also read in place from their locked
existing code root; only the seven small local tooling/config/reference files
shown in the bundle were transferred after owner approval.

## Matched execution contract

Both arms run sequentially in the fixed manifest order with:

```text
Python:  ${RECTIFY_PYTHON}
FFmpeg:  ${FFMPEG_BIN}
FFprobe: ${FFPROBE_BIN}
working directory: ${CANDIDATE_CODE_ROOT}
PYTHONPATH: ${CANDIDATE_CODE_ROOT}
JAX_PLATFORMS=cpu
PYTHONNOUSERSITE=1
PYTHONDONTWRITEBYTECODE=1
PYTHONHASHSEED=0
OMP_NUM_THREADS=1
MKL_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
```

The runner records interpreter/tool/package identities, the exact environment,
commands and exit codes, and pre/post SHA256 identities for both scripts,
`utils.py`, every NPZ, every resolved raw source, and all 40 final perspective
MP4 files (20 matched clip/eye pairs across the two arms).  Reference and
candidate input names must resolve to the same inode and bytes.  Existing
output roots, receipts, reports, or envelopes are a hard failure.

Before comparison, the runner publishes an immutable `generation_receipt.json`
with status `generated`.  After comparison it publishes an immutable
`final_envelope.json` binding the generation-receipt SHA256, comparison-report
SHA256, comparison exit code, and all generation identities.  The final
envelope, not an unlinked comparison report, is the sole technical evidence
for a promotion review.  Its own `promotion_authorized=false` prevented any
automatic state change; the subsequent scoped lock promotion required separate
explicit owner approval.

Reference CLI parameters are 832x480, HFOV 90, and the `.webm` input name.
Candidate CLI parameters explicitly set `--output_width 832`,
`--output_height 480`, `--output_hfov 90`, and use the `.mp4` alias.  Both use
the same NPZ input and underlying raw bytes.

## Exact acceptance

The comparison templates are:

```text
reference left:  {clip_id}/{clip_id}-left_rectified_832_480_hfov90.mp4
reference right: {clip_id}/{clip_id}-right_rectified_832_480_hfov90.mp4
candidate left:  {clip_id}/{clip_id}-left_rectified.mp4
candidate right: {clip_id}/{clip_id}-right_rectified.mp4
```

Pass requires all 10 clips and both eyes to be 832x480, 30 fps and 199 frames;
all 3,980 decoded RGB24 frames must be `numpy.array_equal`, and all rational PTS
must equal `i/30`.  MP4 byte equality is recorded but is not an acceptance
criterion.

## r1 result and scoped approval

r1 passed the exact acceptance rule:

- run ID: `4ad98a3fbb1be9323e561a8fb6b3908b`;
- generation receipt SHA256:
  `1864d082c1d95302dcaa0e60f968a5348f013e1dcbdc4baa324afef478fb7380`;
- exact comparison report SHA256:
  `5dffa339969780e6b3c90fa53f40b5cd4c7deece667c352d943c8d9479b80606`;
- final envelope SHA256:
  `31e0ba952e94a2b4f3a71812bd356f73046bbf6b4ebcba07c865d5ab5a327d7f`;
- 80 MP4 files generated in total, including 40 final perspective MP4 files
  whose identities were bound and verified by the envelope;
- 20 clip/eye pairs and all 3,980 corresponding frame pairs passed exact
  rational PTS and decoded-RGB24 comparison.

After reviewing that immutable evidence, the owner approved the frozen
`pilot100-compat-rectifier` as a second implementation alongside the official
StereoPilot rectifier.  This approval is limited to 832x480, HFOV90, native30
rectification.  It does not approve canonical 16-fps/physical-81 output, QA,
caption, cache, full-scale operation, or the complete production chain.  The
next independent gate is the real-data canonical81 regression; the old pilot's
physical-84/loader-81 behavior is not the new physical-81 acceptance rule.

## Stop conditions

Stop immediately and preserve the whole run root if any target already exists,
an input/code/dependency identity changes, free space would fall below 80 GiB,
a subprocess times out or exits nonzero, an output is partial or structurally
wrong, or any PTS/pixel differs.  Do not retry, overwrite, clean, move, or
transfer the failed evidence without a new explicit approval.
