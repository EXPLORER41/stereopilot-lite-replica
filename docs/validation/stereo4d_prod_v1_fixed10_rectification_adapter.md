# Stereo4D prod-v1 fixed-10 rectification adapter validation

Date: 2026-08-07

## Result

The fixed-10 reference and candidate rectification evidence adapters both
passed.  An independent read-only audit verified that the two manifests retain
the same ordered ten-clip cohort and the same path-independent NPZ, left-video,
and right-video identities for every clip.

This is a rectification-evidence boundary milestone.  It does not claim that
canonicalization, QA, captioning, cache generation, interruption recovery at
scale, or a 5k release has passed.

## Frozen inputs

- historical site-resolved r3 pipeline contract SHA256:
  `10632c48dffd252f3c55f42807d17ad2553c09c8191870f5f8005109211d6f0c`
- promoted official-source lock SHA256:
  `046b21116e8e56f55fb9facf0e177a2abe703a7d7c5be1457951f586410c321d`
- release plan SHA256:
  `782d6e2b5da2e3e0c0bd4182100c338c37099eb4518d81e349be8a080fce57fb`
- fixed shard manifest SHA256:
  `a9b4b798822ff3eb564d0fe1d10dda33b25f98eb20b33144ef1bd042b2ea64ae`
- upstream generation receipt SHA256:
  `1864d082c1d95302dcaa0e60f968a5348f013e1dcbdc4baa324afef478fb7380`
- upstream exact comparison report SHA256:
  `5dffa339969780e6b3c90fa53f40b5cd4c7deece667c352d943c8d9479b80606`
- upstream final envelope SHA256:
  `31e0ba952e94a2b4f3a71812bd356f73046bbf6b4ebcba07c865d5ab5a327d7f`

## Bundle identity

- file count: 31 payload files, 32 including `bundle_manifest.json`
- payload bytes: 698,346
- bundle manifest SHA256:
  `61d98773d7f54217e0d0f36d925e53adeacbf8b003d65a5a3f77f73c07b401b8`
- bundle tree SHA256:
  `8ed017e19be1b69d43783604ff40d0d51e3b0f3bf07a7c0cff4b9c0cb0ff5bef`

The bundle was independently verified both before and after transfer.  Its
exact file set, byte identities, contract/lock bindings, selection order,
release plan, and shard identity matched.

This identity belongs to the preserved machine-bound r3 artifact.  The public
`pipeline_contract.example.toml` is site-neutral and intentionally differs;
it is not a byte-for-byte r3 rebuild input.  Any newly resolved private
contract and bundle require their own recorded SHA256 identities.

## Adapter evidence

| Evidence | Reference | Candidate |
|---|---|---|
| status | pass, 10/10 | pass, 10/10 |
| rectification manifest SHA256 | `b424b9e7445ea6b0d2f85b55c8e9deacf3ab4a1369959d7d71c337c9864166f9` | `ab6083486bf2c908fb568091e76143c6689e385d280e9d366f3af833b39fee00` |
| summary SHA256 | `fc3b3c242fe85563fbd5d6967f8606a45f220036aaffb51a0759f55d94f1f33b` | `55de492f5281bbe552e2692afd97be1311b7c95db6353e2bcb0dd6bd0309477e` |
| stage envelope SHA256 | `9301b87504d65a621962250c47b6551f3e1074d7f6c02b99231a813950db1fb0` | `9831f88abb0fe25167c8a8173263f0ac84856f9d6303e29d34c41257286b4770` |
| receipt aggregate SHA256 | `9ab491b5d4f39a9e62080dbdd52ca1cbe457af4899b7a1eabbced3798baaf436` | `666c03d40995d5c6da0b82fb515fb70bb669dbc945fbd0f5caca7c0d332c9889` |

The two manifest hashes are expected to differ because each record binds its
selected implementation provenance.  The cross-arm audit ignored only
machine-local paths and compared clip/video ordering plus all semantic NPZ and
stereo payload fields.  It confirmed equality of NPZ timestamp semantics and
hashes, MP4 sizes and byte hashes, decoded frame counts, exact rational PTS
hashes, and first/last PTS.

## PTS defect found and corrected

The first adapter attempt failed closed because it interpreted ffprobe's
six-decimal `best_effort_timestamp_time` display as an exact timestamp.  For a
30-fps stream with `time_base=1/15360`, the second frame was displayed as
`0.033333` even though its integer timestamp was 512 and its exact time was
`512/15360 = 1/30`.

The adapter, canonicalizer, and canonical gate now consistently calculate:

```text
Fraction(integer best_effort_timestamp) * Fraction(stream time_base)
```

They reject missing, non-integer, or boolean timestamps and non-positive time
bases.  The strict `i/30` and `i/16` grids were not relaxed to tolerance-based
comparisons.

## Validation and safety

- focused exact-PTS plus synthetic canonical E2E tests: 12/12 passed, no skip
- complete `stereo4d_prod_v1` suite: 111/111 passed
- production-code uses of `best_effort_timestamp_time`: zero
- reference/candidate clip order equal: yes
- reference/candidate path-independent payload identities equal: yes
- delete attempted: no
- move attempted: no
- cloud transfer attempted by adapters: no
- overwrite allowed: no

The failed first adapter workspace, the verified prior bundle, and all upstream
rectification evidence were retained unchanged.  The candidate adapter was not
started until the fresh reference adapter passed.

## Next acceptance boundary

Run each arm through physical 81-frame canonicalization in separate fresh
workspaces, pass both independent canonical gates, and require exact cross-arm
PTS and decoded RGB24 equality before starting candidate QA.  This requires a
separate payload execution approval and a fresh disk-space preflight.
