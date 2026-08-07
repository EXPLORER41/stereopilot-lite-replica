# ShareCaptioner snapshot identity and owner approval

The model repository name and 40-character revision are not sufficient proof
of the bytes that will execute. `trust_remote_code=True` loads Python from the
snapshot, so captioning is fail-closed until the complete snapshot identity is
reviewed and anchored by `config/official_sources.lock.json`.

This is a two-stage process. The probe never grants approval and never edits
the snapshot or source lock.

## Historical pathless preflight result

The preserved r1 attempt failed before snapshot enumeration because its
Python 3.10 runtime did not provide `tomllib`.  The fresh r2 attempt used
Python 3.11 and completed the read-only probe: 19 files, 19 permitted
same-repository Hugging Face blob symlinks, and 17,197,017,494 content bytes.
Its manifest SHA256 is
`80f9a009fe8c30b059596c97eef8d049a85b2873b1650064e00c757651947d51`
and its tree SHA256 is
`714defcd790f79afe592e6fb1289ce089a7d3291ddcc25277d5102c21c5ab7f2`.
The owner approved this exact byte identity for this project's caption stage;
the result does not establish which revision or caption mode StereoPilot used.
Site-local paths are deliberately omitted from this reusable record.

## 1. Read-only identity preflight

Run the probe against the exact offline snapshot intended for captioning:

```bash
python probe_caption_snapshot.py \
  --model-snapshot /absolute/path/to/snapshots/b59e7f65811bf91150508bbfbb49ce7a59226ec9 \
  --model-id Lin-Chen/ShareCaptioner-Video \
  --model-revision b59e7f65811bf91150508bbfbb49ce7a59226ec9 \
  --output /fresh/review/location/sharecaptioner.snapshot.manifest.json
```

The deterministic candidate manifest lists every relative file path, storage
type, content byte size, and content SHA256, plus exact file/symlink counts,
total bytes, and aggregate tree SHA256. `--output` must be a fresh path outside
the model snapshot. Omitting it prints the same manifest to stdout.

The only accepted symlinks are relative Hugging Face snapshot-file links from
`<repo>/snapshots/<revision>/...` into a real file under the same
`<repo>/blobs/...` tree. The manifest records their relative targets. Absolute
links, directory links, links outside that blobs tree, broken links, and
symlink chains fail the probe. A copied all-regular-file snapshot is also valid,
but has a different storage identity and therefore needs its own approval.

## 2. Owner review and explicit lock promotion

Review at least:

- the requested model ID and exact revision;
- the complete path list, especially all `.py`, `.json`, tokenizer, and weight
  files loaded under `trust_remote_code=True`;
- every per-file size and SHA256 against a trusted download/archive source;
- the symlink count and every recorded relative blob target;
- manifest SHA256, tree SHA256, file count, and total bytes.

Then place the reviewed manifest under the directory containing
`official_sources.lock.json` and explicitly change
`caption.snapshot_approval.status` from `pending_owner_review` to
`owner_approved`. Fill in the relative `manifest_role`, exact manifest SHA256,
tree SHA256, file/symlink counts, total bytes, and a non-empty approval basis.
This is a manual owner decision; the probe has no command that edits or
promotes the lock.

Until real reviewed values are present, both `caption_81f.py` and
`check_caption_gate_81f.py` stop before model loading. Never insert guessed,
placeholder, or locally fabricated production hashes.

## 3. Execution and revalidation

At execution time the caption controller:

1. verifies the manifest file identity against the owner-approved lock;
2. checks its schema and model/revision/aggregate identities;
3. re-enumerates the live snapshot and requires the exact approved file set,
   storage types, relative link targets, sizes, and content hashes;
4. repeats the complete snapshot check after the one-model-load caption batch;
5. records the manifest identity, tree identity, approval status, and identity
   controller hash in immutable caption evidence.

Missing files, extra files, changed bytes, changed symlink layout, or a merely
same-named revision directory fail closed. Generate a new candidate manifest
and repeat owner review whenever the snapshot changes.
