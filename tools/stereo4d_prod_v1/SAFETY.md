# Data-safety rules

These rules apply to every run of `stereo4d-prod-v1`.

1. Never use the completed pilot100 root or the existing 6,241-pair dataset as
   an output workspace.
2. Never overwrite an output whose live hash is not already bound to a valid
   receipt.  A mismatch is a hard failure that requires investigation.
3. A failed clip keeps its isolated staging directory.  The pipeline does not
   silently remove it.
4. No script in this package deletes, moves, uploads, or archives dataset
   payloads.
5. Future cleanup and transfer commands require a separate reviewed manifest
   and explicit owner approval.  Successful upload alone is insufficient;
   recovery evidence must include object size, SHA256, archive integrity, and
   expected clip/stem counts.
6. One `video_id` must remain in one execution shard.  Retry a failed clip from
   raw WebM + NPZ in a fresh directory; do not reuse a potentially lossy
   rectified-equirect intermediate from a failed attempt.
7. Release and shard manifests are immutable.  Replacements are recorded as a
   new wave or new release, never by editing completed history in place.
