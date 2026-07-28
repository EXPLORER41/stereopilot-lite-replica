# Dual + Standard AdamW + GA1 Validation

## Status

**Validated on 2026-07-28** on one RTX 5090 with 32,607 MiB total VRAM.
The validation covered a 512-cache cold run, a real checkpoint resume, and an
official L2R inference smoke.

The training-bearing candidate was commit
`0f0cd5f46f0e5be8dadb4b12f739f942ce9cc7c7`, tree
`a74062bdbeae4573dd5ca707a5db1fd089de959d`. The final documentation and
validator follow-up changes do not alter the training model, dataset, optimizer,
or cache-namespace implementation used by the run.

## Frozen inputs

```text
model identity:             wan_stereo_dual
cache namespace:            wan_stereo
experiment seed:            20260726
optimizer:                  standard torch AdamW
microbatch / GA:            1 / 1
pipeline stages:            1
training dtype:             BF16
bucket:                     512 x 288 x 81
cold max steps:             2
cache tree SHA256:          ed3ac345b542a503578ab72605dae56b64d08af4db171bcd93ee3eee1e1af14b
resolved cold config SHA256: 80238bfda8d41de44071a0aa24f9f3b540c9efde098c468828fa0deb00159669
```

The cache fingerprint was identical before the cold run, after the cold run,
and after resume. No cache regeneration was requested.

## Cold two-update result

- process exit status: 0, ending with `TRAINING COMPLETE!`;
- both optimizer updates reported `skipped=0`;
- NVML peak: 31,108 MiB;
- monitored command elapsed time: 46.39 seconds;
- `global_step2`, L2R, R2L, and the dual manifest were saved;
- each direction contains 827 tensors and 1,419,015,232 parameters;
- L2R and R2L schemas match, while their file hashes differ;
- DeepSpeed stage 0 stored standard AdamW state inside
  `mp_rank_00_model_states.pt`, not a separate `*optim_states.pt` file;
- all 1,654 optimizer entries contain `step`, `exp_avg`, and `exp_avg_sq`;
- all 1,654 optimizer steps equal 2;
- checkpoint `global_steps`, client `step`, examples, and global samples equal 2;
- scheduler `last_epoch` equals 2 and the dataloader had pulled 3 batches.

Directional export SHA256 values:

```text
step2 L2R: a27dac4ba1ae406895f94008c218b358e7eb32712eaeea9178cbed00e4d52f42
step2 R2L: 018cec632fcb693b5510a49ecc3a6a7677ece7ae16e250850c9575cfa4bd7f5f
```

## Resume result

The resume config differed from the cold config only in `max_steps = 3`. It
loaded `global_step2`, reported resuming at step 3, completed one additional
standard AdamW update with `skipped=0`, and saved `global_step3` plus both
directional step-3 exports.

- process exit status: 0;
- NVML peak: 31,068 MiB;
- monitored command elapsed time: 57.46 seconds, including checkpoint loading;
- all 1,654 optimizer steps equal 3;
- checkpoint, scheduler, examples, and global samples equal 3;
- the dataloader had pulled 4 batches;
- all four source step-2 artifact hashes were unchanged;
- step-3 L2R and R2L hashes differ from each other and from their step-2 inputs.

```text
step3 L2R: a15958ee5993a39e33a40933e5831ca28b57e7400a63281e0538ee2b5033e0f6
step3 R2L: 0782edec257982a07da7d2b9af3a3fc61572329a081867837d547dccc2bc6b3d
```

This establishes mechanical optimizer/scheduler/dataloader continuity. It does
not claim bitwise equivalence with an uninterrupted run because the framework
does not persist every Python, NumPy, Torch, and CUDA RNG state.

## Official L2R inference result

Only the step-3 L2R export was passed to the official-format exporter and
`StereoPilot/sample.py`; the R2L checkpoint was not referenced by the inference
configuration.

- reference/input keys: 827 / 827;
- missing, extra, and shape-mismatched keys: 0 / 0 / 0;
- exporter LoRA keys: 0;
- inference exit status: 0, ending with `Inference completed!`;
- output: 832 x 480, 81 decoded frames, 16 fps;
- inference NVML peak: 24,528 MiB;
- monitored inference elapsed time: 24.08 seconds;
- both source step-3 directional hashes were unchanged after inference.

## Claim boundary

This result validates the 512-cache engineering execution, save, standard-AdamW
resume, dual export, and official L2R inference chain at GA1 on this 32 GiB GPU.
It does **not** establish convergence, paper-level quality, long-run stability,
832/GA16 feasibility on a 5090, or automatic multi-GPU partitioning. The
832/GA16 standard-AdamW config remains an unvalidated high-memory target.
