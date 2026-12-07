# Parameter-free annealed MTP (`--mtp-schedule`)

Student Track A experiment. It adds a training-only auxiliary objective and changes nothing else: same model and parameter count (146,496,016), data, order, mixture, schedule, sampled-softmax candidates, seed, and validation.

## Objective

Position *t* ordinarily learns x[t+1]. With MTP the same hidden state and the same tied output projection are also scored against x[t+2] and x[t+3]:

```
loss = CE_1 + w2 * CE_2 + w3 * CE_3
```

`CE_k` is the mean cross entropy over the positions whose target k tokens ahead lies inside the same row (the last k-1 positions of each row are excluded, so no extra corpus token is read). With s the 0-based optimizer step and x = s / total_steps:

| Steps (3B recipe) | Weights | Softmax |
|---|---|---|
| 0–6,103 (3s < total) | [1, 0.5, 0.25(1−3x)] | sampled, P=10,240 |
| 6,104–12,206 (3s < 2·total) | [1, 0.5(2−3x)] | sampled, P=10,240 then 14,336 |
| 12,207–18,309 | [1], next-token only | sampled P=14,336, then full from 12,817 |

The weights follow the modded-nanogpt record of 2025-12-22 (PR #178), `[1, 0.5, 0.25->0] -> [1, 0.5->0] -> [1]`, as fractions of training. Under the sampled softmax the auxiliary targets of valid positions are already candidates (they are next-token targets of later positions in the same row), so the candidate sets are identical to the control.

`anneal-shuffled` is the mechanism ablation: identical weights and cost, but the valid t+k labels of each offset are permuted across the microbatch (deterministically from seed, step, microbatch and offset).

Implementation: `mtp.py` (schedule, labels, counts, resume check), `model.py` (`forward(..., mtp_labels=...)` returns the unweighted terms), `train.py` (weights applied in eager mode, logging, checkpoint/resume), `scripts/train.sh` (environment variables), `loss_plots.py` (third panel).

## Commands

```bash
# Pilot P0: unchanged objective, 500 updates of the full schedule, then stop.
GPU_ID=0 OUT_DIR=runs/p0_off_500 MTP_SCHEDULE=off STOP_AFTER_STEPS=500 bash scripts/train.sh
# Pilot P: MTP, 500 updates.
GPU_ID=0 OUT_DIR=runs/p_mtp_500 MTP_SCHEDULE=anneal STOP_AFTER_STEPS=500 bash scripts/train.sh
# R1: full candidate run.
GPU_ID=0 OUT_DIR=runs/r1_mtp_anneal MTP_SCHEDULE=anneal bash scripts/train.sh
# R2: ablation.
GPU_ID=0 OUT_DIR=runs/r2_mtp_shuffled MTP_SCHEDULE=anneal-shuffled bash scripts/train.sh
# Resume: keep the same MTP_SCHEDULE (a mismatch is refused).
GPU_ID=0 OUT_DIR=runs/r1_mtp_anneal MTP_SCHEDULE=anneal bash scripts/train.sh --resume runs/r1_mtp_anneal/latest.pt
```

`STOP_AFTER_STEPS=N` keeps the full 18,310-update schedule (learning rate, mixture, candidates and MTP weights are those of the full run), stops after N updates, saves `latest.pt` and writes no final checkpoint. Resuming that checkpoint without `STOP_AFTER_STEPS` continues the same run.

## Logs

In `metrics.jsonl` train events, `loss` stays the next-token training CE (sampled when P < 32,768), the same quantity as the control's `loss`. MTP runs add `objective` (weighted sum actually optimized), `mtp_ce_t2`, `mtp_ce_t3` (unweighted means; `null` when inactive), `mtp_w2`, `mtp_w3`, and cumulative `mtp_aux_targets_t2`, `mtp_aux_targets_t3`. The `start` event schedule holds `mtp_schedule`, `mtp_definition` and `mtp_planned_aux_targets` (3B: t+2 1,999,018,320; t+3 999,102,720); `complete` repeats the totals. Input tokens are counted once: 2,999,910,400. None of the training terms is comparable with the frozen full-vocabulary validation CE.

## Checks

```bash
python -m unittest tests.test_mtp -v
```

CPU: schedule boundaries and counts, label alignment, candidate support, loss and gradients against an explicit log-softmax reference (full and sampled), gradient accumulation, causality, validation without MTP, parameter count, the launcher, a tiny end-to-end run, stop and resume equal to an uninterrupted run, and `off` bitwise equal to the unmodified trainer at `99aa2da` (needs the git history). `LigerGpuTests` runs only with CUDA and Liger: run it on the course GPU before the pilot.

The weights are applied outside the compiled model, so their values never trigger recompilation; the number of active terms changes twice (steps 6,104 and 12,207), which adds two shape variants to compile.
