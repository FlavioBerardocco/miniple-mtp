# Raw run evidence

Files copied unchanged from the rented GPU machine (via the authors' backup); `SHA256SUMS` lists their hashes. Checkpoints (`*.pt`) are not included. Times in the logs are Unix timestamps (UTC).

| Folder | Run | Command (from the repository root) | Status |
|---|---|---|---|
| `p0_off_500/` | P0, parity pilot, unchanged objective | `GPU_ID=0 OUT_DIR=runs/p0_off_500 MTP_SCHEDULE=off STOP_AFTER_STEPS=500 bash scripts/train.sh` | stopped after 500 updates (pilot) |
| `p_mtp_500/` | P, MTP functional pilot | `GPU_ID=0 OUT_DIR=runs/p_mtp_500 MTP_SCHEDULE=anneal STOP_AFTER_STEPS=500 bash scripts/train.sh` | stopped after 500 updates (pilot) |
| `r1_mtp_anneal/` | R1, candidate | `GPU_ID=0 OUT_DIR=runs/r1_mtp_anneal MTP_SCHEDULE=anneal bash scripts/train.sh` | complete |
| `r0b_control_off/` | R0′, control on the same machine | `GPU_ID=0 OUT_DIR=runs/r0b_control_off MTP_SCHEDULE=off bash scripts/train.sh`, then `... bash scripts/train.sh --resume runs/r0b_control_off/latest.pt` | complete (interrupted at update 6,560, resumed from 6,000) |
| `r2_mtp_shuffled/` | R2, ablation | `GPU_ID=0 OUT_DIR=runs/r2_mtp_shuffled MTP_SCHEDULE=anneal-shuffled bash scripts/train.sh` | complete |

Per run: `metrics.jsonl` (trainer events: `start` with all arguments and the schedule, `train` every 10 updates, `validation` every 250 updates, `complete` or `stopped`), `train.log` (console log), `status`, `prepare.log` (data check by the launcher); for full runs also `validation.json` (`scripts/evaluate_loss.py`, batch 20, BF16), `evaluation.json` (`scripts/evaluate.py`, zero-shot, no `--limit`) and `final_l3_mix.sha256`. `r1_mtp_anneal/validation_20261210_0819.json` is the first evaluation of R1; it was repeated after R0′ with an identical result (`validation.json`).

`r0b_control_off/metrics.jsonl` and `train.log` keep both segments of the interrupted run: the records of updates 6,001–6,560 of the first segment were replayed after the resume and are dropped before any plot or number (`analysis/analyze.py`, `reconcile`).

Also here: `reference_3b_validation.json`, the supplied 3B checkpoint re-evaluated on our machine (3.0082439556717873, identical to the reference), and `diagnosi_liger.txt`, the output of `tools/diagnosi_liger.py` on the GPU (bf16 test diagnosis).
