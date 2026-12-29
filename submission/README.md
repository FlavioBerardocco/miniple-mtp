# Track A submission: annealed parameter-free multi-token prediction

MiniPLE challenge, Track A (lower frozen validation loss at the same token budget, from random initialization). Team "I Flavi + 1": Flavio Berardocco, Flavia Celani, Flavio Corlito, Carolina Faramondi (Sapienza University of Rome).

**Result.** Adding the targets t+2 and t+3 to the training loss, scored with the same next-token logits (no new parameters) and switched off by two thirds of training, gives a frozen validation CE of **3.000474**, against 3.010126 for an unchanged control trained on the same GPU and 3.018203 for an ablation with shuffled future targets. The course target 3.0082439556717873 is met, and our pre-registered rule rates the hypothesis **supported**, as a single-seed, development-set result.

| Run | What it is | Frozen CE | GPU-hours |
|---|---|---:|---:|
| Supplied baseline | course control (not our run) | 3.008244 | — |
| R0′ `runs/r0b_control_off` | unchanged code, same machine as R1 | 3.010126 | 10.59 |
| **R1 `runs/r1_mtp_anneal`** | **annealed MTP (our model)** | **3.000474** | 10.94 |
| R2 `runs/r2_mtp_shuffled` | ablation: same weights, shuffled t+2/t+3 labels | 3.018203 | 10.86 |
| P0 / P | 500-update pilots (parity, MTP functional check) | not scored | 0.34 / 0.32 |

## Where the code is

The repository root is the course repository [`spindro/miniple-challenge`](https://github.com/spindro/miniple-challenge) at commit `99aa2da1d91f8873be886a2662cdc4d8d21f2547`, with its full Git history, plus one commit that applies our change directly to the source files:

| File | Change |
|---|---|
| `mtp.py` (new) | schedule weights, future labels, shuffled ablation, auxiliary-target counts, resume check |
| `model.py` | `forward(..., mtp_labels=...)` returns the unweighted CE terms; no new parameters |
| `train.py` | `--mtp-schedule {off,anneal,anneal-shuffled}` (default `off`) and `--stop-after-steps N`; logging, checkpoint metadata, resume checks |
| `scripts/train.sh` | `MTP_SCHEDULE` and `STOP_AFTER_STEPS` environment variables |
| `loss_plots.py` | third panel with the MTP training terms |
| `docs/MTP.md` (new) | documentation of the option |
| `tests/test_mtp.py` (new) | 28 correctness tests |

That commit is `4662be5fd9cf6f0848f2ad52a4e940c2e284f09b` ("Add parameter-free annealed MTP option (--mtp-schedule)"): `git show 4662be5` shows the whole change, and `git diff 99aa2da 4662be5` is byte-identical to the patch used for every GPU run (SHA256 `32c605a5ec0408342b7f78f2cd42192933ba1e82441c18bd32074fa536ed9460`). With `--mtp-schedule off` training is bitwise identical to the course code (tested). The only other change outside this folder is the note at the top of the root `README.md`.

## What is in this folder

| Path | Content |
|---|---|
| [`REPORT.md`](REPORT.md) | report in the course template: question, method, reproduction commands, results, ablation, interpretation, cost, limitations, artifact index |
| [`report/`](report/) | 2-page paper (PDF) and its LaTeX source |
| [`LEDGER.md`](LEDGER.md) | experiment ledger: every attempt, including the failed parity pilot, the bf16 test failure and the interruption |
| [`result.json`](result.json) | course result metadata (`templates/result.json`) for R1 |
| [`proposal/`](proposal/) | the proposal written before the runs (Italian), full and short versions |
| [`runs/`](runs/) | raw evidence copied unchanged from the GPU machine: `metrics.jsonl`, `train.log`, `status`, `validation.json`, `evaluation.json`, checkpoint SHA256 of every run |
| [`analysis/`](analysis/) | scripts that recompute every number and figure from `runs/`, and their output `summary.json` |
| [`figures/`](figures/) | validation CE vs tokens, gap to the control, auxiliary terms, training curves per run |
| [`tools/`](tools/) | helper scripts used during the experiment (run summary, GPU gradient diagnosis, early CPU feasibility checks) |

Checkpoints (`final_l3_mix.pt`, 1.4 GB each) are not in Git; their SHA256 are in `runs/<run>/final_l3_mix.sha256` and in [`REPORT.md`](REPORT.md).

## Quick check, CPU only

```bash
python3 scripts/check_starter.py                      # PASS: 19 Python files, ...
python3 scripts/verify_artifacts.py --checkpoints none
python -m unittest discover -s tests                  # 72 tests, OK (4 skipped without CUDA)
python3 -I submission/analysis/analyze.py submission/runs baselines/3b /tmp/summary.json
```

The last command recomputes the decision rule (`"verdict": "supported"`) and every number in the report from the raw logs.
