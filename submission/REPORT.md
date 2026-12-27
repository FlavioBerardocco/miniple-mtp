# Annealed parameter-free multi-token prediction for MiniPLE (Track A)

This is the course report template (`templates/REPORT.md`) filled for our experiment. The 2-page paper version is [`report/MiniPLE_TrackA_report.pdf`](report/MiniPLE_TrackA_report.pdf). Every number below is recomputed from the raw logs in [`runs/`](runs/) by [`analysis/analyze.py`](analysis/analyze.py) (output: [`analysis/summary.json`](analysis/summary.json)).

## Question and claim

- **Track:** A, lower frozen validation loss at the same token budget. **Starting condition:** random initialization (no pretrained weights), seed 1337, exactly 2,999,910,400 training tokens.
- **Hypothesis:** adding the targets t+2 and t+3 to the training loss, scored with the *same* next-token logits (no new parameters) and with weights that decay to zero by two thirds of training, lowers MiniPLE's final full-vocabulary next-token CE, *because* the model learns from the true near-future tokens.
- **Decision rule, fixed before any R1 result:** with ε = |CE(R0′) − 3.0082|, the hypothesis is *supported* if CE(R1) < CE(R0′) − ε and CE(R1) < CE(R2) − ε, *refuted* if CE(R1) ≥ CE(R0′), *inconclusive* otherwise (R1 candidate, R0′ unchanged control trained by us on the same machine, R2 ablation with shuffled future targets).
- **Result:** R1 reaches **3.000474**, against 3.010126 for R0′ (−0.0097, 5.1 ε with ε = 0.0019) and 3.018203 for R2 (−0.0177). The rule returns **supported**, as a **single-seed, development-set** result. The primary target (3.0082439556717873) **is met**: R1 is 0.0078 below it. Zero-shot benchmark accuracy shows no measurable change.

## Method

**Change.** For optimizer steps s < 12,207 the training loss becomes

```
L = CE_1 + w2(s) * CE_2 + w3(s) * CE_3
```

where `CE_k` is the mean cross entropy of predicting token t+k from the hidden state and tied output projection that predict t+1, over the positions whose t+k target lies in the same row (the last k−1 positions of each row are excluded, so no extra corpus token is read). With x = s / 18,310: w2 = 0.5 and w3 = 0.25 (1 − 3x) while 3s < 18,310 (steps 0–6,103); then w2 = 0.5 (2 − 3x) while 3s < 36,620 (steps 6,104–12,206); then next-token only, which covers the whole cooldown. It is a weighted sum, not divided by the sum of the weights, as in the source. The recipe (weights and switch-off points as fractions of training) is copied from the modded-nanogpt multi-token-prediction record of 22 Dec 2025 ([PR #178](https://github.com/KellerJordan/modded-nanogpt/pull/178), files at commit [`4ea6b93`](https://github.com/KellerJordan/modded-nanogpt/tree/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_1_short/2025-12-22_MultiTokenPrediction)), where removing it cost 0.0066 validation loss on a 124M GPT-2. It was untested with a sampled softmax, Per-Layer Embeddings or 3B tokens.

**Why it might work, and why annealed.** MTP densifies the training signal ([DeepSeek-V3, §2.2](https://arxiv.org/abs/2412.19437v2)), but a constant MTP loss hurts small models: at 167M parameters next-token perplexity is 15.98 with MTP and 15.23 without it ([Teoh, arXiv:2610.38331v1](https://arxiv.org/abs/2610.38331v1), Table 3), and curricula that end in next-token training give mixed results ([Aynetdinov & Akbik, ACL 2025](https://aclanthology.org/2025.acl-long.1243)). Switching MTP off leaves the last third of training, including the whole cooldown, to the evaluated objective.

**Implementation** (one commit on top of the course code, documented in [`docs/MTP.md`](../docs/MTP.md)): `mtp.py` (schedule, future labels, shuffled ablation, auxiliary counts, resume check), `model.py` (`forward(..., mtp_labels=...)` returns the unweighted terms), `train.py` (`--mtp-schedule {off,anneal,anneal-shuffled}`, weights applied outside the compiled graph, separate logging, schedule stored in checkpoints and checked on resume, `--stop-after-steps` for pilots), `scripts/train.sh` (`MTP_SCHEDULE`, `STOP_AFTER_STEPS`), `loss_plots.py` (MTP panel), `tests/test_mtp.py` (28 tests). With `--mtp-schedule off` (the default) training is bitwise identical to the original code.

**Baseline and controlled variables.** Architecture, parameter count, data and order, mixture, optimizer, learning-rate schedule, batch geometry, sampled-softmax candidates, seed and validation are unchanged. Sampled-softmax candidates depend only on the t+1 targets, so they are identical to the control's; every valid t+2/t+3 target is the t+1 target of a later position in the same row, hence already a candidate (checked in `tests/test_mtp.py` on real validation tokens). The validation path never sees MTP.

**Parameter inventory.** 146,496,016 total = trainable = active = deployed parameters; 0 auxiliary (no heads, no tables). Inference cost is unchanged.

**Lineage.** Course source `spindro/miniple-challenge@99aa2da1d91f8873be886a2662cdc4d8d21f2547` plus our commit. Data: the course's prepared 3B corpus (release `data-3b-v1`), installed with `scripts/download_data.py`; all six lines of `baselines/3b/data.sha256` verified OK; every run's `start` event has data fingerprint `4a82930e…`, identical to the supplied baseline. Frozen tokenizer (`78025606…`) and validation (`cd9b0e5c…`) hashes are checked by the evaluator in every `validation.json`. The supplied control was trained with source `ab78ea3`, whose training code differs from `99aa2da` only in comments.

**Token accounting.** 2,999,910,400 input tokens (18,310 updates × 163,840) counted once. Auxiliary prediction events are logged separately: t+2 1,999,018,320 (12,207 steps × 80 rows × 2,047 positions) and t+3 999,102,720 (6,104 × 80 × 2,046). R0′ additionally replayed 91,750,400 tokens after an interruption (below).

**Schedule** (unchanged): Muon + AdamW, 62 warmup updates, stable LR to update 12,817, data mix from update 9,155, linear cooldown to zero at 18,310; sampled softmax (modded-nanogpt [PR #360](https://github.com/KellerJordan/modded-nanogpt/pull/360) schedule) with 10,240 candidates to update 10,437, 14,336 to 12,817, then the full vocabulary.

**Evaluation protocol** (unchanged): `scripts/evaluate_loss.py --batch-size 20`, BF16, full vocabulary, 128 × 2048 = 262,144 frozen validation targets, validation every 250 updates (40,960,000 tokens) plus the final step; zero-shot benchmarks with `scripts/evaluate.py --batch-size 8` without `--limit`.

## Reproduction

**Environment used:** 1× NVIDIA RTX 3090 24 GB rented on-demand on Vast.ai; Ubuntu 24.04, Python 3.12.16, NVIDIA driver 580; `scripts/install.sh` pins torch 2.8.0+cu128, flash-attn 2.8.3.post1 and liger-kernel 0.8.4 (backends recorded in every `validation.json`: `flash`, `liger`, torch `2.8.0+cu128`). `torch.compile(mode="max-autotune-no-cudagraphs")`, launcher thread defaults.

```bash
git clone <this repository> miniple-challenge && cd miniple-challenge
python3 scripts/check_starter.py                      # PASS: 19 Python files
python3 scripts/verify_artifacts.py --checkpoints none
bash scripts/install.sh && source .venv/bin/activate
python -m unittest discover -s tests -v              # on CUDA the 3 LigerGpuTests also run
python scripts/download_data.py
python train.py --data-dir data/ultrafineweb_3b --validate-data-only
(cd data/ultrafineweb_3b && sha256sum --check ../../baselines/3b/data.sha256)

# Pilots (500 updates of the full schedule, then stop)
GPU_ID=0 OUT_DIR=runs/p0_off_500 MTP_SCHEDULE=off STOP_AFTER_STEPS=500 bash scripts/train.sh
GPU_ID=0 OUT_DIR=runs/p_mtp_500 MTP_SCHEDULE=anneal STOP_AFTER_STEPS=500 bash scripts/train.sh
# Full runs
GPU_ID=0 OUT_DIR=runs/r1_mtp_anneal MTP_SCHEDULE=anneal bash scripts/train.sh
GPU_ID=0 OUT_DIR=runs/r0b_control_off MTP_SCHEDULE=off bash scripts/train.sh
GPU_ID=0 OUT_DIR=runs/r2_mtp_shuffled MTP_SCHEDULE=anneal-shuffled bash scripts/train.sh
# Resume after an interruption (used once, for R0'); the MTP schedule must match
GPU_ID=0 OUT_DIR=runs/r0b_control_off MTP_SCHEDULE=off bash scripts/train.sh --resume runs/r0b_control_off/latest.pt

# Evaluation of each full run
RUN=runs/r1_mtp_anneal
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate_loss.py --checkpoint $RUN/final_l3_mix.pt --data-dir baselines/validation --batch-size 20 --out $RUN/validation.json
python -m pip install -r requirements-eval.txt
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate.py --checkpoint $RUN/final_l3_mix.pt --data-dir baselines/validation --batch-size 8 --out $RUN/evaluation.json
sha256sum $RUN/final_l3_mix.pt > $RUN/final_l3_mix.sha256

# Numbers and figures from the raw logs (CPU only)
python3 -I submission/analysis/analyze.py submission/runs baselines/3b /tmp/summary.json
python3 -I submission/analysis/make_figures.py /tmp/summary.json /tmp/figures submission/runs
python submission/analysis/plot_training_curves.py submission/runs /tmp/figures
```

**Correctness checks and their outputs.**
- CPU, on this repository's code: `check_starter.py` PASS (19 Python files); `verify_artifacts.py --checkpoints none` PASS; 72 unit tests OK with 4 skipped (the 3 CUDA/Liger tests and the optional compile test); the compile test run separately (`MINIPLE_COMPILE_TEST=1`) OK. The 28 MTP tests cover schedule boundaries and counts, t+k label alignment, candidate support on real validation tokens, loss and all gradients against an explicit log-softmax reference (relative error ~1e-15 with the `torch` backend), gradient accumulation, causality, validation without MTP, the parameter count, the launcher, a tiny end-to-end run, stop/resume bitwise equal to an uninterrupted run, and `off` bitwise equal to the unmodified trainer at `99aa2da` (read from the git history).
- GPU, on the rented 3090 before the pilots: 72 tests, **1 failure**, 1 skipped (optional compile). `LigerGpuTests.test_liger_sampled_softmax_bf16` fails on one parameter only (`blocks.1.attn.sink_logits`, error 2.45e-7 against a tolerance of 1.63e-7, gradient norm ~5e-6); the two fp32 Liger tests pass. [`tools/diagnosi_liger.py`](tools/diagnosi_liger.py) (output [`runs/diagnosi_liger.txt`](runs/diagnosi_liger.txt)) shows that in fp32 Liger and the chunked reference, with and without MTP, match a float64 reference within 8e-6, and that in bf16 the unmodified course path has errors of the same size. We concluded the tolerance is too tight for that tiny gradient and left the test unchanged.
- The supplied checkpoint re-evaluated on our machine gives exactly 3.0082439556717873 ([`runs/reference_3b_validation.json`](runs/reference_3b_validation.json)), and for R0′, R1 and R2 the trainer's own final evaluation equals the frozen evaluator's value.

## Results

| Configuration | Total / trainable params | Consumed tokens | Fixed CE | Target reached? | Time to target | GPU-hours | Peak VRAM |
|---|---:|---:|---:|---|---:|---:|---:|
| Control (supplied baseline, not our run) | 146,496,016 / 146,496,016 | 2,999,910,400 | 3.008244 | reference | n/a | 10.58 (supplied hardware) | 19.25 GiB |
| Control R0′ (our machine) | 146,496,016 / 146,496,016 | 2,999,910,400 (+91,750,400 replayed) | 3.010126 | no (+0.0019) | n/a | 10.59 | 19.24 GiB |
| **Candidate R1 (annealed MTP)** | 146,496,016 / 146,496,016 | 2,999,910,400 (+ auxiliary events, logged apart) | **3.000474** | **yes (−0.0078)** | n/a | 10.94 | 19.30 GiB |
| Ablation R2 (shuffled t+2/t+3) | 146,496,016 / 146,496,016 | 2,999,910,400 (+ auxiliary events, logged apart) | 3.018203 | no (+0.0100) | n/a | 10.86 | 19.30 GiB |

Fixed CE: `scripts/evaluate_loss.py`, batch 20, BF16, development set, seed 1337 (full values in each `validation.json`: R0′ 3.0101258978247643, R1 3.0004735440015793, R2 3.0182027369737625). Time to target is not a Track A metric. Peak VRAM is the maximum `torch.cuda.max_memory_allocated` logged during training. R1 first goes below the target at the scheduled evaluation of update 18,000 (3.00502); the preceding evaluation, at update 17,750, is above it, and Track A scores the exact-budget checkpoint at update 18,310.

**Pilots** (500 updates, not scored): P0 unchanged code, CE@500 4.41040 vs 4.40697 for the supplied baseline (+0.00344, outside our pre-registered ±0.003); P with MTP, CE@500 4.75545, functional check passed.

**Zero-shot benchmarks** (accuracy %, `acc` / `acc_norm`; the course metric is marked with *):

| Run | HellaSwag | PIQA | ARC-Easy | ARC-Challenge |
|---|---|---|---|---|
| Supplied | 29.47 / 32.60* | 64.85* / 62.84 | 54.63* / 47.60 | 21.42 / 26.37* |
| R0′ | 29.72 / 33.13* | 64.47* / 62.30 | 54.17* / 48.11 | 23.29 / 24.91* |
| R1 | 29.66 / 33.62* | 63.71* / 63.00 | 53.83* / 48.19 | 21.50 / 25.00* |
| R2 | 29.63 / 32.99* | 63.60* / 62.35 | 52.15* / 44.44 | 22.87 / 25.00* |

One standard error is about 0.5 (HellaSwag), 1.1 (PIQA), 1.0 (ARC-Easy) and 1.25 (ARC-Challenge) points. Full outputs: `runs/*/evaluation.json` (zero-shot, `limit: null`, dataset revisions recorded).

**Plots:** [`figures/val_ce_full.png`](figures/val_ce_full.png) (validation CE vs consumed tokens for all four models, MTP phases shaded, cooldown and target marked), [`figures/fig_val_ce.pdf`](figures/fig_val_ce.pdf) (paper figure, with the gap to the control), [`figures/delta_ce_full.png`](figures/delta_ce_full.png) (R1 and R2 minus R0′), [`figures/mtp_aux_terms.png`](figures/mtp_aux_terms.png) (auxiliary training terms), and `figures/training_<run>.png` (training CE split by candidate count, validation CE, data-mix and cooldown boundaries, MTP terms). Underlying data: `analysis/summary.json` and the raw `metrics.jsonl`.

## Interpretation

- **What the ablation establishes.** While MTP is on, the shared logits must also cover t+2 and t+3, and R1 trails R0′ by up to 0.40 nats (update 1,000; +0.31 at 6,000, +0.12 at 10,000, +0.009 at 12,000). It passes R0′ at the first evaluation after MTP ends (update 12,250: −0.0024) and the gap widens through the cooldown (−0.0050 at 12,750, −0.0079 at 15,000, −0.0097 final). R2 has the same weights, candidates and cost, but its auxiliary training CE (sampled softmax) stays at 7.9–8.4 nats up to update 6,100 while R1's t+2 term falls to about 5.5, and R2 ends 0.0081 *above* the control. The gain therefore needs the true future tokens: extra gradient signal or a regularization effect alone makes the model worse.
- **Alternative explanations.** Data, batch size, precision, evaluator and schedule are identical across R0′, R1 and R2, which ran on the same machine and software. P0 missed our parity tolerance (+0.00344 at update 500) although the evaluator reproduced the supplied checkpoint exactly; in hindsight the tolerance was too tight (P0 and R0′ themselves differ by 0.0045 at update 500), and the verdict uses R0′, not the supplied baseline. R0′ was interrupted and resumed; the resume restores weights, optimizer, data position and RNG states, but GPU kernels are not bitwise deterministic.
- **Effect size vs variability.** The effect is 5.1 ε, but ε measures same-seed reproduction (environment and kernel non-determinism), not seed-to-seed variance, so the result is preliminary.
- **Failures and negative results.** The shuffled ablation is a clear negative: auxiliary loss without real future information hurts (+0.0081). Benchmarks did not improve: every R1 − R0′ difference is within 1.5 standard errors (largest: ARC-Challenge `acc` −1.79 points), so we report no measurable change. MTP costs throughput while it is on: −10.8% tokens/s with t+2 and t+3 (76,125 vs 85,326), −5.8% with t+2 only, no cost afterwards. From these medians the extra cost is about 0.6 GPU-hours (0.39 in the first third, 0.20 in the second); R1 took 10.94 h against 10.29 h for R0′ without its replayed updates. Gradient clipping fired more often early in R1 (updates 1, 10, 20, 30, 40 and 1,820 vs 1 and 10 for the control).

## Cost and limitations

- **Compute:** 33.05 GPU-hours of training across all attempts: P0 0.34, P 0.32, R1 10.94, R0′ 10.59 (0.30 of them replayed after the interruption), R2 10.86. Setup, tests and evaluation are extra and were not metered (about 3.5 minutes per checkpoint evaluation from file timestamps). No preprocessing (the prepared corpus was downloaded), no teacher, no inherited pretraining.
- **Interruptions:** R0′ stopped at update 6,560 (accidental Ctrl-C) and resumed from update 6,000: 560 updates, 91,750,400 tokens and 0.30 GPU-hours replayed, both log segments preserved and reconciled before plotting.
- **Deviations from the plan:** the parity pilot missed its tolerance, so our own control R0′ became mandatory; the ablation R2 was decided only after R1 and R0′ were known (its planned condition held); one bf16 GPU unit test fails as explained above; the 1 − √x cooldown we prepared was excluded before any GPU run.
- **Scope:** one seed, development set only (no hidden test set was provided); the switch-off points were copied, not tuned; the compile cache was not controlled (every run after P0 reused the instance's TorchInductor/Triton caches), so we make no speed claims; the pip-freeze files, the full `nvidia-smi` output and the GPU UUID were recorded on the instance but not preserved.
- **Next experiment:** repeat R0′ and R1 with seeds 1338 and 1339 (about 43 GPU-hours) to measure seed variance, the largest open uncertainty.

## Artifact index and references

- **Code:** this repository; the change is commit `4662be5fd9cf6f0848f2ad52a4e940c2e284f09b` ("Add parameter-free annealed MTP option (--mtp-schedule)") on top of `99aa2da`; `git diff 99aa2da 4662be5` reproduces `mtp_schedule.patch` (SHA256 `32c605a5ec0408342b7f78f2cd42192933ba1e82441c18bd32074fa536ed9460`), the patch applied on the GPU machine as commit `f6cbbf9e3a32d82f91bb9e2e48b15efd00d16d3c`.
- **Raw logs and evaluations:** `runs/<run>/metrics.jsonl`, `train.log`, `status`, `prepare.log`, `validation.json`, `evaluation.json`, `final_l3_mix.sha256` for P0, P, R0′, R1, R2; `runs/reference_3b_validation.json`; `runs/diagnosi_liger.txt`; hashes in `runs/SHA256SUMS`.
- **Configuration and manifests:** each run's `start` event in `metrics.jsonl` (all arguments, schedule, MTP definition, data fingerprint); `baselines/3b/data.sha256`, `baselines/validation/manifest.json`.
- **Result metadata and ledger:** [`result.json`](result.json) (R1), [`LEDGER.md`](LEDGER.md); pre-registered proposal in [`proposal/`](proposal/).
- **Checkpoints** (1.4 GB each, kept out of Git as the course asks; loaded by `scripts/evaluate_loss.py`, `scripts/evaluate.py` and `scripts/generate.py` with `--checkpoint`): R1 `e762fe5887a7aa844dc0226d26adb948e56e8e37c6125d4ec51b620733a59f77`, R0′ `fbbaebfabdef4e3ff07d6266c9aeaeee362d569a2d4cce4848695be6fc7bacdd`, R2 `e9e5fd3bd8b4f5c914c71f1f13197c544d0e8483d26d9a244956e66e105802e4`; supplied baseline `c548e59d86edd069cdfb2e1a7d30740590106d27a99b0970d33f93fef440905a`. Only load `.pt` files from a trusted source: they are pickled training checkpoints.
- **Sources:** MiniPLE challenge, [`spindro/miniple-challenge`](https://github.com/spindro/miniple-challenge) @ `99aa2da`; modded-nanogpt MTP record @ [`4ea6b93`](https://github.com/KellerJordan/modded-nanogpt/tree/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_1_short/2025-12-22_MultiTokenPrediction) and [PR #178](https://github.com/KellerJordan/modded-nanogpt/pull/178); sampled softmax [PR #360](https://github.com/KellerJordan/modded-nanogpt/pull/360); Teoh, *Multi-Token Prediction Done Right*, [arXiv:2610.38331v1](https://arxiv.org/abs/2610.38331v1); DeepSeek-AI, *DeepSeek-V3 Technical Report*, [arXiv:2412.19437v2](https://arxiv.org/abs/2412.19437v2); Aynetdinov & Akbik, ACL 2025, [2025.acl-long.1243](https://aclanthology.org/2025.acl-long.1243); Liger Kernel 0.8.4; FlashAttention 2.8.3; EleutherAI lm-evaluation-harness at the commit pinned in `requirements-eval.txt`. The full bibliography is in [`report/latex/main.bib`](report/latex/main.bib).
