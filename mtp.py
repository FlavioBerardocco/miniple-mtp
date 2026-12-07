"""Parameter-free multi-token prediction (MTP) that anneals to next-token training.

Track A experiment (see PROPOSAL_mtp_annealed.md). This is a training-only
auxiliary objective: it adds no head and no parameter, and it never touches
validation, which stays ordinary full-vocabulary next-token cross entropy.

Position t of a row ordinarily learns its next token, x[t+1]. With MTP the
same hidden state and the same tied output projection are also scored against
x[t+2] and x[t+3]:

    loss = CE_1 + w2 * CE_2 + w3 * CE_3

CE_k is the mean cross entropy of the target k tokens ahead over the positions
that have that target inside their own row: the last k-1 positions of each row
are excluded, so no extra corpus token is read. The terms are summed with the
weights below; the sum is not divided by the sum of the weights.

Weights, with s the 0-based optimizer step used by train.py (completed updates
= s + 1) and x = s / total_steps, following the schedule of the modded-nanogpt
record 2025-12-22 (PR #178), "[1, 0.5, 0.25->0] -> [1, 0.5->0] -> [1]":

    x in [0, 1/3):   [1, 0.5, 0.25 * (1 - 3x)]
    x in [1/3, 2/3): [1, 0.5 * (2 - 3x)]
    x in [2/3, 1):   [1]   next-token only, which covers the whole cooldown

Phase boundaries use exact integer tests (3s < total, 3s < 2 total), so no
floating-point rounding can move a boundary. For the 3B recipe (18,310 updates)
the t+3 term is active for s = 0..6,103 and the t+2 term for s = 0..12,206.

Under the sampled softmax (PR #360) the candidate set of a microbatch contains
every next-token target of that microbatch. The target k tokens ahead of a
valid position is the next-token target of a later position of the same row,
so it is always a candidate: the auxiliary terms reuse the same candidate set
and the same label remapping as the next-token term, and the candidate sets
stay identical to the control run.

"anneal-shuffled" is the mechanism ablation: same weights, same cost, but the
valid t+k labels of each offset are permuted across the whole microbatch. The
extra signal (and the unigram statistics of the targets) remain; the alignment
with the future of position t is destroyed.
"""
from __future__ import annotations

from typing import Any, Optional

import torch

MTP_SCHEDULES = ("off", "anneal", "anneal-shuffled")

# Increase if the definition of the objective ever changes, so that a run can
# never be resumed with a different MTP implementation (see check_resume).
MTP_VERSION = 1
MAX_AUX_OFFSET = 3  # largest future offset k (targets t+2 and t+3)


def mtp_weights(step: int, total_steps: int) -> tuple[float, ...]:
    """Auxiliary weights (w2, w3, ...) for a 0-based optimizer step.

    The weight of the ordinary next-token term is always 1 and is not returned.
    An empty tuple means pure next-token training for this step.
    """
    if total_steps <= 0 or not 0 <= step < total_steps:
        raise ValueError(f"step must be in [0, {total_steps}), got {step}")
    if 3 * step < total_steps:
        # First third: t+2 at 0.5, t+3 decays linearly from 0.25 to 0.
        return (0.5, 0.25 * (total_steps - 3 * step) / total_steps)
    if 3 * step < 2 * total_steps:
        # Second third: only t+2, decaying linearly from 0.5 to 0.
        return (0.5 * (2 * total_steps - 3 * step) / total_steps,)
    # Last third: next-token only (same computation as the baseline).
    return ()


def active_steps(offset: int, total_steps: int) -> int:
    """Number of optimizer steps in which the t+offset term is computed."""
    if offset == 2:
        return (2 * total_steps + 2) // 3  # steps s with 3s < 2 total
    if offset == 3:
        return (total_steps + 2) // 3  # steps s with 3s < total
    raise ValueError(f"unsupported offset {offset}")


def aux_target_counts(completed_steps: int, total_steps: int,
                      rows_per_step: int, seq_len: int) -> dict[str, int]:
    """Auxiliary prediction events through `completed_steps` updates, per offset.

    The protocol counts each input position once toward the token budget; the
    extra supervised future targets are reported separately with these counts.
    Every active offset k supervises rows_per_step * (seq_len - k + 1) positions
    per update (micro-batch * grad-accum rows, minus the k-1 tail positions).
    """
    return {
        f"t+{k}": min(completed_steps, active_steps(k, total_steps))
        * rows_per_step * (seq_len - k + 1)
        for k in range(2, MAX_AUX_OFFSET + 1)
    }


def definition(mode: str) -> Optional[dict[str, Any]]:
    """Description stored in every checkpoint's schedule (None when off)."""
    if mode not in MTP_SCHEDULES:
        raise ValueError(f"unknown MTP schedule {mode!r}")
    if mode == "off":
        return None
    return {
        "version": MTP_VERSION,
        "weights": "[1, 0.5, 0.25*(1-3x)] for 3s<total; [1, 0.5*(2-3x)] for 3s<2*total; then [1]",
        "reduction": "CE_1 + sum_k w_k * mean over in-row positions of CE_k (not divided by sum of weights)",
        "max_offset": MAX_AUX_OFFSET,
        "shuffled_future_labels": mode == "anneal-shuffled",
    }


def check_resume(checkpoint_schedule: dict[str, Any], current_schedule: dict[str, Any]) -> None:
    """Refuse to resume or branch a checkpoint with a different MTP objective.

    Checkpoints written before this option existed have no MTP keys and count
    as "off", so a supplied baseline checkpoint cannot silently continue as MTP.
    """
    previous = checkpoint_schedule.get("mtp_schedule", "off")
    current = current_schedule.get("mtp_schedule", "off")
    if previous != current:
        raise ValueError(
            f"Resume MTP schedule mismatch: checkpoint={previous}, current={current}. "
            "Keep --mtp-schedule (MTP_SCHEDULE for scripts/train.sh) unchanged when resuming."
        )
    if checkpoint_schedule.get("mtp_definition") != current_schedule.get("mtp_definition"):
        raise ValueError(
            "Resume MTP definition mismatch: the checkpoint was trained with a different "
            "MTP implementation version."
        )


def shuffle_seed(seed: int, step: int, micro: int, offset: int) -> int:
    """Fixed arithmetic seed for one ablation permutation (no Python hash())."""
    return (((seed * 1_000_003 + step) * 1_009 + micro) * 31 + offset) % (2**63)


def future_labels(
    labels: torch.Tensor,
    n_aux: int,
    *,
    shuffle: bool = False,
    seed: int = 0,
    step: int = 0,
    micro: int = 0,
) -> list[torch.Tensor]:
    """Labels for offsets k = 2 .. n_aux + 1, aligned with hidden[:, :T - k + 1].

    `labels` is the (B, T) next-token label tensor actually used by the loss:
    token ids with the full softmax, or positions inside the candidate set with
    the sampled softmax. labels[:, t] is the target of position t, therefore the
    target k tokens ahead of position t is labels[:, t + k - 1], which exists for
    t = 0 .. T - k. Each returned tensor is a fresh contiguous (B, T - k + 1)
    copy, so the compiled model never receives inputs that alias each other.

    With shuffle=True (ablation) the valid labels of each offset are permuted
    across the whole microbatch with a CPU generator seeded from
    (seed, step, micro, offset): deterministic across resumes, and the global
    RNG streams used by the rest of training are not consumed.
    """
    if labels.dim() != 2:
        raise ValueError("labels must have shape (batch, seq_len)")
    batch, seq_len = labels.shape
    if not 0 <= n_aux <= MAX_AUX_OFFSET - 1 or n_aux >= seq_len:
        raise ValueError(f"unsupported number of auxiliary offsets: {n_aux}")
    out = []
    for offset in range(2, n_aux + 2):
        valid = labels[:, offset - 1:].clone(memory_format=torch.contiguous_format)
        if shuffle:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(shuffle_seed(seed, step, micro, offset))
            perm = torch.randperm(valid.numel(), generator=generator)
            if valid.is_cuda:
                perm = perm.pin_memory()
            perm = perm.to(valid.device, non_blocking=True)
            valid = valid.reshape(-1)[perm].view(batch, seq_len - offset + 1)
        out.append(valid)
    return out
