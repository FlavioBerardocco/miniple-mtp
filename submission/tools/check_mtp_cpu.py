#!/usr/bin/env python3
"""CPU feasibility checks for parameter-free, annealed multi-token prediction (MTP).

Prototype only: this script does NOT modify the MiniPLE repository. It imports the
repository's model.py and sampled_softmax.py and checks, on a tiny float64 model:

  T1  every valid future target (t+2, t+3) lies inside the PR #360 sampled-softmax
      candidate set built from ordinary next-token targets, and its remapped index
      equals the shifted next-token remap;
  T2  the proposed loss (one extra fused linear-CE call per extra target, on the
      valid prefix of each row) equals an explicit reference computed from
      materialised candidate logits: loss and every parameter gradient (float64);
  T3  same as T2 for the full-vocabulary path;
  T4  with weights [1] the proposed function is bit-identical to model(x, y, ...);
  T5  the "shuffled future targets" ablation keeps the multiset of targets (so
      the candidate support still holds), is deterministic, and breaks alignment;
  T6  causality: changing tokens after position t leaves hidden states <= t unchanged;
  T7  the schedule [1, .5, .25->0] -> [1, .5->0] -> [1] at the source's thirds,
      mapped to 18,310 updates, plus auxiliary-target counts for the ledger;
  T8  the default MiniPLE still has 146,496,016 parameters (no parameters added).

Usage: python3 check_mtp_cpu.py /path/to/miniple-challenge
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
sys.path.insert(0, str(ROOT))
import model as M  # noqa: E402
from sampled_softmax import CandidateBuilder  # noqa: E402

TOTAL_STEPS = 18_310
RESULTS: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


# ---------------------------------------------------------------------------
# Proposed pieces (what would be added to the trainer/model after approval)

def mtp_weights(step: int, total_steps: int = TOTAL_STEPS) -> list[float]:
    """modded-nanogpt record 2025-12-22 schedule, same fractions of training."""
    x = step / total_steps
    if x < 1 / 3:
        return [1.0, 0.5, 0.25 * (1 - 3 * x)]
    if x < 2 / 3:
        return [1.0, 0.5 * (1 - (3 * x - 1))]
    return [1.0]


def mtp_loss(model, hidden, targets, weights, sampled_weight=None):
    """Sum_k w_k * mean CE(target t+k | h_t) over the valid prefix of each row.

    hidden: (B, T, d); targets: (B, T) next-token labels (already remapped into
    candidate positions when sampled_weight is given). Target t+k for position t is
    targets[:, t + k - 1]; the last k-1 positions of a row have none and are excluded.
    Returns (total, per-term detached losses).
    """
    b, t, d = hidden.shape
    total = weights[0] * model._linear_ce(
        hidden.reshape(-1, d), targets.reshape(-1), weight=sampled_weight
    )
    terms = [total.detach() / weights[0]]
    for k in range(2, len(weights) + 1):
        w = weights[k - 1]
        if w == 0.0:
            continue
        h_k = hidden[:, : t - (k - 1)].reshape(-1, d)
        y_k = targets[:, k - 1 :].reshape(-1)
        term = model._linear_ce(h_k, y_k, weight=sampled_weight)
        terms.append(term.detach())
        total = total + w * term
    return total, terms


def shuffled_targets(targets: torch.Tensor, k: int, seed: int, step: int, micro: int) -> torch.Tensor:
    """Ablation: permute the valid (t+k) labels across the microbatch, deterministically."""
    b, t = targets.shape
    out = targets.clone()
    valid = out[:, k - 1 :].reshape(-1)
    g = torch.Generator().manual_seed(hash((seed, step, micro, k)) % (2**63))
    perm = torch.randperm(valid.numel(), generator=g)
    out[:, k - 1 :] = valid[perm].reshape(b, t - (k - 1))
    return out


def reference_loss(hidden, out_weight, token_targets, weights, candidates=None):
    """Explicit reference: materialise logits, log-softmax, gather, masked means."""
    b, t, d = hidden.shape
    if candidates is not None:
        w = out_weight.index_select(0, candidates)
        logp = torch.log_softmax(hidden @ w.T, dim=-1)
        cand_sorted = candidates
        pos = torch.searchsorted(cand_sorted, token_targets.contiguous())
        assert torch.equal(cand_sorted[pos], token_targets)
    else:
        logp = torch.log_softmax(hidden @ out_weight.T, dim=-1)
        pos = token_targets
    total = 0.0
    for k, wk in enumerate(weights, start=1):
        if wk == 0.0:
            continue
        n_valid = t - (k - 1)
        lab = pos[:, k - 1 :]                      # label for position p is x_{p+k}
        lp = logp[:, :n_valid].gather(-1, lab.unsqueeze(-1)).squeeze(-1)
        total = total + wk * (-lp.mean())
    return total


# ---------------------------------------------------------------------------

@dataclass
class TinyConfig(M.MiniPLEConfig):
    n_layers: int = 2
    d_model: int = 64
    d_ff: int = 128
    n_heads: int = 2
    n_kv_heads: int = 1
    head_dim: int = 32
    local_window: int = 16
    attention_pattern: str = "GL"
    ple_dim: int = 8
    max_seq_len: int = 128
    loss_backend: str = "auto"


def grads_of(model, loss):
    model.zero_grad(set_to_none=True)
    loss.backward()
    return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def compare_grads(ga, gb):
    worst = 0.0
    for n in ga:
        a, b = ga[n], gb[n]
        denom = max(a.abs().max().item(), b.abs().max().item(), 1e-30)
        worst = max(worst, (a - b).abs().max().item() / denom)
    return worst, set(ga) == set(gb)


def main() -> int:
    torch.manual_seed(1337)
    rng = np.random.default_rng(1337)
    B, T = 3, 96
    vocab = 32_768

    # Real token statistics for the support test: a slice of the frozen validation
    # stream, used only as fixed input structure (no training, no tuning on it).
    val = np.fromfile(ROOT / "baselines/validation/val_l2.bin", dtype=np.uint16)
    tokens_real = torch.from_numpy(val[: B * (T + 1)].astype(np.int64)).view(B, T + 1)
    tokens_rand = torch.from_numpy(rng.integers(0, vocab, size=(B, T + 1))).long()

    # T1: candidate support for future targets
    ok_all = True
    for name, toks in (("random", tokens_rand), ("val-structure", tokens_real)):
        x, y = toks[:, :-1], toks[:, 1:]
        for p in (10_240, 14_336):
            builder = CandidateBuilder(vocab)
            cands, tpos, actual = builder.build(p, y.numpy())
            cands_t = torch.from_numpy(cands)
            tpos_t = torch.from_numpy(tpos).view(B, T)
            for k in (2, 3):
                fut = toks[:, k : T + 1]                      # x_{t+k}, t = 0..T-k
                shifted = tpos_t[:, k - 1 :]
                ok = torch.equal(cands_t[shifted], fut) and bool(
                    np.isin(fut.numpy(), cands).all())
                ok_all &= ok
    record("T1 future targets inside sampled candidate set", ok_all,
           "(k=2,3; P=10,240 and 14,336; random and real token streams)")

    # Tiny float64 model
    model = M.MiniPLE(TinyConfig()).double()
    model.train()
    x, y = tokens_real[:, :-1], tokens_real[:, 1:]
    builder = CandidateBuilder(vocab)
    cands, tpos, _ = builder.build(10_240, y.numpy())
    cands_t = torch.from_numpy(cands)
    tpos_t = torch.from_numpy(tpos).view(B, T)
    weights = [1.0, 0.5, 0.25]

    # The chunked backend deliberately computes CE on float32 logits (model.py,
    # _chunked_linear_cross_entropy: F.linear(h, w).float()), so its agreement with a
    # float64 reference is limited to float32 precision; the float64 path must be exact.
    for backend, tol in (("auto", 1e-12), ("chunked", 1e-6)):
        model.cfg.loss_backend = backend
        # T2: sampled path
        hidden = model._decoder(x)
        sw = model.token_embedding.weight.index_select(0, cands_t)
        fast, _ = mtp_loss(model, hidden, tpos_t, weights, sampled_weight=sw)
        g_fast = grads_of(model, fast)
        hidden = model._decoder(x)
        ref = reference_loss(hidden, model.token_embedding.weight, y, weights, candidates=cands_t)
        g_ref = grads_of(model, ref)
        worst, same = compare_grads(g_fast, g_ref)
        rel = abs(fast.item() - ref.item()) / abs(ref.item())
        record(f"T2 sampled MTP loss/grad == explicit reference [{backend}]",
               rel < tol and worst < 100 * tol and same,
               f"loss rel err {rel:.2e}, worst grad rel err {worst:.2e} (tol {tol:g})")
        # T3: full-vocabulary path
        hidden = model._decoder(x)
        fast_full, _ = mtp_loss(model, hidden, y, weights)
        g_fast = grads_of(model, fast_full)
        hidden = model._decoder(x)
        ref_full = reference_loss(hidden, model.token_embedding.weight, y, weights)
        g_ref = grads_of(model, ref_full)
        worst, same = compare_grads(g_fast, g_ref)
        rel = abs(fast_full.item() - ref_full.item()) / abs(ref_full.item())
        record(f"T3 full-vocab MTP loss/grad == explicit reference [{backend}]",
               rel < tol and worst < 100 * tol and same,
               f"loss rel err {rel:.2e}, worst grad rel err {worst:.2e} (tol {tol:g})")
    model.cfg.loss_backend = "auto"

    # T4: MTP off is bit-identical to the existing forward
    with torch.no_grad():
        base = model(x, y, sampled_candidates=cands_t, sampled_targets=tpos_t)
        hidden = model._decoder(x)
        sw = model.token_embedding.weight.index_select(0, cands_t)
        off, _ = mtp_loss(model, hidden, tpos_t, [1.0], sampled_weight=sw)
        base_full = model(x, y)
        off_full, _ = mtp_loss(model, model._decoder(x), y, [1.0])
    record("T4 weights [1] reproduce model(x, y) bit for bit",
           torch.equal(base, off) and torch.equal(base_full, off_full),
           f"(sampled {base.item():.12f} vs {off.item():.12f})")

    # T5: shuffled-target ablation
    ok = True
    for k in (2, 3):
        a = shuffled_targets(tpos_t, k, 1337, 42, 1)
        b = shuffled_targets(tpos_t, k, 1337, 42, 1)
        c = shuffled_targets(tpos_t, k, 1337, 43, 1)
        same_multiset = torch.equal(a[:, k - 1:].flatten().sort().values,
                                    tpos_t[:, k - 1:].flatten().sort().values)
        prefix_untouched = torch.equal(a[:, : k - 1], tpos_t[:, : k - 1])
        moved = (a[:, k - 1:] != tpos_t[:, k - 1:]).float().mean().item()
        ok &= same_multiset and prefix_untouched and torch.equal(a, b) and not torch.equal(a, c) and moved > 0.9
    record("T5 shuffled ablation: same multiset, deterministic, alignment broken", ok)

    # T6: causality
    with torch.no_grad():
        h1 = model._decoder(x)
        x2 = x.clone()
        cut = T // 2
        x2[:, cut + 1:] = torch.from_numpy(rng.integers(0, vocab, size=(B, T - cut - 1))).long()
        h2 = model._decoder(x2)
    record("T6 changing future tokens leaves earlier hidden states unchanged",
           torch.equal(h1[:, : cut + 1], h2[:, : cut + 1]) and not torch.equal(h1, h2))

    # T7: schedule and auxiliary-target accounting for the real run
    micro, accum, seq = 20, 4, 2048
    k2_steps = sum(1 for s in range(TOTAL_STEPS) if len(mtp_weights(s)) >= 2 and mtp_weights(s)[1] > 0)
    k3_steps = sum(1 for s in range(TOTAL_STEPS) if len(mtp_weights(s)) >= 3 and mtp_weights(s)[2] > 0)
    aux_k2 = k2_steps * micro * accum * (seq - 1)
    aux_k3 = k3_steps * micro * accum * (seq - 2)
    last_mtp = max(s for s in range(TOTAL_STEPS) if len(mtp_weights(s)) > 1)
    sched_ok = (mtp_weights(0) == [1.0, 0.5, 0.25] and len(mtp_weights(12_207)) == 1
                and last_mtp < 12_817)
    record("T7 schedule ends before the full-softmax cooldown (update 12,817)", sched_ok,
           f"last MTP update {last_mtp}; t+3 active on {k3_steps} updates, t+2 on {k2_steps}; "
           f"aux targets t+2={aux_k2:,}, t+3={aux_k3:,}")
    for s in (0, 3_000, 6_103, 6_104, 9_155, 12_206, 12_207, 18_309):
        print(f"      update {s:>6}: weights {[round(w, 4) for w in mtp_weights(s)]}")

    # T8: parameter count unchanged
    full = M.MiniPLE()
    n = full.num_parameters()
    record("T8 default MiniPLE parameters unchanged", n == 146_496_016, f"({n:,})")

    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
