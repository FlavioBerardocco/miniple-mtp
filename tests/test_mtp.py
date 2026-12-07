"""CPU checks for the training-only, parameter-free annealed MTP (--mtp-schedule).

Run from the repository root:

    python -m unittest tests.test_mtp -v

Every class runs on a laptop CPU except LigerGpuTests, which runs only where
CUDA and Liger Kernel are installed (the course RTX 3090 environment).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import model as M
import mtp
import train
from sampled_softmax import CandidateBuilder

TOTAL_3B = 18_310  # optimizer updates of the 3B recipe
BASE_COMMIT = "99aa2da1d91f8873be886a2662cdc4d8d21f2547"  # course source the patch applies to


@dataclass
class TinyConfig(M.MiniPLEConfig):
    """Two-layer MiniPLE with the real vocabulary, for fast CPU checks."""
    n_layers: int = 2
    d_model: int = 64
    d_ff: int = 128
    n_heads: int = 2
    n_kv_heads: int = 1
    head_dim: int = 32
    local_window: int = 16
    attention_pattern: str = "GL"
    ple_dim: int = 8
    max_seq_len: int = 64
    attn_backend: str = "sdpa"


def packed_batch(batch=3, seq_len=24, seed=0, high=32768):
    """(x, y) built exactly like MemmapTokenLoader: one contiguous stream chunk."""
    rng = np.random.default_rng(seed)
    chunk = torch.from_numpy(rng.integers(0, high, size=batch * seq_len + 1, dtype=np.int64))
    return chunk[:-1].view(batch, seq_len), chunk[1:].view(batch, seq_len), chunk


def tiny_model(loss_backend="auto", dtype=torch.float64, seed=0):
    torch.manual_seed(seed)
    model = M.MiniPLE(TinyConfig(loss_backend=loss_backend)).to(dtype)
    # Residual projections start at zero; perturb them so gradients reach every layer.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.02 * torch.randn_like(parameter))
    return model


def cpu_backends():
    """(backend, rtol): 'chunked' computes CE from float32 logits by design."""
    backends = [("chunked", 1e-5)]
    if M.MiniPLE._torch_memory_efficient_ce_available():
        backends.insert(0, ("torch", 1e-9))
    return backends


def combine(terms, weights):
    objective = terms[0]
    for weight, term in zip(weights, terms[1:]):
        objective = objective + weight * term
    return objective


def reference_terms(model, x, y, n_aux, candidates=None):
    """Explicit logits -> log_softmax -> gather -> mean over in-row positions."""
    hidden = model._decoder(x)
    weight = model.token_embedding.weight
    labels = y
    if candidates is not None:
        weight = weight.index_select(0, candidates)
        labels = torch.searchsorted(candidates, y.contiguous())
        assert torch.equal(candidates[labels], y)
    logp = torch.log_softmax(hidden @ weight.T, dim=-1)
    seq_len = x.size(1)
    terms = []
    for offset in range(1, n_aux + 2):
        n_valid = seq_len - offset + 1
        target = labels[:, offset - 1:]  # target `offset` tokens ahead of positions 0..n_valid-1
        picked = logp[:, :n_valid].gather(-1, target.unsqueeze(-1)).squeeze(-1)
        terms.append(-picked.mean())
    return terms


def gradients(model):
    return {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}


class ScheduleTests(unittest.TestCase):
    def test_phase_boundaries_of_the_3b_schedule(self):
        self.assertEqual(mtp.mtp_weights(0, TOTAL_3B), (0.5, 0.25))
        last_t3 = mtp.mtp_weights(6_103, TOTAL_3B)
        self.assertEqual(len(last_t3), 2)
        self.assertGreater(last_t3[1], 0.0)
        self.assertEqual(len(mtp.mtp_weights(6_104, TOTAL_3B)), 1)
        self.assertGreater(mtp.mtp_weights(12_206, TOTAL_3B)[0], 0.0)
        self.assertEqual(mtp.mtp_weights(12_207, TOTAL_3B), ())
        self.assertEqual(mtp.mtp_weights(TOTAL_3B - 1, TOTAL_3B), ())
        self.assertEqual(mtp.active_steps(3, TOTAL_3B), 6_104)
        self.assertEqual(mtp.active_steps(2, TOTAL_3B), 12_207)

    def test_weights_quoted_in_the_proposal(self):
        self.assertAlmostEqual(mtp.mtp_weights(3_000, TOTAL_3B)[1], 0.25 * 9_310 / TOTAL_3B, places=15)
        self.assertEqual(mtp.mtp_weights(9_155, TOTAL_3B), (0.25,))

    def test_weights_are_nonnegative_and_never_increase(self):
        previous = (0.5, 0.25)
        for step in range(TOTAL_3B):
            weights = mtp.mtp_weights(step, TOTAL_3B)
            padded = weights + (0.0,) * (2 - len(weights))
            self.assertTrue(all(w >= 0.0 for w in padded), step)
            self.assertTrue(all(now <= before for now, before in zip(padded, previous)), step)
            previous = padded

    def test_out_of_range_step_is_rejected(self):
        for step in (-1, TOTAL_3B):
            with self.assertRaises(ValueError):
                mtp.mtp_weights(step, TOTAL_3B)

    def test_auxiliary_target_counts_match_the_proposal(self):
        counts = mtp.aux_target_counts(TOTAL_3B, TOTAL_3B, rows_per_step=20 * 4, seq_len=2048)
        self.assertEqual(counts, {"t+2": 1_999_018_320, "t+3": 999_102_720})

    def test_counts_agree_with_the_per_step_weights(self):
        total, rows, seq_len = 50, 3, 16
        for completed in (0, 1, 16, 17, 33, 34, 50):
            expected = {"t+2": 0, "t+3": 0}
            for step in range(completed):
                for offset in range(2, 2 + len(mtp.mtp_weights(step, total))):
                    expected[f"t+{offset}"] += rows * (seq_len - offset + 1)
            self.assertEqual(mtp.aux_target_counts(completed, total, rows, seq_len), expected)

    def test_resume_check(self):
        off = {"mtp_schedule": "off", "mtp_definition": mtp.definition("off")}
        anneal = {"mtp_schedule": "anneal", "mtp_definition": mtp.definition("anneal")}
        shuffled = {"mtp_schedule": "anneal-shuffled", "mtp_definition": mtp.definition("anneal-shuffled")}
        mtp.check_resume({}, off)  # checkpoints from before this option count as off
        mtp.check_resume(dict(anneal), anneal)
        for checkpoint, current in (({}, anneal), (off, anneal), (anneal, off), (anneal, shuffled)):
            with self.assertRaisesRegex(ValueError, "MTP schedule mismatch"):
                mtp.check_resume(checkpoint, current)
        changed = dict(anneal, mtp_definition=dict(anneal["mtp_definition"], version=0))
        with self.assertRaisesRegex(ValueError, "definition mismatch"):
            mtp.check_resume(changed, anneal)

    def test_trainer_options(self):
        with patch.object(sys, "argv", ["train.py", "--data-dir", "unused"]):
            args = train.parse_args()
        self.assertEqual((args.mtp_schedule, args.stop_after_steps), ("off", 0))
        for mode in mtp.MTP_SCHEDULES:
            with patch.object(sys, "argv", ["train.py", "--data-dir", "unused", "--mtp-schedule", mode]):
                self.assertEqual(train.parse_args().mtp_schedule, mode)


class LabelTests(unittest.TestCase):
    def test_future_labels_are_the_targets_k_tokens_ahead_inside_each_row(self):
        batch, seq_len = 3, 10
        chunk = torch.arange(batch * seq_len + 1)  # stream position == token value
        y = chunk[1:].view(batch, seq_len)
        labels = mtp.future_labels(y, 2)
        for offset, tensor in zip((2, 3), labels):
            self.assertEqual(tuple(tensor.shape), (batch, seq_len - offset + 1))
            for row in range(batch):
                for t in range(seq_len - offset + 1):
                    # Position t of row r holds x = chunk[r*T + t]; its target k ahead is chunk[r*T + t + k].
                    self.assertEqual(int(tensor[row, t]), row * seq_len + t + offset)
        self.assertEqual(mtp.future_labels(y, 0), [])

    def test_future_labels_are_fresh_tensors(self):
        y = torch.arange(20).view(1, 20)
        labels = mtp.future_labels(y, 2)
        y.zero_()
        self.assertEqual(int(labels[0][0, 0]), 1)  # y[0, 1], copied before y changed
        self.assertTrue(all(tensor.is_contiguous() for tensor in labels))

    def test_future_targets_are_inside_the_sampled_candidate_set(self):
        # Realistic token statistics: a slice of the frozen validation stream.
        stream = np.fromfile(ROOT / "baselines/validation/val_l2.bin", dtype=np.uint16,
                             count=20 * 2048 + 1).astype(np.int64)
        y = torch.from_numpy(stream[1:]).view(20, 2048)
        for requested in (10_240, 14_336):
            candidates, positions, width = CandidateBuilder(32768).build(requested, stream[1:])
            self.assertIsNotNone(candidates)
            candidates = torch.from_numpy(candidates)
            positions = torch.from_numpy(positions).view(y.shape)
            for offset, labels in zip((2, 3), mtp.future_labels(positions, 2)):
                self.assertTrue(torch.equal(candidates[labels], y[:, offset - 1:]), (requested, offset))

    def test_shuffled_labels_are_a_deterministic_permutation(self):
        _, y, _ = packed_batch(batch=4, seq_len=64, seed=3)
        state = torch.get_rng_state()
        first = mtp.future_labels(y, 2, shuffle=True, seed=1337, step=5, micro=1)
        again = mtp.future_labels(y, 2, shuffle=True, seed=1337, step=5, micro=1)
        self.assertTrue(torch.equal(torch.get_rng_state(), state), "global RNG was consumed")
        aligned = mtp.future_labels(y, 2)
        for a, b, c in zip(first, again, aligned):
            self.assertTrue(torch.equal(a, b))
            self.assertTrue(torch.equal(a.flatten().sort().values, c.flatten().sort().values))
            self.assertLess((a == c).float().mean().item(), 0.05)
        for kwargs in ({"step": 6, "micro": 1}, {"step": 5, "micro": 2}):
            other = mtp.future_labels(y, 2, shuffle=True, seed=1337, **kwargs)
            self.assertFalse(torch.equal(other[0], first[0]), kwargs)


class LossTests(unittest.TestCase):
    def test_terms_and_gradients_match_an_explicit_reference_full_softmax(self):
        x, y, _ = packed_batch()
        weights = (0.5, 0.2)
        for backend, rtol in cpu_backends():
            with self.subTest(backend=backend):
                model = tiny_model(backend)
                terms = model(x, y, mtp_labels=mtp.future_labels(y, 2))
                self.assertIsInstance(terms, tuple)
                self.assertEqual(len(terms), 3)
                combine(terms, weights).backward()
                got = gradients(model)
                model.zero_grad(set_to_none=True)
                expected_terms = reference_terms(model, x, y, 2)
                combine(expected_terms, weights).backward()
                expected = gradients(model)
                for value, reference in zip(terms, expected_terms):
                    # 'chunked' returns a float32 loss even for float64 inputs.
                    torch.testing.assert_close(value.double(), reference, rtol=rtol, atol=rtol)
                self.assertEqual(got.keys(), expected.keys())
                for name in got:
                    torch.testing.assert_close(got[name], expected[name], rtol=rtol, atol=rtol * 1e-2,
                                               msg=name)

    def test_terms_and_gradients_match_an_explicit_reference_sampled_softmax(self):
        x, y, chunk = packed_batch(batch=4, seq_len=32, seed=1)
        cand, pos, width = CandidateBuilder(32768).build(10_240, chunk[1:].numpy())
        candidates, positions = torch.from_numpy(cand), torch.from_numpy(pos)
        weights = (0.5, 0.25)
        for backend, rtol in cpu_backends():
            with self.subTest(backend=backend):
                model = tiny_model(backend)
                terms = model(x, y, sampled_candidates=candidates, sampled_targets=positions,
                              mtp_labels=mtp.future_labels(positions.view(y.shape), 2))
                combine(terms, weights).backward()
                got = gradients(model)
                model.zero_grad(set_to_none=True)
                expected_terms = reference_terms(model, x, y, 2, candidates=candidates)
                combine(expected_terms, weights).backward()
                expected = gradients(model)
                for value, reference in zip(terms, expected_terms):
                    # 'chunked' returns a float32 loss even for float64 inputs.
                    torch.testing.assert_close(value.double(), reference, rtol=rtol, atol=rtol)
                for name in got:
                    torch.testing.assert_close(got[name], expected[name], rtol=rtol, atol=rtol * 1e-2,
                                               msg=name)

    def test_next_token_term_is_bitwise_the_ordinary_loss(self):
        x, y, chunk = packed_batch(batch=2, seq_len=32, seed=2)
        cand, pos, _ = CandidateBuilder(32768).build(10_240, chunk[1:].numpy())
        candidates, positions = torch.from_numpy(cand), torch.from_numpy(pos)
        model = tiny_model(dtype=torch.float32)
        with torch.no_grad():
            self.assertTrue(torch.equal(model(x, y), model(x, y, mtp_labels=mtp.future_labels(y, 2))[0]))
            sampled = model(x, y, sampled_candidates=candidates, sampled_targets=positions)
            with_mtp = model(x, y, sampled_candidates=candidates, sampled_targets=positions,
                             mtp_labels=mtp.future_labels(positions.view(y.shape), 1))
            self.assertTrue(torch.equal(sampled, with_mtp[0]))
            self.assertIsInstance(model(x, y, mtp_labels=[]), torch.Tensor)

    def test_gradient_accumulation_reproduces_the_per_position_means(self):
        # The trainer averages microbatch means; every microbatch has the same number
        # of in-row positions per offset, so this equals the mean over all positions.
        x, y, _ = packed_batch(batch=4, seq_len=24, seed=4)
        weights = (0.5, 0.1)
        model = tiny_model("torch" if M.MiniPLE._torch_memory_efficient_ce_available() else "chunked")
        combine(model(x, y, mtp_labels=mtp.future_labels(y, 2)), weights).backward()
        whole = gradients(model)
        model.zero_grad(set_to_none=True)
        for row in range(4):
            xr, yr = x[row:row + 1], y[row:row + 1]
            (combine(model(xr, yr, mtp_labels=mtp.future_labels(yr, 2)), weights) / 4).backward()
        accumulated = gradients(model)
        for name in whole:
            torch.testing.assert_close(accumulated[name], whole[name], rtol=1e-6, atol=1e-9, msg=name)

    def test_future_inputs_do_not_change_earlier_predictions(self):
        x, y, _ = packed_batch(batch=2, seq_len=24, seed=5)
        model = tiny_model()
        changed = x.clone()
        changed[:, 15:] = (changed[:, 15:] + 7) % 32768
        with torch.no_grad():
            before = model(x, return_logits=True)["logits"]
            after = model(changed, return_logits=True)["logits"]
        torch.testing.assert_close(after[:, :15], before[:, :15], rtol=0, atol=1e-12)
        self.assertFalse(torch.allclose(after[:, 15:], before[:, 15:]))

    def test_wrong_label_shape_is_rejected(self):
        x, y, _ = packed_batch(batch=2, seq_len=16)
        with self.assertRaisesRegex(ValueError, "mtp_labels"):
            tiny_model()(x, y, mtp_labels=[y])

    def test_validation_never_sees_mtp_labels(self):
        calls = []
        model = tiny_model(dtype=torch.float32)
        original = model.forward

        def spy(*args, **kwargs):
            calls.append(kwargs.get("mtp_labels"))
            return original(*args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "val.bin"
            np.arange(200, dtype=np.uint16).tofile(path)
            loader = train.MemmapTokenLoader(path, 2, 16, torch.device("cpu"), seed=0)
            with patch.object(model, "forward", side_effect=spy):
                loss = train.evaluate(model, loader, 4, torch.device("cpu"), torch.float32)
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(calls and all(value is None for value in calls))

    def test_parameter_count_is_unchanged(self):
        self.assertEqual(M.MiniPLE().num_parameters(), 146_496_016)


# ---------------------------------------------------------------------------
# End-to-end runs of the real trainer on a tiny corpus and a tiny model.

RUNNER = r'''
import hashlib, sys
from dataclasses import dataclass
from pathlib import Path

code_dir, data_dir, *argv = sys.argv[1:]
sys.path.insert(0, code_dir)
import torch
torch.set_num_threads(1)
import model, train, validation_reference

# The tiny corpus has its own frozen references; patch the expected hashes only here.
val = (Path(data_dir) / "val_l2.bin").read_bytes()
tok = (Path(data_dir) / "tokenizer.json").read_bytes()
train.VALIDATION_TOKENS = validation_reference.VALIDATION_TOKENS = len(val) // 2
validation_reference.VALIDATION_SHA256 = hashlib.sha256(val).hexdigest()
validation_reference.TOKENIZER_SHA256 = hashlib.sha256(tok).hexdigest()


@dataclass
class TinyConfig(model.MiniPLEConfig):
    n_layers: int = 2
    d_model: int = 64
    d_ff: int = 128
    n_heads: int = 2
    n_kv_heads: int = 1
    head_dim: int = 32
    local_window: int = 16
    attention_pattern: str = "GL"
    ple_dim: int = 8
    max_seq_len: int = 64


train.MiniPLEConfig = TinyConfig
sys.argv = ["train.py", "--data-dir", data_dir, *argv]
train.main()
'''

# 18 updates of 4 x (2 x 32) tokens: L2 for 6 updates, 75/12.5/12.5 mix for 6,
# cooldown for 6. MTP: t+3 for steps 0-5, t+2 for steps 0-11, then next-token.
TINY_ARGS = [
    "--stage1-tokens", "3072", "--decay-tokens", "1536", "--mix-start-tokens", "1536",
    "--warmup-tokens", "512", "--micro-batch", "2", "--grad-accum", "4", "--seq-len", "32",
    "--device", "cpu", "--dtype", "fp32", "--attn", "sdpa",
    "--log-interval", "1", "--eval-interval", "6", "--eval-sequences", "2",
    "--save-interval", "6", "--seed", "1337",
]
TINY_TOTAL, TINY_ROWS, TINY_SEQ = 18, 8, 32


def make_tiny_corpus(directory: Path) -> Path:
    data = directory / "data"
    data.mkdir()
    rng = np.random.default_rng(1234)
    files = {"stage1_l2.bin": 4000, "decay_l2.bin": 4000, "decay_l3_qa.bin": 4000,
             "decay_l3_style.bin": 4000, "val_l2.bin": 1000}
    for name, tokens in files.items():
        rng.integers(0, 32768, size=tokens, dtype=np.uint16).tofile(data / name)
    tokenizer = b'{"fixture": "tiny tokenizer"}'
    (data / "tokenizer.json").write_bytes(tokenizer)
    meta = {
        "format_version": 2,
        "packing": {"split_documents_across_output_files": False},
        "vocab_size": 32768,
        "tokenizer": {"local_file": "tokenizer.json", "sha256": hashlib.sha256(tokenizer).hexdigest()},
        "files": files,
        "curriculum": {
            "stable_l3_mix": {"Ultra-FineWeb L2": 0.75,
                              "Ultra-FineWeb-L3 English QA Synthetic": 0.125,
                              "Ultra-FineWeb-L3 English Multi-Style Synthetic": 0.125},
            "decay_l3_mix": {"Ultra-FineWeb L2": 0.5,
                             "Ultra-FineWeb-L3 English QA Synthetic": 0.25,
                             "Ultra-FineWeb-L3 English Multi-Style Synthetic": 0.25},
        },
    }
    (data / "metadata.json").write_text(json.dumps(meta))
    return data


def read_events(out_dir: Path, event: str):
    records = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text().splitlines()]
    return [record for record in records if record["event"] == event]


def load_state(path: Path):
    return torch.load(path, map_location="cpu", weights_only=False)


class TrainLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix="miniple-mtp-")
        cls.root = Path(cls.directory.name)
        cls.data = make_tiny_corpus(cls.root)
        cls.runner = cls.root / "runner.py"
        cls.runner.write_text(RUNNER)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def run_trainer(self, out_name, *extra, code_dir=ROOT, check=True):
        out_dir = self.root / out_name
        command = [sys.executable, str(self.runner), str(code_dir), str(self.data),
                   "--out-dir", str(out_dir), *TINY_ARGS, *extra]
        env = dict(os.environ, OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
        result = subprocess.run(command, capture_output=True, text=True, env=env)
        if check and result.returncode != 0:
            self.fail(f"trainer failed ({result.returncode}):\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}")
        return out_dir, result

    def test_anneal_logs_each_term_separately_and_counts_auxiliary_targets(self):
        out, result = self.run_trainer("anneal", "--mtp-schedule", "anneal")
        start = read_events(out, "start")[0]
        expected_total = mtp.aux_target_counts(TINY_TOTAL, TINY_TOTAL, TINY_ROWS, TINY_SEQ)
        self.assertEqual(expected_total, {"t+2": 12 * 8 * 31, "t+3": 6 * 8 * 30})
        self.assertEqual(start["schedule"]["mtp_schedule"], "anneal")
        self.assertEqual(start["schedule"]["mtp_planned_aux_targets"], expected_total)
        train_events = read_events(out, "train")
        self.assertEqual([r["step"] for r in train_events], list(range(1, 19)))
        for record in train_events:
            step = record["step"] - 1
            weights = mtp.mtp_weights(step, TINY_TOTAL)
            padded = list(weights) + [0.0] * (2 - len(weights))
            self.assertEqual([record["mtp_w2"], record["mtp_w3"]], padded, step)
            self.assertEqual(record["mtp_ce_t2"] is None, len(weights) < 1, step)
            self.assertEqual(record["mtp_ce_t3"] is None, len(weights) < 2, step)
            counts = mtp.aux_target_counts(step + 1, TINY_TOTAL, TINY_ROWS, TINY_SEQ)
            self.assertEqual(record["mtp_aux_targets_t2"], counts["t+2"])
            self.assertEqual(record["mtp_aux_targets_t3"], counts["t+3"])
            # One-step windows: objective = next-token CE + sum_k w_k * CE_k.
            composite = record["loss"] + sum(
                w * record[f"mtp_ce_t{k}"] for k, w in zip((2, 3), weights))
            self.assertAlmostEqual(record["objective"], composite, places=5)
            if not weights:
                self.assertEqual(record["objective"], record["loss"])
        self.assertEqual([r["step"] for r in read_events(out, "validation")], [6, 12, 18])
        self.assertEqual(read_events(out, "complete")[0]["mtp_aux_targets"], expected_total)
        self.assertIn("MTP (anneal, training only)", result.stdout)
        import loss_plots  # third panel with the separate MTP terms
        loss_plots.save_loss_plots(out)
        self.assertTrue((out / "losses.png").exists() and (out / "losses.svg").exists())

    def test_pilot_stop_and_resume_reproduce_an_uninterrupted_run(self):
        mode = ("--mtp-schedule", "anneal-shuffled")
        full, _ = self.run_trainer("shuffled_full", *mode)
        pilot, result = self.run_trainer("shuffled_pilot", *mode, "--stop-after-steps", "4")
        stopped = read_events(pilot, "stopped")
        self.assertEqual([r["step"] for r in stopped], [4])
        self.assertTrue((pilot / "latest.pt").exists())
        self.assertFalse((pilot / "final_l3_mix.pt").exists())
        self.assertEqual(load_state(pilot / "latest.pt")["step"], 3)

        refused = [
            (("--mtp-schedule", "anneal"), "Resume MTP schedule mismatch"),
            (("--mtp-schedule", "off"), "Resume MTP schedule mismatch"),
            ((*mode, "--stop-after-steps", "4"), "stop-after-steps"),
        ]
        for extra, message in refused:
            with self.subTest(extra=extra):
                _, rejected = self.run_trainer("shuffled_pilot", *extra, "--resume",
                                               str(pilot / "latest.pt"), check=False)
                self.assertNotEqual(rejected.returncode, 0)
                self.assertIn(message, rejected.stderr)

        self.run_trainer("shuffled_pilot", *mode, "--resume", str(pilot / "latest.pt"))
        reference, resumed = load_state(full / "final_l3_mix.pt"), load_state(pilot / "final_l3_mix.pt")
        for name, tensor in reference["model"].items():
            self.assertTrue(torch.equal(tensor, resumed["model"][name]), name)
        full_losses = {r["step"]: (r["loss"], r["objective"]) for r in read_events(full, "train")}
        resumed_losses = {r["step"]: (r["loss"], r["objective"])
                          for r in read_events(pilot, "train") if r["step"] > 4}
        self.assertEqual(resumed_losses, {step: full_losses[step] for step in range(5, 19)})

    def test_off_reproduces_the_original_trainer_bitwise(self):
        """--mtp-schedule off must equal the unmodified course code (needs git history)."""
        git = shutil.which("git")
        if git is None or subprocess.run([git, "-C", str(ROOT), "cat-file", "-e", BASE_COMMIT],
                                         capture_output=True).returncode != 0:
            self.skipTest(f"git history with {BASE_COMMIT[:7]} is not available")
        original = self.root / "original_code"
        original.mkdir()
        names = subprocess.run([git, "-C", str(ROOT), "ls-tree", "--name-only", BASE_COMMIT],
                               capture_output=True, text=True, check=True).stdout.split()
        for name in names:
            if name.endswith(".py"):
                source = subprocess.run([git, "-C", str(ROOT), "show", f"{BASE_COMMIT}:{name}"],
                                        capture_output=True, check=True).stdout
                (original / name).write_bytes(source)
        self.assertFalse((original / "mtp.py").exists())
        before, _ = self.run_trainer("original_off", code_dir=original)
        after, _ = self.run_trainer("patched_off", "--mtp-schedule", "off")
        old, new = load_state(before / "final_l3_mix.pt"), load_state(after / "final_l3_mix.pt")
        for name, tensor in old["model"].items():
            self.assertTrue(torch.equal(tensor, new["model"][name]), name)
        for event in ("train", "validation"):
            self.assertEqual([r["loss"] for r in read_events(before, event)],
                             [r["loss"] for r in read_events(after, event)], event)
        new_train = read_events(after, "train")[0]
        self.assertFalse(any(key.startswith("mtp_") or key == "objective" for key in new_train))


class LauncherTests(unittest.TestCase):
    """scripts/train.sh forwards MTP_SCHEDULE and STOP_AFTER_STEPS (inert GPU/Python stand-ins)."""

    def run_launcher(self, root: Path, env_extra: dict, *args):
        env = {key: value for key, value in os.environ.items()
               if key not in {"PYTHON", "OUT_DIR", "DATA_DIR", "GPU_ID", "MTP_SCHEDULE",
                              "STOP_AFTER_STEPS", "STAGE1_TOKENS", "DECAY_TOKENS",
                              "MIX_START_TOKENS", "WARMUP_TOKENS"}}
        env.update(PATH=str(root / ".venv/bin") + os.pathsep + os.environ["PATH"],
                   CALL_LOG=str(root / "calls.jsonl"), **env_extra)
        subprocess.run(["bash", str(root / "scripts/train.sh"), *args], env=env, check=True,
                       capture_output=True, text=True)
        return json.loads((root / "calls.jsonl").read_text().splitlines()[-1])

    def test_launcher_forwards_mtp_options(self):
        with tempfile.TemporaryDirectory(prefix="miniple-mtp-launch-") as directory:
            root = Path(directory)
            (root / "scripts").mkdir()
            shutil.copy2(ROOT / "scripts/train.sh", root / "scripts/train.sh")
            bindir = root / ".venv/bin"
            bindir.mkdir(parents=True)
            (bindir / "python").write_text(
                f"#!{sys.executable}\nimport json, os, sys\n"
                "with open(os.environ['CALL_LOG'], 'a') as f: f.write(json.dumps(sys.argv[1:]) + '\\n')\n")
            (bindir / "nvidia-smi").write_text(
                '#!/bin/bash\nif [[ "$*" == *"--query-gpu=uuid"* ]]; then echo GPU-MOCK; fi\n')
            (bindir / "flock").write_text("#!/bin/bash\nexit 0\n")
            for file in bindir.iterdir():
                file.chmod(0o755)
            for reference in ("val_l2.bin", "tokenizer.json"):
                (root / "baselines/validation").mkdir(parents=True, exist_ok=True)
                (root / "baselines/validation" / reference).touch()
            (root / "data/ultrafineweb_3b").mkdir(parents=True)
            (root / "data/ultrafineweb_3b/metadata.json").write_text("{}")

            default = self.run_launcher(root, {"OUT_DIR": "runs/default"})
            self.assertEqual(default[default.index("--mtp-schedule") + 1], "off")
            self.assertEqual(default[default.index("--stop-after-steps") + 1], "0")
            self.assertEqual((root / "runs/default/status").read_text().strip(), "complete")

            pilot = self.run_launcher(root, {"OUT_DIR": "runs/pilot", "MTP_SCHEDULE": "anneal-shuffled",
                                             "STOP_AFTER_STEPS": "500"})
            self.assertEqual(pilot[pilot.index("--mtp-schedule") + 1], "anneal-shuffled")
            self.assertEqual(pilot[pilot.index("--stop-after-steps") + 1], "500")
            self.assertEqual((root / "runs/pilot/status").read_text().strip(),
                             "stopped after 500 updates (pilot)")

            checkpoint = root / "runs/pilot/latest.pt"
            checkpoint.touch()
            resumed = self.run_launcher(root, {"OUT_DIR": "runs/pilot", "MTP_SCHEDULE": "anneal-shuffled"},
                                        "--resume", str(checkpoint))
            self.assertEqual(resumed[-2:], ["--resume", str(checkpoint)])
            self.assertEqual(resumed[resumed.index("--mtp-schedule") + 1], "anneal-shuffled")
            self.assertEqual(resumed[resumed.index("--stop-after-steps") + 1], "0")


@unittest.skipUnless(os.environ.get("MINIPLE_COMPILE_TEST") == "1",
                     "optional (about 30 s, needs a C++ compiler): set MINIPLE_COMPILE_TEST=1")
class CompileTests(unittest.TestCase):
    """torch.compile accepts the MTP inputs and matches eager mode (CPU, tiny model)."""

    def test_compiled_terms_and_gradients_match_eager(self):
        x, y, chunk = packed_batch(batch=2, seq_len=32, seed=9)
        cand, pos, _ = CandidateBuilder(32768).build(10_240, chunk[1:].numpy())
        kwargs = {"sampled_candidates": torch.from_numpy(cand),
                  "sampled_targets": torch.from_numpy(pos)}
        labels = kwargs["sampled_targets"].view(y.shape)
        backend = "torch" if M.MiniPLE._torch_memory_efficient_ce_available() else "chunked"
        eager = tiny_model(backend, dtype=torch.float32)
        source = tiny_model(backend, dtype=torch.float32)
        compiled = torch.compile(source, mode="default", dynamic=False)
        # Steps with t+2 and t+3, with t+2 only, and with no auxiliary term.
        for step in (0, 7_000, 13_000):
            weights = mtp.mtp_weights(step, TOTAL_3B)
            extra = {"mtp_labels": mtp.future_labels(labels, len(weights))} if weights else {}
            results = []
            for model, root in ((compiled, source), (eager, eager)):
                root.zero_grad(set_to_none=True)
                terms = model(x, y, **kwargs, **extra)
                terms = terms if isinstance(terms, tuple) else (terms,)
                combine(terms, weights).backward()
                results.append(([t.detach() for t in terms], gradients(root)))
            (got_terms, got_grads), (ref_terms, ref_grads) = results
            for value, reference in zip(got_terms, ref_terms):
                torch.testing.assert_close(value, reference, rtol=1e-5, atol=1e-5)
            for name, reference in ref_grads.items():
                error = (got_grads[name] - reference).norm() / (reference.norm() + 1e-12)
                self.assertLess(error.item(), 1e-4, (step, name))


@unittest.skipUnless(torch.cuda.is_available() and M._LIGER_AVAILABLE,
                     "needs CUDA and Liger Kernel (course GPU environment)")
class LigerGpuTests(unittest.TestCase):
    """The production loss backend: Liger fused linear CE on CUDA."""

    def setUp(self):
        self.previous = (torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision())
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")

    def tearDown(self):
        torch.backends.cuda.matmul.allow_tf32 = self.previous[0]
        torch.set_float32_matmul_precision(self.previous[1])

    def check(self, sampled: bool, autocast: bool, rtol: float):
        device = torch.device("cuda")
        x, y, chunk = packed_batch(batch=4, seq_len=64, seed=7)
        x, y = x.to(device), y.to(device)
        kwargs, labels = {}, y
        if sampled:
            cand, pos, _ = CandidateBuilder(32768).build(10_240, chunk[1:].numpy())
            kwargs = {"sampled_candidates": torch.from_numpy(cand).to(device),
                      "sampled_targets": torch.from_numpy(pos).to(device)}
            labels = kwargs["sampled_targets"].view(y.shape)
        weights = (0.5, 0.25)
        results = {}
        for backend in ("liger", "chunked"):
            model = tiny_model(backend, dtype=torch.float32).to(device)
            context = (torch.autocast("cuda", dtype=torch.bfloat16) if autocast
                       else torch.autocast("cuda", enabled=False))
            with context:
                terms = model(x, y, mtp_labels=mtp.future_labels(labels, 2), **kwargs)
            combine(terms, weights).backward()
            results[backend] = ([t.detach().float() for t in terms], gradients(model))
        (liger_terms, liger_grads), (ref_terms, ref_grads) = results["liger"], results["chunked"]
        self.assertEqual(liger_grads.keys(), ref_grads.keys())
        for value, reference in zip(liger_terms, ref_terms):
            self.assertLessEqual(abs(value - reference).item(), rtol * abs(reference).item())
        for name in ref_grads:
            # Relative error of the whole tensor: robust to tiny entries in BF16.
            error = (liger_grads[name].float() - ref_grads[name].float()).norm()
            self.assertLessEqual(error.item(), rtol * ref_grads[name].float().norm().item() + 1e-12, name)

    def test_liger_full_softmax_fp32(self):
        self.check(sampled=False, autocast=False, rtol=1e-4)

    def test_liger_sampled_softmax_fp32(self):
        self.check(sampled=True, autocast=False, rtol=1e-4)

    def test_liger_sampled_softmax_bf16(self):
        self.check(sampled=True, autocast=True, rtol=3e-2)


if __name__ == "__main__":
    unittest.main()
