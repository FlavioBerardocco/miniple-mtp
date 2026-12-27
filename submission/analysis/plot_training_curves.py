"""Draw the course training/validation plot for every run, after reconciling resumed runs.

Usage, from the repository root:
    python submission/analysis/plot_training_curves.py submission/runs submission/figures

For each run it writes <out>/training_<run>.png with the repository's own
loss_plots.py (training CE split by sampled-softmax candidate count, frozen
validation CE, data-mix and cooldown boundaries, and the MTP terms for MTP runs).
The raw metrics.jsonl files are only read. A resumed run (R0') is reconciled
first, with the same rule as analyze.py: records of an abandoned segment after
the step the next segment resumed from are dropped, so every step is plotted once.
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))  # repository root, for loss_plots.py

from analyze import RUNS, load, reconcile, segments  # noqa: E402
from loss_plots import save_loss_plots  # noqa: E402


def main():
    runs_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    for run in RUNS:
        records = load(runs_dir / run / "metrics.jsonl")
        segs = segments(records)
        kept = [segs[0]["start"]] + reconcile(segs)
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / run
            work.mkdir()
            with open(work / "metrics.jsonl", "w") as fh:
                for record in kept:
                    fh.write(json.dumps(record) + "\n")
            save_loss_plots(work)
            shutil.copyfile(work / "losses.png", out_dir / f"training_{run}.png")
        dropped = len(records) - len(kept) - (len(segs) - 1)
        print(f"{run}: {len(segs)} segment(s), {dropped} abandoned record(s) dropped -> training_{run}.png")


if __name__ == "__main__":
    main()
