#!/usr/bin/env python3
"""Riassunto di un run MiniPLE (pilot o run completo), solo libreria standard.

Uso:  python3 riassunto_run.py runs/p0_off_500 [runs/p_mtp_500 ...]

Legge <run>/metrics.jsonl e <run>/train.log e stampa:
- le CE di validazione e la differenza dalla baseline fornita allo stesso update;
- tok/s mediani (escluso il primo log, che contiene la compilazione);
- picco di memoria allocata dichiarato nel train.log;
- quante norme del gradiente registrate superano la soglia di clipping 1,0;
- per i run MTP: pesi, termini t+2/t+3 finiti, target ausiliari dell'evento finale;
- l'evento finale (complete / stopped) e lo status.
Non decide niente da solo: i criteri sono nella proposta e nella guida GPU.
"""
import json
import math
import re
import statistics
import sys
from pathlib import Path

BASELINE_DIR = Path("baselines/3b")  # relativo alla radice del repository


def read_events(path):
    events = []
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def baseline_validation():
    path = BASELINE_DIR / "metrics.jsonl"
    if not path.exists():
        return {}
    return {e["step"]: e["loss"] for e in read_events(path) if e.get("event") == "validation"}


def summarize(run_dir, base_val):
    run_dir = Path(run_dir)
    print(f"=== {run_dir} ===")
    metrics = run_dir / "metrics.jsonl"
    if not metrics.exists():
        print("  metrics.jsonl mancante")
        return
    events = read_events(metrics)
    starts = [e for e in events if e.get("event") == "start"]
    if len(starts) > 1:
        print(f"  ATTENZIONE: {len(starts)} eventi start (run ripreso): riconcilia gli update ripetuti")
    if starts:
        sched = starts[0].get("schedule", {}) or {}
        print(f"  mtp_schedule: {sched.get('mtp_schedule', 'off (assente)')}")

    print("  validazione (update: CE | baseline | differenza):")
    for e in events:
        if e.get("event") != "validation":
            continue
        step, loss = e["step"], e["loss"]
        ref = base_val.get(step)
        diff = f"{loss - ref:+.5f}" if ref is not None else "n/d"
        ref_s = f"{ref:.8f}" if ref is not None else "n/d"
        print(f"    {step:6d}: {loss:.8f} | {ref_s} | {diff}")

    train = [e for e in events if e.get("event") == "train"]
    if train:
        rates = [e["tokens_per_second"] for e in train[1:]] or [train[0]["tokens_per_second"]]
        print(f"  tok/s mediani: {statistics.median(rates):,.0f} (su {len(rates)} log)")
        clipped = [e["step"] for e in train if e.get("grad_norm", 0) > 1.0]
        print(f"  norme del gradiente > 1,0: {len(clipped)} su {len(train)} log"
              + (f" (primi update: {clipped[:10]})" if clipped else ""))
        bad = [e["step"] for e in train if not math.isfinite(e.get("loss", float('nan')))]
        if bad:
            print(f"  ATTENZIONE: loss non finita agli update {bad[:10]}")
        if "objective" in train[-1] or any("objective" in e for e in train):
            mtp = [e for e in train if "objective" in e]
            nonfinite = [e["step"] for e in mtp
                         for k in ("objective", "mtp_ce_t2", "mtp_ce_t3")
                         if e.get(k) is not None and not math.isfinite(e[k])]
            last = mtp[-1]
            print(f"  MTP ultimo log (update {last['step']}): objective {last['objective']:.4f}, "
                  f"w2 {last.get('mtp_w2')}, w3 {last.get('mtp_w3')}, "
                  f"ce t+2 {last.get('mtp_ce_t2')}, ce t+3 {last.get('mtp_ce_t3')}")
            print("  termini MTP non finiti: " + (str(nonfinite[:10]) if nonfinite else "nessuno"))

    log = run_dir / "train.log"
    if log.exists():
        peaks = [float(m) for m in re.findall(r"peak ([0-9.]+) GiB", log.read_text(errors="replace"))]
        if peaks:
            print(f"  picco memoria allocata (train.log): {max(peaks):.2f} GiB")
        text = log.read_text(errors="replace")
        if "recompile_limit" in text or "cache_size_limit" in text:
            print("  ATTENZIONE: il train.log cita il limite di ricompilazione di torch.compile")

    finals = [e for e in events if e.get("event") in ("complete", "stopped")]
    if finals:
        final = finals[-1]
        keep = {k: v for k, v in final.items() if k not in ("time_unix",)}
        print(f"  evento finale: {json.dumps(keep)[:600]}")
    status = run_dir / "status"
    if status.exists():
        print(f"  status: {status.read_text().strip()}")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    base_val = baseline_validation()
    if not base_val:
        print("(baselines/3b/metrics.jsonl non trovato: lancia lo script dalla radice del repository)")
    for run in sys.argv[1:]:
        summarize(run, base_val)


if __name__ == "__main__":
    main()
