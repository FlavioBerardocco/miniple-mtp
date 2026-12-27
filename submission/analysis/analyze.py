"""Summarise the MiniPLE track-A runs from their raw logs.

Usage: python -I analyze.py RUNS_DIR BASELINE_DIR OUT_JSON

Reads only metrics.jsonl / train.log / *.json files; prints a human-readable
summary and writes the numbers to OUT_JSON so the report and slides can reuse
them without retyping.
"""
import json
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

RUNS = ["p0_off_500", "p_mtp_500", "r0b_control_off", "r1_mtp_anneal", "r2_mtp_shuffled"]
TARGET = 3.0082439556717873


def load(path):
    out = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def utc(t):
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def segments(records):
    """Split a metrics stream at every 'start' event (a resume starts a new segment)."""
    segs, cur = [], None
    for r in records:
        if r.get("event") == "start":
            cur = {"start": r, "records": []}
            segs.append(cur)
        elif cur is not None:
            cur["records"].append(r)
    return segs


def reconcile(segs):
    """Keep, for each step, the record of the segment that the final model descends from.

    A later segment resumes from a checkpoint at step `resume_step`; any record of an
    earlier segment with step > resume_step belongs to an abandoned branch and is dropped.
    """
    kept = []
    for i, seg in enumerate(segs):
        recs = seg["records"]
        if i + 1 < len(segs):
            nxt = segs[i + 1]["start"]
            resume_step = nxt.get("step", 0)
            recs = [r for r in recs if r.get("step", 0) <= resume_step]
        kept.extend(recs)
    return kept


def peak_gib(train_log):
    peaks = [float(m.group(1)) for m in re.finditer(r"peak ([0-9.]+) GiB", Path(train_log).read_text())]
    return max(peaks) if peaks else None


def main():
    runs_dir, base_dir, out_json = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    summary = {"target_ce": TARGET, "runs": {}}

    # supplied baseline (assignment control, other machine)
    base = load(base_dir / "metrics.jsonl")
    base_val = [(r["step"], r["tokens"], r["loss"]) for r in base if r.get("event") == "validation"]
    base_train = [r for r in base if r.get("event") == "train"]
    summary["supplied_baseline"] = {
        "validation_curve": base_val,
        "frozen_ce": json.loads((base_dir / "validation.json").read_text())["loss"],
        "median_tok_s_sampled": statistics.median(
            r["tokens_per_second"] for r in base_train if r["step"] > 200 and r["step"] <= 12817),
        "median_tok_s_full": statistics.median(
            r["tokens_per_second"] for r in base_train if r["step"] > 12900),
        "clip_events_gt1": [r["step"] for r in base_train if r["grad_norm"] > 1.0],
        "n_train_logs": len(base_train),
        "peak_gib": peak_gib(base_dir / "train.log"),
        "timing": json.loads((base_dir / "timing.json").read_text()),
        "evaluation": json.loads((base_dir / "evaluation.json").read_text())["results"],
    }

    for name in RUNS:
        d = runs_dir / name
        recs = load(d / "metrics.jsonl")
        segs = segments(recs)
        info = {"segments": []}
        total_active = 0.0
        for i, seg in enumerate(segs):
            t0 = seg["start"]["time_unix"]
            last = seg["records"][-1]
            t1 = last["time_unix"]
            steps = [r["step"] for r in seg["records"] if r.get("event") == "train"]
            info["segments"].append({
                "start_utc": utc(t0), "end_utc": utc(t1), "hours": (t1 - t0) / 3600,
                "resume_from_step": seg["start"].get("step"), "first_logged_step": min(steps),
                "last_logged_step": max(steps), "end_event": last.get("event"),
            })
            total_active += (t1 - t0)
        info["active_hours_total"] = total_active / 3600
        if len(segs) > 1:
            info["downtime_hours"] = (segs[1]["start"]["time_unix"] - segs[0]["records"][-1]["time_unix"]) / 3600
        kept = reconcile(segs)
        train = [r for r in kept if r.get("event") == "train"]
        val = [(r["step"], r["tokens"], r["loss"]) for r in kept if r.get("event") == "validation"]
        info["validation_curve"] = val
        info["n_validation_points"] = len(val)
        info["clip_events_gt1"] = [r["step"] for r in train if r["grad_norm"] > 1.0]
        info["n_train_logs"] = len(train)
        info["peak_gib"] = peak_gib(d / "train.log")

        def med(lo, hi):
            xs = [r["tokens_per_second"] for r in train if lo < r["step"] <= hi and r["step"] % 250 != 10]
            return statistics.median(xs) if xs else None
        info["median_tok_s"] = {
            "steps_200_6103": med(200, 6103), "steps_6104_12206": med(6104, 12206),
            "steps_12207_12817": med(12207, 12817), "steps_12818_18310": med(12818, 18310),
            "steps_200_500": med(200, 500),
        }
        end = [r for r in recs if r.get("event") in ("complete", "stopped")]
        if end:
            info["end_event"] = end[-1]
        if "mtp_ce_t2" in train[0]:
            pick = {}
            for s in (10, 250, 500, 1000, 3000, 6100, 6110, 9150, 12200):
                r = min(train, key=lambda r: abs(r["step"] - s))
                pick[r["step"]] = {k: r.get(k) for k in ("loss", "objective", "mtp_w2", "mtp_w3", "mtp_ce_t2", "mtp_ce_t3")}
            info["mtp_terms"] = pick
        for fname in ("validation.json", "evaluation.json"):
            p = d / fname
            if p.exists():
                info[fname.split(".")[0]] = json.loads(p.read_text())
        summary["runs"][name] = info

    # decision rule
    ce = {k: summary["runs"][k]["validation"]["loss"] for k in ("r0b_control_off", "r1_mtp_anneal", "r2_mtp_shuffled")}
    eps = abs(ce["r0b_control_off"] - TARGET)
    rule = {
        "eps": eps,
        "R1_minus_R0p": ce["r1_mtp_anneal"] - ce["r0b_control_off"],
        "R2_minus_R0p": ce["r2_mtp_shuffled"] - ce["r0b_control_off"],
        "R1_minus_R2": ce["r1_mtp_anneal"] - ce["r2_mtp_shuffled"],
        "R1_minus_supplied": ce["r1_mtp_anneal"] - TARGET,
        "cond1_R1_lt_R0p_minus_eps": ce["r1_mtp_anneal"] < ce["r0b_control_off"] - eps,
        "cond2_R1_lt_R2_minus_eps": ce["r1_mtp_anneal"] < ce["r2_mtp_shuffled"] - eps,
        "refuted_R1_ge_R0p": ce["r1_mtp_anneal"] >= ce["r0b_control_off"],
    }
    rule["verdict"] = ("supported" if rule["cond1_R1_lt_R0p_minus_eps"] and rule["cond2_R1_lt_R2_minus_eps"]
                       else "refuted" if rule["refuted_R1_ge_R0p"] else "inconclusive")
    summary["decision_rule"] = rule

    # gap curves on the shared grid
    def as_map(curve):
        return {s: l for s, _, l in curve}
    r0 = as_map(summary["runs"]["r0b_control_off"]["validation_curve"])
    r1 = as_map(summary["runs"]["r1_mtp_anneal"]["validation_curve"])
    r2 = as_map(summary["runs"]["r2_mtp_shuffled"]["validation_curve"])
    sb = as_map(base_val)
    gaps = []
    for s in sorted(set(r0) & set(r1) & set(r2)):
        gaps.append((s, r1[s] - r0[s], r2[s] - r0[s], r0[s] - sb.get(s, float("nan"))))
    summary["gaps_vs_R0p"] = gaps
    first_neg = next((s for s, g1, _, _ in gaps if g1 < 0), None)
    summary["first_step_R1_below_R0p"] = first_neg
    out_json.write_text(json.dumps(summary, indent=1))

    # ---- print
    print("decision rule:", json.dumps(rule, indent=1))
    for name, info in summary["runs"].items():
        print(f"\n== {name}")
        for s in info["segments"]:
            print("  segment", s)
        print("  active hours", round(info["active_hours_total"], 3), " downtime", info.get("downtime_hours"))
        print("  peak GiB", info["peak_gib"], " clip>1:", info["clip_events_gt1"], "of", info["n_train_logs"])
        print("  median tok/s", {k: (round(v) if v else v) for k, v in info["median_tok_s"].items()})
        print("  end", info.get("end_event"))
        if "mtp_terms" in info:
            for k, v in info["mtp_terms"].items():
                print("   mtp", k, v)
        print("  val points", info["n_validation_points"], "last 3", info["validation_curve"][-3:])
    print("\nsupplied baseline: tok/s sampled %.0f full %.0f peak %s clips %s/%d" % (
        summary["supplied_baseline"]["median_tok_s_sampled"], summary["supplied_baseline"]["median_tok_s_full"],
        summary["supplied_baseline"]["peak_gib"], summary["supplied_baseline"]["clip_events_gt1"],
        summary["supplied_baseline"]["n_train_logs"]))
    print("first grid step with R1 < R0':", first_neg)
    for g in gaps:
        if g[0] in (250, 500, 1000, 2000, 3000, 4000, 5000, 6000, 6250, 7000, 8000, 9000, 9250, 10000, 11000,
                    12000, 12250, 12750, 13000, 14000, 15000, 16000, 17000, 18000, 18250, 18310):
            print("  step %5d  R1-R0' %+.5f  R2-R0' %+.5f  R0'-supplied %+.5f" % g)


if __name__ == "__main__":
    main()
