"""Figures for the track-A report, from summary.json written by analyze.py.

Usage: python make_figures.py SUMMARY_JSON OUT_DIR
Writes fig_val_ce.pdf/.png (report figure, one column wide) and three larger
PNGs for slides: val_ce_full.png, delta_ce_full.png, mtp_aux_terms.png.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"      # categorical slots 1-2 (validated)
INK, GRAY = "#191919", "#9c9c9c"         # neutral control / supplied reference
SECOND, GRID, AXIS = "#666666", "#e7e7e7", "#c2c2c2"
TOK_PER_STEP = 163840
T3_OFF, T2_OFF, MIX, COOL = 6104, 12207, 9155, 12817   # completed-update boundaries


def style(ax, fs):
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=SECOND, labelsize=fs, width=0.6, length=2.5)
    ax.xaxis.label.set_color(SECOND)
    ax.yaxis.label.set_color(SECOND)


def curve(summary, run):
    c = summary["runs"][run]["validation_curve"] if run != "supplied" else summary["supplied_baseline"]["validation_curve"]
    return [t / 1e9 for _, t, _ in c], [l for _, _, l in c], [s for s, _, _ in c]


def gap(summary, run):
    r0 = {s: l for s, _, l in summary["runs"]["r0b_control_off"]["validation_curve"]}
    if run == "supplied":
        src = summary["supplied_baseline"]["validation_curve"]
    else:
        src = summary["runs"][run]["validation_curve"]
    xs, ys = [], []
    for s, t, l in src:
        if s in r0:
            xs.append(t / 1e9)
            ys.append(l - r0[s])
    return xs, ys


def phases(ax, fs, label_y=None, cool_label_y=None):
    b = lambda s: s * TOK_PER_STEP / 1e9  # noqa: E731
    ax.axvspan(0, b(T3_OFF), color="#ececec", linewidth=0, zorder=0)
    ax.axvspan(b(T3_OFF), b(T2_OFF), color="#f6f6f6", linewidth=0, zorder=0)
    ax.axvline(b(COOL), color=AXIS, linewidth=0.6, zorder=0)
    if label_y is not None:
        ax.text(b(T3_OFF) / 2, label_y, "MTP: t+2, t+3", ha="center", va="bottom", fontsize=fs, color=SECOND)
        ax.text((b(T3_OFF) + b(T2_OFF)) / 2, label_y, "MTP: t+2", ha="center", va="bottom", fontsize=fs,
                color=SECOND)
    if cool_label_y is not None:
        ax.text(b(COOL) + 0.03, cool_label_y, "cooldown,\nfull softmax", ha="left", va="top", fontsize=fs,
                color=SECOND, linespacing=0.95)


def report_figure(summary, out):
    fs = 6.5
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": fs, "pdf.fonttype": 42})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.28, 2.55), gridspec_kw={"height_ratios": [1.15, 1]})
    target = summary["target_ce"]

    # (a) absolute frozen validation CE over the whole run
    ymin, ymax = 2.87, 4.3
    phases(ax1, fs - 0.5, label_y=3.06)
    for run, col, lw, lab in (("supplied", GRAY, 0.9, "Supplied baseline (other machine)"),
                              ("r0b_control_off", INK, 0.9, "R0′ control (same machine)"),
                              ("r2_mtp_shuffled", ORANGE, 1.1, "R2 ablation: shuffled t+2/t+3"),
                              ("r1_mtp_anneal", BLUE, 1.2, "R1 annealed MTP")):
        x, y, _ = curve(summary, run)
        ax1.plot(x, y, color=col, linewidth=lw, label=lab, zorder=3)
    ax1.axhline(target, color=SECOND, linewidth=0.7, linestyle=(0, (3, 2)), zorder=2)
    ax1.text(0.03, ymin + 0.012, "target 3.0082 (supplied baseline)", fontsize=fs - 0.5, color=SECOND,
             va="bottom")
    ax1.set_xlim(0, 3.0)
    ax1.set_ylim(ymin, ymax)
    ax1.set_ylabel("Validation CE (nats)", fontsize=fs)
    ax1.set_xlabel("Consumed training tokens (billions)", fontsize=fs, labelpad=1)
    style(ax1, fs)
    leg = ax1.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), fontsize=fs - 0.5, frameon=True,
                     handlelength=1.4, borderpad=0.3, labelspacing=0.25)
    leg.get_frame().set_edgecolor(GRID)
    leg.get_frame().set_linewidth(0.5)
    for text in leg.get_texts():
        text.set_color(INK)
    ax1.set_title("(a) Frozen full-vocabulary validation CE", fontsize=fs + 0.5, color=INK, loc="left", pad=3)

    # (b) difference to the same-machine control after MTP is off
    eps = summary["decision_rule"]["eps"]
    x0 = 1.98
    ax2.axhspan(-eps, eps, color="#ececec", linewidth=0, zorder=0)
    ax2.axhline(0, color=INK, linewidth=0.9, zorder=2)
    ax2.axvline(COOL * TOK_PER_STEP / 1e9, color=AXIS, linewidth=0.6, zorder=0)
    for run, col, lw in (("supplied", GRAY, 0.9), ("r2_mtp_shuffled", ORANGE, 1.1), ("r1_mtp_anneal", BLUE, 1.2)):
        x, y = gap(summary, run)
        pts = [(a, b) for a, b in zip(x, y) if a >= x0]
        ax2.plot([p[0] for p in pts], [p[1] for p in pts], color=col, linewidth=lw, zorder=3)
    rule = summary["decision_rule"]
    ax2.text(2.995, rule["R2_minus_R0p"] + 0.0012, ("R2 %+.4f" % rule["R2_minus_R0p"]).replace("-", "\u2212"),
             ha="right", va="bottom",
             fontsize=fs, color=INK)
    ax2.text(2.995, rule["R1_minus_R0p"] - 0.0012, ("R1 %+.4f" % rule["R1_minus_R0p"]).replace("-", "\u2212"),
             ha="right", va="top",
             fontsize=fs, color=INK)
    ax2.text(x0 + 0.01, eps + 0.0004, "±ε = %.4f" % eps, fontsize=fs - 0.5, color=SECOND, va="bottom")
    ax2.text(COOL * TOK_PER_STEP / 1e9 + 0.015, 0.0225, "cooldown", fontsize=fs - 0.5, color=SECOND, va="top")
    ax2.set_xlim(x0, 3.0)
    ax2.set_ylim(-0.016, 0.026)
    ax2.set_ylabel("ΔCE vs R0′ (nats)", fontsize=fs)
    ax2.set_xlabel("Consumed training tokens (billions)", fontsize=fs, labelpad=1)
    style(ax2, fs)
    ax2.set_title("(b) \u0394CE vs R0\u2032 once MTP is off (\u2265 2.0B tokens)", fontsize=fs + 0.5,
                  color=INK, loc="left", pad=3)

    fig.tight_layout(pad=0.25, h_pad=0.6)
    fig.savefig(out / "fig_val_ce.pdf")
    fig.savefig(out / "fig_val_ce.png", dpi=300)
    plt.close(fig)


def slide_figures(summary, out):
    fs = 11
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": fs})
    target = summary["target_ce"]
    # full absolute curve
    fig, ax = plt.subplots(figsize=(10, 5.6))
    phases(ax, fs - 1, label_y=4.36, cool_label_y=4.45)
    for run, col, lw, lab in (("supplied", GRAY, 1.6, "Supplied baseline (other machine)"),
                              ("r0b_control_off", INK, 1.6, "R0′ control (same machine)"),
                              ("r2_mtp_shuffled", ORANGE, 2.0, "R2 ablation: shuffled t+2/t+3"),
                              ("r1_mtp_anneal", BLUE, 2.2, "R1 annealed MTP")):
        x, y, _ = curve(summary, run)
        ax.plot(x, y, color=col, linewidth=lw, label=lab)
    ax.axhline(target, color=SECOND, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.text(0.04, target + 0.02, "target 3.0082", color=SECOND, fontsize=fs - 1)
    ax.set_xlim(0, 3.0)
    ax.set_ylim(2.95, 4.5)
    ax.set_xlabel("Consumed training tokens (billions)")
    ax.set_ylabel("Frozen validation CE (nats)")
    style(ax, fs)
    ax.legend(loc="center right", frameon=False)
    fig.tight_layout()
    fig.savefig(out / "val_ce_full.png", dpi=200)
    plt.close(fig)

    # full delta curve
    fig, ax = plt.subplots(figsize=(10, 5.6))
    phases(ax, fs - 1, label_y=-0.04, cool_label_y=0.56)
    ax.axhline(0, color=INK, linewidth=1.4)
    for run, col, lw, lab in (("supplied", GRAY, 1.4, "Supplied baseline − R0′"),
                              ("r2_mtp_shuffled", ORANGE, 2.0, "R2 − R0′"),
                              ("r1_mtp_anneal", BLUE, 2.2, "R1 − R0′")):
        x, y = gap(summary, run)
        ax.plot(x, y, color=col, linewidth=lw, label=lab)
    ax.set_xlim(0, 3.0)
    ax.set_ylim(-0.05, 0.58)
    ax.set_xlabel("Consumed training tokens (billions)")
    ax.set_ylabel("Δ validation CE vs R0′ (nats)")
    style(ax, fs)
    ax.legend(loc="center right", frameon=False)
    fig.tight_layout()
    fig.savefig(out / "delta_ce_full.png", dpi=200)
    plt.close(fig)


def aux_figure(runs_dir, out):
    fs = 11
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for run, col, lab in (("r1_mtp_anneal", BLUE, "R1"), ("r2_mtp_shuffled", ORANGE, "R2 (shuffled)")):
        xs2, ys2, xs3, ys3 = [], [], [], []
        with open(Path(runs_dir) / run / "metrics.jsonl") as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("event") != "train":
                    continue
                t = r["tokens"] / 1e9
                if r.get("mtp_ce_t2") is not None and r["step"] <= T2_OFF:
                    xs2.append(t)
                    ys2.append(r["mtp_ce_t2"])
                if r.get("mtp_ce_t3") is not None and r["step"] <= T3_OFF:
                    xs3.append(t)
                    ys3.append(r["mtp_ce_t3"])
        ax.plot(xs2, ys2, color=col, linewidth=1.8, label=f"{lab}: t+2 term")
        ax.plot(xs3, ys3, color=col, linewidth=1.2, alpha=0.55, label=f"{lab}: t+3 term")
    ax.set_xlim(0, 2.05)
    ax.set_ylim(4.5, 12)
    ax.set_xlabel("Consumed training tokens (billions)")
    ax.set_ylabel("Training CE of auxiliary term (nats, sampled softmax)")
    ax.set_title("Auxiliary training terms (not comparable with validation CE)", loc="left", fontsize=fs)
    style(ax, fs)
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(out / "mtp_aux_terms.png", dpi=200)
    plt.close(fig)


def main():
    summary = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    report_figure(summary, out)
    slide_figures(summary, out)
    if len(sys.argv) > 3:
        aux_figure(sys.argv[3], out)


if __name__ == "__main__":
    main()
