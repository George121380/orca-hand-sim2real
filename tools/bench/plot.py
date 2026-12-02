"""Figures for the README: step response and tracking bandwidth of the 16 finger servos.

    python plot.py            reads data/raw + data/report.json, writes ../../docs/media/actuator_*.png
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analyze import load  # noqa: E402

HERE = Path(__file__).parent
OUT = HERE.parents[1] / "docs/media"
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
                     "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white"})


def first_full_stroke(r):
    a = r["segments"]["stroke"]
    t, tgt, pos = a[:, 1], a[:, 2], a[:, 3]
    ch = [i for i in range(1, len(a)) if tgt[i] != tgt[i - 1]]
    i0 = ch[0]
    i1 = ch[1] if len(ch) > 1 else len(a)
    return t[i0:i1] - t[i0], tgt[i0:i1], pos[i0:i1], pos[i0 - 1]


def step_figure(raw, report):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    r = load(raw / "joint_06.npz")
    tt, tgt, pos, start = first_full_stroke(r)
    ax1.plot(np.r_[-0.05, 0, tt], np.r_[start, tgt[0], tgt], color=ORANGE, lw=2, drawstyle="steps-post")
    ax1.plot(tt, pos, color=BLUE, lw=2)
    ax1.set_xlim(-0.05, 0.9)
    ax1.set_xlabel("time after command (s)")
    ax1.set_ylabel("encoder ticks")
    ax1.set_title("One full stroke (servo 6, pinky PIP)", loc="left")
    st = report["6"]["stroke"][0]
    ax1.annotate(f"dead time {st['dead_ms']:.0f} ms", xy=(st["dead_ms"] / 1e3, start + 5), xytext=(0.12, start + 230),
                 color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    mid = 0.5 * (start + tgt[0])
    k = int(np.argmin(np.abs(pos - mid)))
    ax1.annotate(f"peak {st['vpeak']:.0f} ticks/s", xy=(tt[k], pos[k]), xytext=(tt[k] + 0.12, pos[k] - 150), color=INK,
                 arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax1.text(0.02, tgt[0] - 30, "command", color=INK2, va="top")
    ax1.text(0.62, 0.5 * (start + tgt[0]), "measured", color=INK2)
    for p in sorted(raw.glob("joint_*.npz")):
        tt, tgt, pos, start = first_full_stroke(load(p))
        ax2.plot(tt, (pos - start) / (tgt[0] - start), color=BLUE, lw=1.2, alpha=0.45)
    ax2.axhline(1, color=INK2, lw=0.8, ls="--")
    ax2.text(0.02, 0.66, "abduction\n(shorter travel)", color=INK2)
    ax2.text(0.58, 0.45, "flexion", color=INK2)
    ax2.set_xlim(-0.02, 0.9)
    ax2.set_ylim(-0.05, 1.1)
    ax2.set_xlabel("time after command (s)")
    ax2.set_ylabel("fraction of the step")
    ax2.set_title("All 16 finger servos, 80 % stroke", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "actuator_step.png")


def bandwidth_figure(report):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    for amp, color, freqs in ((60, BLUE, (1, 2, 3, 4, 6)), (150, ORANGE, (1, 2))):
        g = np.array([[report[s]["sine"][f"sine_a{amp}_f{f}"]["gain"] for f in freqs] for s in report])
        lag = np.array([[report[s]["sine"][f"sine_a{amp}_f{f}"]["lag_ms"] * 360e-3 * f for f in freqs] for s in report])
        for ax, y in ((ax1, g), (ax2, lag)):
            med = np.median(y, 0)
            ax.errorbar(freqs, med, yerr=[med - y.min(0), y.max(0) - med], color=color, lw=2, marker="o", ms=6, capsize=3)
        ax1.text(freqs[-1] * 1.06, np.median(g, 0)[-1], f"±{amp} ticks", color=INK, va="center")
    ax1.set_xscale("log")
    ax1.set_xticks([1, 2, 3, 4, 6], ["1", "2", "3", "4", "6"])
    ax1.set_xlim(0.85, 9)
    ax1.set_ylim(0, 1.05)
    ax1.set_xlabel("sine frequency (Hz)")
    ax1.set_ylabel("tracked amplitude / commanded")
    ax1.set_title("Tracking gain (median, min-max of 16 servos)", loc="left")
    ax2.set_xscale("log")
    ax2.set_xticks([1, 2, 3, 4, 6], ["1", "2", "3", "4", "6"])
    ax2.set_xlim(0.85, 9)
    ax2.set_xlabel("sine frequency (Hz)")
    ax2.set_ylabel("phase lag (deg)")
    ax2.set_title("Phase lag", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "actuator_bandwidth.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rep = json.load(open(HERE / "data/report.json"))
    step_figure(HERE / "data/raw", rep)
    bandwidth_figure(rep)
    print("wrote", OUT / "actuator_step.png", OUT / "actuator_bandwidth.png")
