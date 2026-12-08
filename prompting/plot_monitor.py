"""Plot a CSV saved by monitor.py: RAM, disk, CPU/GPU and GPU memory over time.

    python plot_monitor.py reload.csv   # reads outputs/reload.csv, writes outputs/reload.png

Shaded spans are found from the data: "loading" where the disk reads over 100 MB/s,
"generating" where the CPU is over 50% busy.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # categorical slots 1-3, in order
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def spans(mask, seconds):
    """(start, end) runs of consecutive True rows."""
    runs, start = [], None
    for on, s in zip(mask, seconds):
        if on and start is None:
            start = s
        if not on and start is not None:
            runs.append((start, s))
            start = None
    if start is not None:
        runs.append((start, seconds.iloc[-1]))
    merged = []  # join runs less than 10 s apart, so one load is one span
    for start, end in runs:
        if merged and start - merged[-1][1] < 10:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def main(name):
    path = Path(__file__).parent / "outputs" / name
    df = pd.read_csv(path)
    t = df["seconds"]
    loading = spans(df["disk read MB/s"] > 100, t)
    generating = spans(df["cpu %"] > 50, t)

    panels = [
        ("RAM (GB)", [("in use", "RAM in use GB", BLUE), ("cached", "RAM cached GB", ORANGE),
                      ("free", "RAM free GB", AQUA)]),
        ("Disk read (MB/s)", [("read", "disk read MB/s", BLUE)]),
        ("Busy (%)", [("CPU", "cpu %", BLUE), ("GPU", "GPU %", ORANGE)]),
        ("GPU memory (GB)", [("dedicated (VRAM)", "VRAM GB", BLUE), ("shared (system RAM)", "shared GPU GB", ORANGE)]),
    ]
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 9), sharex=True)
    for ax, (title, series) in zip(axes, panels):
        for start, end in loading:
            ax.axvspan(start, end, color="#b6d5f8", alpha=0.45, lw=0)
        for start, end in generating:
            ax.axvspan(start, end, color="#fbd3bd", alpha=0.6, lw=0)
        for label, column, color in series:
            ax.plot(t, df[column], color=color, lw=2, label=label)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.set_ylim(bottom=0)
        if len(series) > 1:
            ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8, labelcolor=MUTED)

    top = axes[0]
    for start, end in loading:
        top.text((start + end) / 2, top.get_ylim()[1] * 1.02, "loading", ha="center", fontsize=8, color=MUTED)
    for start, end in generating:
        top.text((start + end) / 2, top.get_ylim()[1] * 1.02, "generating", ha="center", fontsize=8, color=MUTED)
    axes[-1].set_xlabel("seconds since the monitor started", fontsize=9, color=MUTED)
    fig.suptitle(f"{path.stem}: one load and run of the local model", x=0.06, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    out = path.with_suffix(".png")
    fig.savefig(out, dpi=130, facecolor="white")
    print(out)


if __name__ == "__main__":
    main(sys.argv[1])
