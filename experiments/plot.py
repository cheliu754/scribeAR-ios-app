#!/usr/bin/env python3
# /// script
# dependencies = ["matplotlib==3.8.0"]
# ///
"""Draw figures/ from data/."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
NOISE = [("t1_clean", "Clean"), ("t2_snr20", "20 dB"), ("t2_snr10", "10 dB"), ("t2_snr05", "5 dB"), ("t2_snr00", "0 dB")]
LONG = [("t1_long", "Clean"), ("t2_long_snr10", "10 dB")]

plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "text.color": INK,
                     "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": MUTED})

wer = {}
for row in csv.DictReader(open(HERE / "data/wer.csv")):
    if row["wer_percent"]:
        wer[row["experiment"], row["variant"], row["condition"]] = float(row["wer_percent"])


def style(ax, axis="y"):
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_locator(MaxNLocator(6, steps=[1, 2, 5, 10]))
    ax.spines[["top", "right", "left" if axis == "y" else "bottom"]].set_visible(False)
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def lines(ax, experiment, series, conditions):
    """One line per variant; the value is written at its right end."""
    ends = []
    for variant, label, color in series:
        points = [(x, wer[experiment, variant, key]) for x, (key, _) in enumerate(conditions)
                  if (experiment, variant, key) in wer]
        ax.plot(*zip(*points), color=color, linewidth=2, marker="o", markersize=8, markeredgecolor="white",
                markeredgewidth=1.5, label=label, solid_capstyle="round", clip_on=False)
        ends.append(points[-1])
    span = max(y for _, y in ends)
    previous = -span
    for x, y in sorted(ends, key=lambda end: end[1]):
        place = max(y, previous + span * 0.07)
        ax.annotate(f"{y:.1f}%", (x, y), (x + 0.13, place), va="center", color=INK, fontsize=11)
        previous = place
    ax.set_xticks(range(len(conditions)), [name for _, name in conditions])
    ax.set_xlim(-0.2, len(conditions) - 0.45)
    ax.set_ylim(0)
    ax.yaxis.set_major_formatter("{x:.0f}%")
    style(ax)


def columns(ax, experiment, series, conditions):
    width = 0.8 / len(series)
    for i, (variant, label, color) in enumerate(series):
        for x, (key, _) in enumerate(conditions):
            value, left = wer[experiment, variant, key], x + (i - (len(series) - 1) / 2) * width
            ax.bar(left, value, width * 0.8, color=color, label=label if x == 0 else None)
            ax.annotate(f"{value:.1f}%", (left, value), (0, 3), textcoords="offset points", ha="center", fontsize=10)
    ax.set_xticks(range(len(conditions)), [name for _, name in conditions])
    ax.yaxis.set_major_formatter("{x:.0f}%")
    style(ax)


def save(figure, name, title, subtitle, handles=None):
    height = figure.get_figheight()
    figure.text(0.02, 1 - 0.18 / height, title, fontsize=15, fontweight="bold", va="top")
    figure.text(0.02, 1 - 0.50 / height, subtitle, fontsize=11, color=MUTED, va="top")
    if handles:
        figure.legend(*handles, loc="upper left", bbox_to_anchor=(0.012, 1 - 0.72 / height), ncols=4, frameon=False,
                      handlelength=1.4, columnspacing=1.8)
    figure.tight_layout(rect=(0, 0, 1, 1 - (1.10 if handles else 0.8) / height))
    figure.savefig(HERE / f"figures/{name}.png", dpi=200, facecolor="white")
    plt.close(figure)


# 1. The two faults in the original Whisper front end
figure, ax = plt.subplots(figsize=(8, 3.2))
rows = [("Both fixed", 0), ("Fourier transform fixed", 100), ("Prompt tokens fixed", 100), ("Original", 100)]
ax.barh([name for name, _ in rows], [value for _, value in rows], height=0.45, color=BLUE)
for y, (_, value) in enumerate(rows):
    ax.annotate(f"{value}%", (value, y), (5, 0), textcoords="offset points", va="center")
ax.set_xlim(0, 108)
ax.xaxis.set_major_formatter("{x:.0f}%")
ax.tick_params(axis="y", labelcolor=INK)
style(ax, "x")
save(figure, "1_whisper_faults", "Whisper wrote nothing useful until both faults were fixed",
     "Word error rate, 3 clean recordings (61 words), large-v3 on a Mac")

# 2. Segmentation
series = [("new (4 dB, longer context)", "New segmentation", BLUE), ("old (9 dB)", "First version", ORANGE),
          ("none (30 s windows)", "Fixed 30 s windows", AQUA)]
figure, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.8), width_ratios=[1.5, 1])
lines(left, "segmentation", series, NOISE)
columns(right, "segmentation", series, LONG)
left.set_title("Short sentences", loc="left", fontsize=11, color=INK)
right.set_title("Recordings of about 2.5 minutes", loc="left", fontsize=11, color=INK)
save(figure, "2_segmentation", "Keeping quiet speech cut errors at 0 dB noise from 44% to 11%",
     "Word error rate by noise level (speech louder than noise by the given amount), large-v3",
     left.get_legend_handles_labels())

# 3. Noise reduction
series = [("none", "No noise reduction", BLUE), ("DeepFilterNet3", "DeepFilterNet3", ORANGE),
          ("Wiener filter", "Wiener filter", AQUA)]
figure, ax = plt.subplots(figsize=(8, 4.6))
lines(ax, "noise reduction", series, [c for c in NOISE if c[0] != "t2_snr20"])
save(figure, "3_noise_reduction", "Cleaning the audio first did not help Whisper",
     "Word error rate by noise level, large-v3, no segmentation", ax.get_legend_handles_labels())

# 4. large-v3 against turbo
series = [("large-v3-turbo", "large-v3-turbo", BLUE), ("large-v3", "large-v3", ORANGE)]
figure, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.6), width_ratios=[1.5, 1], sharey=True)
columns(left, "model", series, NOISE)
columns(right, "model", series, LONG)
left.set_title("Short sentences", loc="left", fontsize=11, color=INK)
right.set_title("Recordings of about 2.5 minutes", loc="left", fontsize=11, color=INK)
save(figure, "4_large_vs_turbo", "The smaller turbo model is almost as accurate as large-v3",
     "Word error rate by noise level, new segmentation", left.get_legend_handles_labels())

# 5. Smaller weights
series = [("turbo, Core AI FP16", "16-bit", BLUE), ("turbo, Core AI INT8", "8-bit", ORANGE),
          ("turbo, Core AI INT4", "4-bit", AQUA)]
sizes = {row["variant"]: float(row["size_mb"]) for row in csv.DictReader(open(HERE / "data/models.csv"))}
figure, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.6), width_ratios=[1, 1.3])
for x, (variant, label, color) in enumerate(series):
    left.bar(x, sizes[variant], 0.45, color=color)
    left.annotate(f"{sizes[variant]:,.0f}", (x, sizes[variant]), (0, 3), textcoords="offset points", ha="center")
left.set_xticks(range(3), [label for _, label, _ in series])
left.set_ylim(0, 1800)
left.yaxis.set_major_formatter("{x:,.0f}")
style(left)
columns(right, "runtime", series, [("t2_snr05", "5 dB"), ("t2_snr00", "0 dB")])
left.set_title("Model size (MB)", loc="left", fontsize=11, color=INK)
right.set_title("Word error rate in noise", loc="left", fontsize=11, color=INK)
save(figure, "5_quantization", "8-bit weights halve the model without a measurable loss; 4-bit doubles the errors",
     "large-v3-turbo running in Core AI on a Mac", right.get_legend_handles_labels())
