"""Reads the benchmark CSV, prints a table of medians and draws the chart.

    python3 scripts/plot_results.py
    python3 scripts/plot_results.py results/test.csv results/test.png
"""
import csv
import statistics
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")               # save to a file, no window needed
import matplotlib.pyplot as plt

csv_path = sys.argv[1] if len(sys.argv) > 1 else "results/benchmark.csv"
png_path = sys.argv[2] if len(sys.argv) > 2 else "results/runtime.png"

# Column value in the CSV -> name on the chart, color
VERSIONS = {
    "cpu_1thread": ("CPU, 1 thread", "#257de0"),
    "cpu_openmp": ("CPU, OpenMP", "#f47230"),
    "gpu": ("GPU, loop only", "#00b894"),
}

# ---- Collect the runs for each version and size ----
loop = defaultdict(list)            # (version, size) -> list of loop times
transfer = defaultdict(list)
steps = set()
with open(csv_path) as f:
    for row in csv.DictReader(f):
        key = (row["version"], int(row["size"]))
        loop[key].append(float(row["loop_ms"]))
        transfer[key].append(float(row["transfer_ms"]))
        steps.add(int(row["steps"]))

sizes = sorted({size for _, size in loop})
runs = len(next(iter(loop.values())))
loop_med = {key: statistics.median(times) for key, times in loop.items()}

# GPU total: add loop + transfer for each run first, then take the median
total_med = {
    size: statistics.median(a + b for a, b in zip(loop["gpu", size], transfer["gpu", size]))
    for size in sizes
}

# ---- Print a table that can be pasted into the README ----
print(f"Median of {runs} runs, {', '.join(map(str, sorted(steps)))} steps\n")
print("| Grid size | Version | Time (ms) | Speedup vs. 1 thread | Speedup vs. OpenMP | Fastest to slowest run (ms) |")
print("|---|---|---|---|---|---|")
for size in sizes:
    base, omp = loop_med["cpu_1thread", size], loop_med["cpu_openmp", size]
    for version, (name, _) in VERSIONS.items():
        t, times = loop_med[version, size], loop[version, size]
        print(f"| {size} x {size} | {name} | {t:.1f} | {base / t:.1f}x | {omp / t:.1f}x "
              f"| {min(times):.1f} to {max(times):.1f} |")
    t = total_med[size]
    print(f"| {size} x {size} | GPU, loop + transfers | {t:.1f} | {base / t:.1f}x | {omp / t:.1f}x | |")

# ---- Draw the chart ----
INK, MUTED, GRID = "#191919", "#666666", "#e1e0d9"
plt.rcParams["font.family"] = "sans-serif"
fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
positions = range(len(sizes))

for version, (name, color) in VERSIONS.items():
    times = [loop_med[version, size] for size in sizes]
    ax.plot(positions, times, color=color, linewidth=2, marker="o", markersize=8,
            markeredgecolor="white", markeredgewidth=1.5, label=name)
    ax.annotate(name, (len(sizes) - 1, times[-1]), xytext=(12, 0),
                textcoords="offset points", va="center", color=INK, fontsize=10)
    for x, t in zip(positions, times):
        text = f"{t / 1000:.1f} s" if t >= 1000 else f"{t:.0f} ms"
        above = version != "gpu"    # GPU labels go below, so they never cover OpenMP's
        ax.annotate(text, (x, t), xytext=(0, 9 if above else -9), textcoords="offset points",
                    ha="center", va="bottom" if above else "top", color=MUTED, fontsize=9,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1), zorder=1.5)

ax.set_yscale("log")                # times range from milliseconds to many seconds
ax.yaxis.set_major_formatter(
    lambda ms, _: f"{ms / 1000:g} s" if ms >= 1000 else f"{ms:g} ms")
ax.margins(y=0.14)
ax.set_xlim(-0.25, len(sizes) - 1 + 0.75)
ax.set_xticks(positions, [f"{s} x {s}" for s in sizes])
ax.set_xlabel("Grid size", color=MUTED)
ax.set_ylabel("Time for the loop (log scale)", color=MUTED)
ax.set_title(f"2D heat solver: time for {max(steps)} steps, median of {runs} runs\n",
             loc="left", color=INK, fontsize=12, fontweight="bold")
ax.grid(axis="y", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.tick_params(colors=MUTED, length=0, which="both")
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)

fig.tight_layout()
fig.savefig(png_path, facecolor="white")
print(f"\nChart saved to {png_path}")