"""Draw the paper's result figures from the result files.

  figures/fig_length.pdf  Long-Log track: controlled-question accuracy vs. log length
  figures/fig_time.pdf    Audio track: accuracy per quarter of the hour
Usage: python benchmark/plot.py
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
LENGTHS = [5, 15, 60, 240, 480]
TOOL, FULL = "#D62728", "#7F7F7F"     # tool = red, full log = grey, as in the slides

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42,                  # TrueType, not Type 3
})


def read(path):
    return [json.loads(line) for line in open(ROOT / path)]


def acc(rows):
    return 100 * sum(r["correct"] for r in rows) / len(rows)


def label_points(ax, xs, ys, color, above):
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.0f}", (x, y), xytext=(0, 4 if above else -9),
                    textcoords="offset points", ha="center", fontsize=6.5, color=color)


def fig_length():
    rows = [r for r in read("results/qa_long_log.jsonl") if r["type"].startswith("c_")]
    fig, ax = plt.subplots(figsize=(3.25, 2.1))
    for method, name, color, above in [("sql", "Tool", TOOL, True), ("full", "Full log", FULL, False)]:
        ys = [acc([r for r in rows if r["method"] == method and r["minutes"] == m]) for m in LENGTHS]
        ax.plot(LENGTHS, ys, marker="o", ms=4, lw=1.6, color=color, label=name)
        label_points(ax, LENGTHS, ys, color, above)
    ax.set_xscale("log")
    ax.set_xticks(LENGTHS, [str(m) for m in LENGTHS])
    ax.minorticks_off()
    ax.set_xlabel("Log length (minutes)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", lw=0.4, alpha=0.4)
    ax.legend(loc="center right", frameon=False)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_length.pdf")


def fig_time():
    rows = read("results/qa_audio.jsonl")
    quarters = range(4)
    xs = [7.5, 22.5, 37.5, 52.5]
    fig, ax = plt.subplots(figsize=(3.25, 2.1))
    for method, log, name, color, style in [
            ("sql", "truth", "Tool, ground truth", TOOL, "-"),
            ("sql", "panns", "Tool, detected", TOOL, "--"),
            ("full", "truth", "Full log, ground truth", FULL, "-"),
            ("full", "panns", "Full log, detected", FULL, "--")]:
        sel = [r for r in rows if r["method"] == method and r["log"] == log]
        ys = [acc([r for r in sel if (r["second"] - 1) // 900 == q]) for q in quarters]
        ax.plot(xs, ys, marker="o", ms=3.5, lw=1.4, ls=style, color=color, label=name,
                mfc=color if style == "-" else "white")
    ax.set_xticks(xs, ["0–15", "15–30", "30–45", "45–60"])
    ax.set_xlabel("Minutes into the recording")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", lw=0.4, alpha=0.4)
    ax.legend(loc="lower center", ncol=2, frameon=False, columnspacing=1.0, handlelength=2.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_time.pdf")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    fig_length()
    fig_time()
    print("wrote", *sorted(p.name for p in OUT.glob("fig_*.pdf")))
