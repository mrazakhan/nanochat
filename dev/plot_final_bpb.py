"""
Headline figure: final (minimum) validation bpb vs a swept quantity.

Each positional argument is <logfile>:<x-value>; extracts the min "Validation bpb"
from each log and plots min-bpb against the x values (log-scaled x by default —
built for sparsity sweeps like expert counts 1/8/16/32).

Usage:
  uv run python dev/plot_final_bpb.py logs/relu.log:1 logs/moe8.log:8 \
    logs/moe16.log:16 logs/moe32.log:32 -x "total experts" -o logs/sparsity_scaling.png
"""
import argparse
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
BPB_RE = re.compile(r"Validation bpb:\s*([0-9.]+)")


def min_bpb(path):
    vals = []
    with open(path) as f:
        for line in f:
            m = BPB_RE.search(ANSI_RE.sub("", line))
            if m:
                vals.append(float(m.group(1)))
    if not vals:
        raise SystemExit(f"No 'Validation bpb' lines found in {path}")
    return min(vals)


def main():
    parser = argparse.ArgumentParser(description="Plot min validation bpb vs a swept value")
    parser.add_argument("points", nargs="+", help="specs as <logfile>:<x-value>")
    parser.add_argument("-x", "--xlabel", default="swept value")
    parser.add_argument("--linear-x", action="store_true", help="linear instead of log x-axis")
    parser.add_argument("-o", "--output", default="logs/final_bpb.png")
    args = parser.parse_args()

    xs, ys = [], []
    print(f"{'x':>10} {'min bpb':>10}")
    for spec in args.points:
        path, _, xval = spec.rpartition(":")
        x = float(xval)
        y = min_bpb(path)
        xs.append(x)
        ys.append(y)
        print(f"{x:>10g} {y:>10.4f}")

    order = sorted(range(len(xs)), key=lambda i: xs[i])
    xs, ys = [xs[i] for i in order], [ys[i] for i in order]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(xs, ys, color="#4269d0", linewidth=2, marker="o", markersize=7)
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.4f}", (x, y), xytext=(0, -14), textcoords="offset points",
                    ha="center", fontsize=8, color="#334155")
    if not args.linear_x:
        ax.set_xscale("log", base=2)
        ax.set_xticks(xs)
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel(args.xlabel)
    ax.set_ylabel("minimum validation bits per byte")
    ax.set_title("Final quality vs swept value (matched active compute)")
    ax.grid(True, color="#e2e8f0", linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
