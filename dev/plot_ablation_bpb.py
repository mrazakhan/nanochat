"""
Plot validation-bpb learning curves from base_train log files.

Extracts lines like "Step 00100 | Validation bpb: 2.123456" (ANSI color codes
and other log noise are filtered out) and overlays one curve per log file.

Usage:
  uv run python dev/plot_ablation_bpb.py logs/relu.log:relu2 logs/gelu.logs:gelu -o logs/activation_bpb.png

Each positional argument is <logfile>:<label>; -o sets the output image.
"""
import argparse
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
BPB_RE = re.compile(r"Step\s+(\d+)\s*\|\s*Validation bpb:\s*([0-9.]+)")

# Colorblind-safe pair (blue/orange); extend if more arms are compared
COLORS = ["#4269d0", "#efb118", "#3ca951", "#ff725c"]


def parse_log(path):
    steps, bpbs = [], []
    with open(path) as f:
        for line in f:
            m = BPB_RE.search(ANSI_RE.sub("", line))
            if m:
                steps.append(int(m.group(1)))
                bpbs.append(float(m.group(2)))
    if not steps:
        raise SystemExit(f"No 'Validation bpb' lines found in {path}")
    return steps, bpbs


def main():
    parser = argparse.ArgumentParser(description="Plot validation bpb curves from training logs")
    parser.add_argument("logs", nargs="+", help="log specs as <logfile>:<label>")
    parser.add_argument("-o", "--output", default="logs/ablation_bpb.png", help="output image path")
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(8, 5))
    print(f"{'arm':<12} {'final bpb':>10} {'min bpb':>10}")
    for i, spec in enumerate(args.logs):
        path, _, label = spec.rpartition(":")
        if not path:  # no label given
            path, label = label, label
        steps, bpbs = parse_log(path)
        color = COLORS[i % len(COLORS)]
        ax.plot(steps, bpbs, color=color, linewidth=2, label=label)
        # Direct label at the curve's end, in the series color
        ax.annotate(f"{label}  {bpbs[-1]:.4f}", (steps[-1], bpbs[-1]),
                    xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=color)
        print(f"{label:<12} {bpbs[-1]:>10.4f} {min(bpbs):>10.4f}")

    ax.set_xlabel("training step")
    ax.set_ylabel("validation bits per byte")
    ax.set_title("Validation bpb vs training step (matched token budget)")
    ax.grid(True, color="#e2e8f0", linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=0.12)  # room for the end labels
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
