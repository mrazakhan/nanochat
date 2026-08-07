"""
Plot max attention-logit magnitudes over training (Session 5 instrumentation).

Parses lines of the form:
  Step 00100 | max_attn_logit L2: 34.71

One panel per log file; one line per layer. Use to compare drift without QK-norm
vs the pinned ceiling under QK-clip.

Usage:
  uv run python dev/plot_attn_logits.py logs/nonorm.log logs/clip60.log -o logs/attn_logits.png
"""
import argparse
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
LOGIT_RE = re.compile(r"Step\s+(\d+)\s*\|\s*max_attn_logit\s+L(\d+):\s*([0-9.eE+-]+)")

COLORS = ["#4269d0", "#efb118", "#3ca951", "#ff725c", "#a463f2", "#97bbf5"]


def parse_log(path):
    layers = {}
    with open(path) as f:
        for line in f:
            m = LOGIT_RE.search(ANSI_RE.sub("", line))
            if m:
                layers.setdefault(int(m.group(2)), []).append((int(m.group(1)), float(m.group(3))))
    if not layers:
        raise SystemExit(f"No 'max_attn_logit' lines found in {path}")
    return layers


def main():
    parser = argparse.ArgumentParser(description="Plot max attention logits from logs")
    parser.add_argument("logs", nargs="+")
    parser.add_argument("--tau", type=float, default=None, help="draw the clip threshold line")
    parser.add_argument("-o", "--output", default="logs/attn_logits.png")
    args = parser.parse_args()

    n = len(args.logs)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 4.5), squeeze=False)
    for col, path in enumerate(args.logs):
        ax = axes[0][col]
        for li, (layer, series) in enumerate(sorted(parse_log(path).items())):
            steps, vals = zip(*series)
            ax.plot(steps, vals, color=COLORS[li % len(COLORS)], linewidth=2, label=f"layer {layer}")
        if args.tau is not None:
            ax.axhline(args.tau, color="#ff725c", linestyle="--", linewidth=1)
            ax.annotate(f"τ = {args.tau:g}", (0, args.tau), xytext=(4, 4),
                        textcoords="offset points", fontsize=8, color="#ff725c")
        ax.set_title(path, fontsize=10)
        ax.set_xlabel("training step")
        ax.set_ylabel("max attention logit")
        ax.grid(True, color="#e2e8f0", linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
