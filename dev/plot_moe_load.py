"""
Plot MoE expert-load balance from base_train logs.

Parses lines of the form (produced by the Session 3 logging hook):
  Step 00100 | moe_load L2: [0.13, 0.12, ...]

Produces, per log file: routing entropy over training (top panel, one line per
MoE layer) and the final per-expert load of the last-logged step (bottom panel).
Healthy top-k routing => entropy near uniform, final loads near k/n_experts.

Usage:
  uv run python dev/plot_moe_load.py logs/moe8.log [logs/moe8_auxfree.log ...] -o logs/moe_load.png
"""
import argparse
import math
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
LOAD_RE = re.compile(r"Step\s+(\d+)\s*\|\s*moe_load\s+L(\d+):\s*\[([^\]]*)\]")

COLORS = ["#4269d0", "#efb118", "#3ca951", "#ff725c", "#a463f2", "#97bbf5"]


def parse_log(path):
    """Returns {layer: [(step, [loads...]), ...]}"""
    layers = {}
    with open(path) as f:
        for line in f:
            m = LOAD_RE.search(ANSI_RE.sub("", line))
            if m:
                step, layer = int(m.group(1)), int(m.group(2))
                loads = [float(v) for v in m.group(3).split(",") if v.strip()]
                layers.setdefault(layer, []).append((step, loads))
    if not layers:
        raise SystemExit(f"No 'moe_load' lines found in {path}")
    return layers


def entropy(loads):
    p = [v / sum(loads) for v in loads if v > 0]
    return -sum(v * math.log(v) for v in p)


def main():
    parser = argparse.ArgumentParser(description="Plot MoE expert load balance from logs")
    parser.add_argument("logs", nargs="+", help="log files with moe_load lines")
    parser.add_argument("-o", "--output", default="logs/moe_load.png")
    args = parser.parse_args()

    n = len(args.logs)
    fig, axes = plt.subplots(2, n, figsize=(7 * n, 8), squeeze=False)

    for col, path in enumerate(args.logs):
        layers = parse_log(path)
        n_exp = len(next(iter(layers.values()))[0][1])
        uniform_h = math.log(n_exp)

        ax = axes[0][col]
        for li, (layer, series) in enumerate(sorted(layers.items())):
            steps = [s for s, _ in series]
            ents = [entropy(l) for _, l in series]
            ax.plot(steps, ents, color=COLORS[li % len(COLORS)], linewidth=2, label=f"layer {layer}")
        ax.axhline(uniform_h, color="#94a3b8", linestyle="--", linewidth=1)
        ax.annotate("uniform", (0, uniform_h), xytext=(4, 4), textcoords="offset points",
                    fontsize=8, color="#64748b")
        ax.set_title(f"{path} — routing entropy (higher = balanced)", fontsize=10)
        ax.set_xlabel("training step")
        ax.set_ylabel("entropy (nats)")
        ax.grid(True, color="#e2e8f0", linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)

        ax = axes[1][col]
        last_layer, series = sorted(layers.items())[-1]
        final_loads = series[-1][1]
        ax.bar(range(len(final_loads)), final_loads, color="#4269d0", width=0.7)
        ax.axhline(sum(final_loads) / len(final_loads), color="#94a3b8", linestyle="--", linewidth=1)
        ax.set_title(f"final per-expert load (layer {last_layer}, step {series[-1][0]})", fontsize=10)
        ax.set_xlabel("expert")
        ax.set_ylabel("fraction of tokens")
        ax.grid(True, axis="y", color="#e2e8f0", linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
