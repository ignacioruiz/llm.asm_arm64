#!/usr/bin/env python3
"""prof_chart.py — charts from asm-llm-prof CSV output (reusable for any
project instrumented with aarch64/prof.s).

Input: one or more CSVs (stderr of the prof binary), each tagged with a label.
Output (in --outdir):
  prof_shares.png/svg  — ONE figure, two panels: (top) stacked bars, % of
                        instrumented decode time per phase, one bar per label;
                        (bottom) us per phase invocation, one bar group per
                        label. Needs the "[asm-llm] decode : N tok in X ms"
                        line in each CSV for the wall time.

Usage:
  prof_chart.py --outdir golden/prof label1=decode_t1.csv label2=decode_t2.csv
"""
import argparse
import csv
import os
import re
from collections import OrderedDict

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit("matplotlib missing: pip install matplotlib")

WALL_KEY = "wall_ms"   # parsed from the [asm-llm] decode line in the CSV


def parse(path):
    """-> (OrderedDict phase->(ns, calls), decode_wall_ns or None)"""
    phases = OrderedDict()
    wall = None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("[asm-llm] decode"):
                # "decode : 64 tok in 1227.00 ms" (the engine prints a space before ms;
                # the old token scan required "1227.00ms" and never matched)
                m = re.search(r"decode\s*:\s*\d+\s+tok\s+in\s+([0-9.]+)\s*ms", line)
                if m:
                    wall = float(m.group(1)) * 1e6  # -> ns
            elif line.startswith("decode:") and not line.startswith("#"):
                parts = line.split(",")
                name = parts[0].split(":", 1)[1]
                phases[name] = (int(parts[1]), int(parts[2]))
    return phases, wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--title", default="asm-llm-prof decode phase shares")
    ap.add_argument("inputs", nargs="+", help="label=csv pairs")
    args = ap.parse_args()

    series = OrderedDict()
    for spec in args.inputs:
        label, _, path = spec.partition("=")
        if not path:
            path, label = label, os.path.basename(spec)
        phases, wall = parse(path)
        series[label] = (phases, wall)
        if wall is None:
            print(f"warn: no decode wall line in {path}")

    # aggregate phases across labels (union, ordered by first appearance)
    all_phases = []
    for phases, _ in series.values():
        for p in phases:
            if p not in all_phases:
                all_phases.append(p)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9))
    colors = plt.cm.tab20.colors

    # --- 1. stacked % shares (normalize by measured phase sum) ---
    labels = list(series.keys())
    y = list(range(len(labels)))
    left = [0.0] * len(labels)
    for i, phase in enumerate(all_phases):
        fracs = []
        for lab in labels:
            phases, _ = series[lab]
            tot = sum(v[0] for v in phases.values()) or 1
            fracs.append(phases.get(phase, (0, 0))[0] / tot * 100.0)
        ax1.barh(y, fracs, left=left, color=colors[i % 20], label=phase, height=0.55)
        for j, f in enumerate(fracs):
            if f >= 4.0:
                ax1.text(left[j] + f / 2, y[j], f"{f:.0f}%", va="center",
                         ha="center", fontsize=7, color="black")
        left = [a + b for a, b in zip(left, fracs)]
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlabel("% of instrumented decode time")
    ax1.set_title(args.title)
    ax1.legend(fontsize=7, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.28))

    # --- 2. us/token per phase ---
    x = list(range(len(all_phases)))
    width = 0.8 / len(labels)
    for k, lab in enumerate(labels):
        phases, wall = series[lab]
        vals = [phases.get(p, (0, 1))[0] / max(phases.get(p, (0, 1))[1], 1) / 1e3
                for p in all_phases]
        ax2.bar([i + k * width for i in x], vals, width, label=lab,
                color=colors[(k * 3) % 20])
    ax2.set_xticks([i + width * (len(labels) - 1) / 2 for i in x])
    ax2.set_xticklabels(all_phases, rotation=45, ha="right", fontsize=8)
    ax2.set_ylabel("us per phase invocation")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    for ext in ("png", "svg"):
        out = os.path.join(args.outdir, f"prof_shares.{ext}")
        fig.savefig(out, dpi=150)
        print("wrote", out)


if __name__ == "__main__":
    main()
