#!/usr/bin/env python3
"""g5_gain.py — same-session kernel A/B from g5_matrix.sh output.

Usage: g5_gain.py <base_p1.csv> <base_p2.csv> <exp_p1.csv> <exp_p2.csv> [label]
Reports, per thread count (W1 decode n=64): med±iqr per pass, pooled median,
gain of exp over base (%), pass-agreement guard (<5 %), and whether GEN_TOKENS
are identical within each variant and between variants. A deliberately
non-bit-exact variant (e.g. --fast) MAY differ — that is reported, not flagged.
Gain is only meaningful for variants measured interleaved under the same
thermal conditions (g5_matrix.sh); never compare against a day-old baseline.
"""
import csv, statistics, sys

def load(path):
    cells = {}
    with open(path) as f:
        for row in csv.reader(f):
            if not row or row[0] == "cell":
                continue
            gt = ",".join(row[5:])
            n = len(row) - 5
            ms = float(row[3])
            cells.setdefault(row[0], []).append((n * 1000.0 / ms if ms else 0.0, gt))
    return cells

def med_iqr(vals):
    v = sorted(vals); n = len(v)
    lo = statistics.median(v[: n // 2]) if n >= 4 else v[0]
    hi = statistics.median(v[(n + 1) // 2 :]) if n >= 4 else v[-1]
    return statistics.median(v), hi - lo

def toks(cells, c):
    return {gt for _, gt in cells[c]}

def main():
    if len(sys.argv) < 5:
        print(__doc__); sys.exit(2)
    b1, b2, x1, x2 = (load(p) for p in sys.argv[1:5])
    label = sys.argv[5] if len(sys.argv) > 5 else "exp"
    print(f"--- kernel A/B: {label} vs base (W1 decode n=64, interleaved cooled passes) ---")
    print("t    base p1 (med±iqr)  base p2 (med±iqr) | exp p1 (med±iqr)   exp p2 (med±iqr)  | pooled gain  guards")
    for t in (1, 2, 4):
        c = f"W1-t{t}"
        bm1, bi1 = med_iqr([r[0] for r in b1[c]]); bm2, bi2 = med_iqr([r[0] for r in b2[c]])
        xm1, xi1 = med_iqr([r[0] for r in x1[c]]); xm2, xi2 = med_iqr([r[0] for r in x2[c]])
        bp = statistics.median([r[0] for r in b1[c]] + [r[0] for r in b2[c]])
        xp = statistics.median([r[0] for r in x1[c]] + [r[0] for r in x2[c]])
        gain = (xp / bp - 1.0) * 100.0
        bd = abs(bm1 - bm2) / min(bm1, bm2); xd = abs(xm1 - xm2) / min(xm1, xm2)
        bt = toks(b1, c) | toks(b2, c); xt = toks(x1, c) | toks(x2, c)
        drift_ok = bd < 0.05 and xd < 0.05
        same = (len(bt) == 1 and len(xt) == 1 and bt == xt)
        g = "OK" if drift_ok else "DRIFT>5%"
        s = "toks=identical" if same else ("toks=DIFFER" if (len(bt) == 1 and len(xt) == 1) else "toks=UNSTABLE")
        print(f"{t}    {bm1:6.1f}±{bi1:4.1f}      {bm2:6.1f}±{bi2:4.1f}     | "
              f"{xm1:6.1f}±{xi1:4.1f}       {xm2:6.1f}±{xi2:4.1f}      | "
              f"{xp:6.1f}/{bp:6.1f} = {gain:+5.1f}%  {g} {s}")

if __name__ == "__main__":
    main()
