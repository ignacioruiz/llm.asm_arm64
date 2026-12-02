#!/usr/bin/env python3
"""g5_stats.py — uncertainty for the G5 ratio from g5_host_session.sh output.

The ratio engine/llama has TWO measured parts. Uncertainty comes from engine
run-to-run spread, from llama-bench run-to-run spread (two runs 3 min apart
differed by 3 %), and from thermal drift between passes. This tool quantifies
all three instead of quoting a single median:

  * per pass k:  ratio_k = median(engine runs in pass k) / llama_bench(pass k)
    -> a PAIRED ratio at one thermal state (passes whose llama file is missing
       fall back to the standalone --llama runs, if any)
  * pooled bootstrap (B resamples): engine runs resampled non-parametrically
    over ALL passes; llama drawn as (random llama run) + N(0, sd/sqrt(7)) --
    llama-bench reports mean+-sd over 7 reps. -> 95 % CI of the ratio and
    P(ratio >= threshold).

Usage: g5_stats.py <outdir> <prefix> [--variants dflt fast] [--llama run.csv ...]
                        [--bw 1.2611] [--boot 10000] [--seed 12345] [--passes 1 2 3]
  engine: <outdir>/<prefix>_<variant>_pass<k>.csv   (auto-discovered)
  llama : <outdir>/<prefix>_llama_pass<k>.csv        (auto-discovered, optional)
          plus any --llama CSVs (headerless llama-bench -o csv rows)
  --passes k ...: only those pass numbers (engine AND llama), e.g. to analyse one
          session separately from a control pass measured in another boot.
  --bw F: normalization multiplier. Default 1.2611 is kept for historical
          reproducibility only — invalidated 2026-12-01 (notes/06 §12: both
          engines stream 633.2 MB/token). Pass --bw 1.0 for the measured
          equal-bytes ratio.
Thresholds = current criterion (notes/05 §9): bw-norm >= 0.90 at t in {2,4};
raw >= 0.60 at t=1. Verdict line prints P(all three hold in one resample).
"""
import argparse, csv, glob, os, random, statistics

def load_engine(path):
    cells = {}
    with open(path) as f:
        for row in csv.reader(f):
            if not row or row[0] == "cell":
                continue
            n = len(row) - 5
            ms = float(row[3])
            cells.setdefault(row[0], []).append(n * 1000.0 / ms)
    return cells

def load_llama(path):
    out = {}
    with open(path) as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("build"):
                continue
            out[int(row[11])] = (float(row[40]), float(row[41]))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir"); ap.add_argument("prefix")
    ap.add_argument("--variants", nargs="+", default=["dflt", "fast"])
    ap.add_argument("--llama", nargs="*", default=[])
    ap.add_argument("--bw", type=float, default=(28 * 16711680 + 165306368 + 151936 * 1088) / (28 * 16711680 + 165306368))
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--passes", nargs="+", type=int, default=None,
                    help="only these pass numbers (engine and llama); default: all found")
    a = ap.parse_args()
    rng = random.Random(a.seed)

    def passnum(path):                      # <prefix>_<...>_pass<k>.csv -> k
        return int(os.path.basename(path).rsplit("_pass", 1)[1].split(".")[0])
    def wanted(path):
        return a.passes is None or passnum(path) in a.passes

    # llama measurements: per-pass files (paired with engine pass k) + standalone runs
    pp_paths = [p for p in sorted(glob.glob(os.path.join(a.outdir, f"{a.prefix}_llama_pass*.csv"))) if wanted(p)]
    llama_pp = [(os.path.basename(p), load_llama(p)) for p in pp_paths]
    llama = llama_pp + [(os.path.basename(p), load_llama(p)) for p in a.llama]
    if not llama:
        raise SystemExit("no llama-bench CSV found (need <prefix>_llama_pass*.csv or --llama)")

    print(f"=== G5 stats: {a.prefix}  (bw-norm factor {a.bw:.4f}, bootstrap {a.boot}, seed {a.seed}) ===")
    print("llama-bench runs (mean±sd over 7 reps):")
    for lab, d in llama:
        print(f"  {lab:28s} " + "  ".join(f"t{t} {d[t][0]:6.2f}±{d[t][1]:.2f}" for t in (1, 2, 4) if t in d))
    print()

    verdicts = {}
    for var in a.variants:
        passes = [p for p in sorted(glob.glob(os.path.join(a.outdir, f"{a.prefix}_{var}_pass*.csv"))) if wanted(p)]
        if not passes:
            print(f"-- {var}: no engine CSVs --"); continue
        E = [load_engine(p) for p in passes]
        K = len(passes)
        print(f"--- variant '{var}': {K} passes, files {[os.path.basename(p) for p in passes]} ---")
        print("t   engine med per pass          paired ratio (raw -> norm) per pass        pooled ratio [95% CI]            P(norm>=0.90)  P(raw>=0.60)")
        boot = {}
        for t in (1, 2, 4):
            c = f"W1-t{t}"
            per_pass_med = [statistics.median(e[c]) for e in E]
            pooled = [x for e in E for x in e[c]]
            # paired per-pass ratios: pass k uses its own llama measurement when it has one
            paired = []
            for k in range(K):
                L = llama_pp[k][1][t][0] if k < len(llama_pp) else statistics.mean(d[t][0] for _, d in llama)
                paired.append(per_pass_med[k] / L)
            # bootstrap
            rs = []
            for _ in range(a.boot):
                me = statistics.median(rng.choices(pooled, k=len(pooled)))
                _, d = rng.choice(llama); m, sd = d[t]
                lv = max(rng.gauss(m, sd / 7 ** 0.5), 1e-9)
                rs.append(me / lv)
            rs.sort()
            lo, hi = rs[int(0.025 * a.boot)], rs[int(0.975 * a.boot)]
            pt = statistics.median(pooled) / statistics.mean(d[t][0] for _, d in llama)
            boot[t] = rs
            p90 = sum(1 for r in rs if r * a.bw >= 0.90) / a.boot
            p60 = sum(1 for r in rs if r >= 0.60) / a.boot
            pp = "  ".join(f"{r:.3f}->{r*a.bw:.3f}" for r in paired)
            print(f"{t}   " + " ".join(f"{m:6.2f}" for m in per_pass_med) + "   " + f"{pp:44s} "
                  f"{pt:.3f} [{lo:.3f}, {hi:.3f}] norm {pt*a.bw:.3f} [{lo*a.bw:.3f}, {hi*a.bw:.3f}]  {p90:5.1%}        {p60:5.1%}")
        # joint probability of the current criterion in one resample
        ok = sum(1 for i in range(a.boot) if boot[1][i] >= 0.60 and boot[2][i] * a.bw >= 0.90 and boot[4][i] * a.bw >= 0.90) / a.boot
        print(f"    current criterion: (ii) raw t1>=0.60 and (i) norm t2,t4>=0.90 -> holds in {ok:.1%} of resamples "
              f"({'PASS' if ok >= 0.95 else 'FAIL' if ok <= 0.05 else 'INCONCLUSIVE'} at 95%/5%)")
        print()

if __name__ == "__main__":
    main()
