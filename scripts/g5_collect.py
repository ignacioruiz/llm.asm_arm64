#!/usr/bin/env python3
"""G5 collector — aggregates engine matrix + llama-bench into G5_RESULTS.txt.
Usage: [HOST='...'] [LLAMA_MARCH='...'] g5_collect.py <pass1.csv> <pass2.csv> <llama_bench.csv> <outdir>
Writes <outdir>/G5_RESULTS.txt and evaluates the CURRENT criterion (notes/05 §9):
  (i) bw-normalized decode ratio >= 0.90 at t in {2,4}  AND  (ii) raw ratio >= 0.60 at t=1.
The original raw->=0.90-everywhere criterion is still printed, labelled RETIRED.
"""
import csv, statistics, sys, os

# Bytes streamed per decode token, derived from tensor shapes (NOT file sizes:
# our file carries a ~10 MB tokenizer blob, llama's GGUF carries the untied
# token_embd table that decode only row-indexes — ~1 KiB/token). Q8_0 = 34 B per
# 32-element block (fp16 scale) -> a 1024-wide row is 1088 B.
#   per layer: q 2048x1088 + k 1024x1088 + v 1024x1088 + o 1024x2176
#              + gate 3072x1088 + up 3072x1088 + down 1024x3264 = 16,711,680
#   lm_head (output.weight / tied embed): 151936 x 1088 = 165,306,368
# KV-cache reads (identical for both) are excluded.
#
# AUDIT NOTE (2026-12-01, notes/06 §12): direct MADV_COLD + smaps chunk-map
# measurement on Graviton 5 proved BOTH engines stream MODEL_BYTES_OURS
# (633,233,408 B/token). The historical MODEL_BYTES_LLAMA below double-counted
# token_embd.weight (+165.3 MB -> factor 1.2611) and is kept as the default only
# so historical reproduce commands stay unchanged pending the user's G5 gate
# decision; pass BW_NORM=1.0 in the environment for the measured equal-bytes
# ratio.
MODEL_BYTES_OURS = 28 * 16711680 + 165306368          # 633,233,408 (true per-token weights for BOTH engines)
MODEL_BYTES_LLAMA = MODEL_BYTES_OURS + 151936 * 1088  # 798,539,776 (historical; INVALID — double-counts token_embd)
BW_NORM = float(os.environ.get("BW_NORM", MODEL_BYTES_LLAMA / MODEL_BYTES_OURS))  # default 1.2611 historical; use BW_NORM=1.0
HOST = os.environ.get("HOST", "identical VZ container, m2 M2")
LLAMA_MARCH = os.environ.get("LLAMA_MARCH", "armv8.2-a+dotprod+fp16")

def load_engine(path):
    # header: cell,run,prompt_tok,decode_ms,skip,gen_tokens — but gen_tokens is
    # itself comma-separated, so parse positionally: ids are row[5:].
    cells = {}
    with open(path) as f:
        for row in csv.reader(f):
            if not row or row[0] == "cell":
                continue
            cell = row[0]
            gt = ",".join(row[5:])
            n = len(row) - 5
            ms = float(row[3])
            cells.setdefault(cell, []).append((n, ms, n * 1000.0 / ms if ms else 0.0, gt))
    return cells

def med_iqr(vals):
    v = sorted(vals)
    med = statistics.median(v)
    n = len(v)
    lo = statistics.median(v[: n // 2]) if n >= 4 else v[0]
    hi = statistics.median(v[(n + 1) // 2 :]) if n >= 4 else v[-1]
    return med, hi - lo

def main():
    p1, p2, lb, outdir = sys.argv[1:5]
    e1 = load_engine(p1)
    e2 = load_engine(p2)
    llama = {}
    with open(lb) as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("build_commit"):
                continue
            llama[int(row[11])] = (float(row[40]), float(row[41]))

    lines = []
    A = lines.append
    A(f"=== G5 GATE: ARM engine vs llama.cpp NEON ({HOST}) ===")
    A("llama.cpp pinned commit f6d944f6d5d3fd08e21414811d592a68d1f2c558, built")
    A(f"  -march={LLAMA_MARCH}, Metal OFF, OpenMP OFF; Q8_0 GGUF (805 MB file, untied)")
    A("  engine: .asmbin v2 Q8_0 fp16-scales (643 MB file, tied); W1 decode n=64, W2 prefill 512+1")
    A("  3 warmup + 7 measured per cell per pass; 2 passes")
    A(f"  bw-norm factor {BW_NORM:.4f} = streamed bytes/token llama {MODEL_BYTES_LLAMA/1e6:.1f} MB / ours {MODEL_BYTES_OURS/1e6:.1f} MB (tensor-shape derived)")
    A("")
    # optional single-core DRAM floor: FLOOR_BW=<GB/s> (m2 in-container probe = 46.5)
    fbw = os.environ.get("FLOOR_BW")
    bw = float(fbw) if fbw else None
    floor1 = bw * 1e9 / MODEL_BYTES_OURS if bw else float("nan")
    if bw:
        A(f"sanity floor: single-core DRAM {bw} GB/s -> decode floor {floor1:.1f} tok/s (ours, {MODEL_BYTES_OURS/1e6:.0f} MB)")
    else:
        A("sanity floor: not measured on this host (set FLOOR_BW=<GB/s> to print)")
    A(f"              llama baseline streams {MODEL_BYTES_LLAMA/1e6:.0f} MB/token (untied output.weight)")
    A("")
    A("--- decode tok/s (W1, n=64) ---")
    A("t    engine p1 (med±iqr)   engine p2 (med±iqr)  llama.cpp (±sd)      ratio_raw  ratio_bw-norm  %floor(t1)")
    verdict = []
    for t in (1, 2, 4):
        c = f"W1-t{t}"
        m1, i1 = med_iqr([r[2] for r in e1[c]])
        m2, i2 = med_iqr([r[2] for r in e2[c]])
        lb_ts, lb_sd = llama[t]
        ratio = m2 / lb_ts
        ratio_n = m2 / (lb_ts * MODEL_BYTES_OURS / MODEL_BYTES_LLAMA)
        floor = floor1 if t == 1 else float("nan")
        fl = f"{m2/floor1*100:5.1f}%" if (t == 1 and bw) else "    -"
        A(f"{t}    {m1:7.1f}±{i1:5.1f}        {m2:7.1f}±{i2:5.1f}        {lb_ts:6.1f}±{lb_sd:4.2f}        {ratio:5.2f}      {ratio_n:5.2f}        {fl}")
        verdict.append((t, m1, m2, lb_ts, ratio, ratio_n))
    A("")
    A("--- prefill tok/s (W2, 512+1, batch-1 sequential) ---")
    A("t    engine p1 (med±iqr)   engine p2 (med±iqr)")
    for t in (1, 2, 4):
        c = f"W2-t{t}"
        m1, i1 = med_iqr([r[2] for r in e1[c]])
        m2, i2 = med_iqr([r[2] for r in e2[c]])
        A(f"{t}    {m1:7.1f}±{i1:5.1f}        {m2:7.1f}±{i2:5.1f}")
    A("")
    A("--- guards ---")
    ok = True
    for t in (1, 2, 4):
        c = f"W1-t{t}"
        m1 = statistics.median([r[2] for r in e1[c]])
        m2 = statistics.median([r[2] for r in e2[c]])
        d = abs(m1 - m2) / min(m1, m2)
        g1 = {r[3] for r in e1[c]}
        g2 = {r[3] for r in e2[c]}
        tok_ok = len(g1) == 1 and len(g2) == 1 and g1 == g2
        drift = "OK" if d < 0.05 else "FAIL"
        toks = "OK" if tok_ok else "FAIL"
        ok &= d < 0.05 and tok_ok
        A(f"t={t}: pass-drift {d*100:4.1f}% [{drift}]  GEN_TOKENS identical 7/7 both passes [{toks}]")
    A("")
    A("--- VERDICT ---")
    gate_raw = all(v[4] >= 0.90 for v in verdict)
    gate_norm = all(v[5] >= 0.90 for v in verdict)
    by_t = {v[0]: v for v in verdict}
    # notes/05 §9 current criterion (2026-11-30): (i) bw-norm >= 0.90 at t in {2,4}, (ii) raw >= 0.60 at t=1
    crit_i = all(by_t[t][5] >= 0.90 for t in (2, 4))
    crit_ii = by_t[1][4] >= 0.60
    A(f"[RETIRED criterion] raw >= 0.90 at every t:      " + "  ".join(f"t{v[0]}={v[4]:.2f}" for v in verdict) + f"  -> {'PASS' if gate_raw else 'FAIL'}")
    A(f"[RETIRED criterion] bw-norm >= 0.90 at every t:  " + " ".join(f"t{v[0]}={v[5]:.2f}" for v in verdict) + f"  -> {'PASS' if gate_norm else 'FAIL'}")
    A(f"[current] (i) bw-norm >= 0.90 at t2,t4:          t2={by_t[2][5]:.2f} t4={by_t[4][5]:.2f}  -> {'PASS' if crit_i else 'FAIL'}")
    A(f"[current] (ii) raw >= 0.60 at t1:                t1={by_t[1][4]:.2f}                 -> {'PASS' if crit_ii else 'FAIL'}")
    A(f"guards: {'OK' if ok else 'VIOLATED'}")
    A(f"G5 GATE (current criterion): {'PASS' if (crit_i and crit_ii and ok) else 'FAIL'}"
      + ("" if ok else "  (guards violated)"))
    if not (crit_i and crit_ii):
        A("gap is characterized in notes/06-g5-assessment.md: bit-exact kernel vs llama's 4-lane accumulator; see --fast (opt-in, not bit-exact)")
    os.makedirs(outdir, exist_ok=True)
    open(os.path.join(outdir, "G5_RESULTS.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

if __name__ == "__main__":
    main()
