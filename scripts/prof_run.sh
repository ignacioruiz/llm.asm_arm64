#!/usr/bin/env bash
# prof_run.sh — end-to-end ARM profiling driver (reusable for any project
# built on aarch64/prof.s).
#
#   1. builds the instrumented engine (make prof)
#   2. runs the workload, capturing CSV (stderr) + folded (stdout)
#   3. renders flamegraphs (flamegraph.pl) and share charts (prof_chart.py)
#
# Usage: prof_run.sh <model.asmbin> <outdir> [prompt] [n_gen] [threads]
# Works identically on m2-in-container and a bare Cobalt-100/Graviton host —
# only the build step needs docker; steps 2-3 are plain userland.
set -euo pipefail
MODE="${1:?mode: run | render}"
shift

# render mode: host-side only (flamegraphs + charts from captured CSV/folded)
if [ "$MODE" = render ]; then
    OUT="${1:?output dir}"; T="${2:-1}"
    FG="${FG:-../tools/flamegraph.pl}"
    for ctx in prefill decode; do
        grep "^${ctx};" "$OUT/decode_t${T}.folded" > "$OUT/${ctx}.folded" || true
        if [ -s "$OUT/${ctx}.folded" ] && command -v perl >/dev/null; then
            perl "$FG" --title "asm-llm ${ctx} (t=$T)" --countname ns \
                --color gcc > "$OUT/${ctx}_t${T}_flame.svg" < "$OUT/${ctx}.folded"
            echo "[prof_run] wrote $OUT/${ctx}_t${T}_flame.svg"
        fi
    done
    DIR="$(cd "$(dirname "$0")" && pwd)"
    python3 "$DIR/prof_chart.py" --outdir "$OUT" "t${T}=$OUT/decode_t${T}.csv" \
        && echo "[prof_run] wrote $OUT/prof_shares.png/svg" \
        || echo "[prof_run] charts skipped (matplotlib missing?)"
    exit 0
fi

# run mode: build + execute (container or bare-metal ARM host)
MODEL="${1:?model path}"
OUT="${2:?output dir}"
PROMPT="${3:-Write a detailed step by step recipe for baking sourdough bread, including exact measurements and timings}"
N="${4:-64}"
T="${5:-1}"
BIN=aarch64/build-prof/asm-llm-prof

mkdir -p "$OUT"

if [ ! -x "$BIN" ]; then
    echo "[prof_run] building $BIN"
    make -f aarch64/Makefile.aarch64 prof
fi

echo "[prof_run] workload: t=$T n=$N"
"$BIN" -m "$MODEL" -p "$PROMPT" -n "$N" -t "$T" --print-tokens \
    2> "$OUT/decode_t${T}.csv" > "$OUT/decode_t${T}.folded"
grep -E "prefill:|decode :" "$OUT/decode_t${T}.csv" || true
echo "[prof_run] now run: $0 render $OUT $T   (on the analysis host)"

# flamegraphs: prefill and decode trees separately
for ctx in prefill decode; do
    grep "^${ctx};" "$OUT/decode_t${T}.folded" > "$OUT/${ctx}.folded" || true
    if [ -s "$OUT/${ctx}.folded" ] && command -v perl >/dev/null; then
        perl "$FG" --title "asm-llm ${ctx} (t=$T)" --countname ns \
            --color gcc > "$OUT/${ctx}_t${T}_flame.svg" < "$OUT/${ctx}.folded"
        echo "[prof_run] wrote ${ctx}_t${T}_flame.svg"
    fi
done

# share charts (host python with matplotlib; skip gracefully if absent)
if command -v python3 >/dev/null; then
    DIR="$(cd "$(dirname "$0")" && pwd)"
    python3 "$DIR/prof_chart.py" --outdir "$OUT" "t${T}=$OUT/decode_t${T}.csv" \
        && echo "[prof_run] wrote prof_shares.png/svg" \
        || echo "[prof_run] charts skipped (matplotlib missing?)"
fi
echo "[prof_run] done -> $OUT"
