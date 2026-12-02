#!/bin/bash
# g5_matrix.sh — cooled, interleaved multi-pass engine matrix (G5 protocol §3.5).
# Runs scripts/g5_run_arm.sh once per (pass, variant) with a cooldown before
# every matrix, interleaving variants so a kernel A/B is measured under the
# same thermal conditions (a day-old baseline is NOT a valid control).
#
# Usage: g5_matrix.sh <model.asmbin> <n_gen> <outdir> <passes> <cooldown_s> <variant[:extra-flags]>...
#   e.g. g5_matrix.sh $M 64 golden/g5 2 180 dflt fast:--fast
#        -> dflt_pass1, fast_pass1, (cooldown before each) dflt_pass2, fast_pass2
# Env: BIN   engine path (default aarch64/build/asm-llm, relative to CWD)
#      W2P   W2 prompt file (default scripts/g5_w2_prompt.txt)
# Output: <outdir>/<variant>_pass<k>.csv ; "MATRIX DONE" lines go to stdout.
# Collect with: g5_collect.py <p1> <p2> <llama.csv> <outdir>   (per variant)
set -u
M="$1"; N="$2"; OUTD="$3"; PASSES="$4"; COOL="$5"; shift 5
RUNNER="$(dirname "$0")/g5_run_arm.sh"
mkdir -p "$OUTD"
for k in $(seq 1 "$PASSES"); do
  for v in "$@"; do
    name="${v%%:*}"; extra=""; [ "$v" != "$name" ] && extra="${v#*:}"
    out="$OUTD/${name}_pass${k}.csv"
    echo "[g5_matrix] cooldown ${COOL}s -> $out (EXTRA='${extra}') $(date +%T)"
    sleep "$COOL"
    EXTRA="$extra" "$RUNNER" "$M" "$N" "$out"
  done
done
echo "[g5_matrix] ALL DONE ($PASSES passes x $# variants) -> $OUTD/<variant>_pass<k>.csv"
