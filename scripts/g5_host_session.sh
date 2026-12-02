#!/bin/bash
# g5_host_session.sh — full SAME-SESSION G5 pairing on one ARM host, unattended.
# Each pass = cooldown → engine matrix per variant → cooldown → llama-bench, so
# every pass yields a PAIRED (engine, llama) ratio at the same thermal state.
# (llama measured once at the end was a weak point: two runs 3 min apart
# differed by 3 %. A deallocated cloud VM may also land on different silicon,
# so the baseline must be re-measured every boot, not reused.)
# Run under nohup; poll <outdir>/<prefix>_session.log.
#
# Usage: g5_host_session.sh <prefix> <model.asmbin> <llama.gguf> <llama-bench> <outdir> [passes=2] [cooldown_s=180] [variant[:extra]...]
#   default variants: dflt fast:--fast        (pass NRUNS=10 for more measured runs)
# Env:  BIN (engine, default aarch64/build/asm-llm), W2P (W2 prompt), NWARM/NRUNS (g5_run_arm.sh)
# Out:  <outdir>/<prefix>_<variant>_pass<k>.csv     engine matrix (g5_run_arm.sh format)
#       <outdir>/<prefix>_llama_pass<k>.csv         llama-bench CSV rows for pass k (also .txt)
#       <outdir>/<prefix>_llama_bench.csv           copy of the last pass (collector interface)
#       <outdir>/<prefix>_session.log
# Analyse: scripts/g5_stats.py <outdir> <prefix> [variant...]   (paired ratios, bootstrap CI, P(>=0.90))
set -u
[ $# -ge 5 ] || { sed -n '2,20p' "$0"; exit 2; }
PFX="$1"; M="$2"; GGUF="$3"; LB="$4"; OUTD="$5"; PASSES="${6:-2}"; COOL="${7:-180}"
VARIANTS=(); if [ $# -gt 7 ]; then shift 7; VARIANTS=("$@"); fi
[ ${#VARIANTS[@]} -eq 0 ] && VARIANTS=(dflt "fast:--fast")
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUTD"
log(){ echo "[g5_host_session $(date +%T)] $*"; }

log "host: $(lscpu 2>/dev/null | grep -m1 'Model name' | cut -d: -f2 | sed 's/^ *//'), $(nproc) cpus, $(uptime -p 2>/dev/null)"
log "engine: ${BIN:-aarch64/build/asm-llm}  model: $M  gguf: $GGUF  llama-bench: $LB"
log "sha256 (first 16): model $(sha256sum "$M" | cut -c1-16)  gguf $(sha256sum "$GGUF" | cut -c1-16)"
log "passes: $PASSES  cooldown: ${COOL}s  variants: ${VARIANTS[*]}  NWARM=${NWARM:-3} NRUNS=${NRUNS:-7}"

llama_bench(){ # <out-csv>
  export LD_LIBRARY_PATH="$(dirname "$LB"):${LD_LIBRARY_PATH:-}"
  local full="${1%.csv}.txt"
  "$LB" -m "$GGUF" -t 1,2,4 -p 0 -n 64 -ngl 0 -r 7 -o csv > "$full" 2>&1
  local rc=$?
  grep -F "$(basename "$GGUF")" "$full" | grep '^"' > "$1"
  log "llama-bench rc=$rc, $(wc -l < "$1") csv rows -> $1"
  [ "$rc" = 0 ] || { log "llama-bench FAILED; tail of output:"; tail -5 "$full"; }
  [ -s "$1" ] || { log "WARNING: no CSV rows extracted; tail:"; tail -5 "$full"; }
}

for k in $(seq 1 "$PASSES"); do
  log "=== pass $k/$PASSES ==="
  for v in "${VARIANTS[@]}"; do
    name="${v%%:*}"; extra=""; [ "$v" != "$name" ] && extra="${v#*:}"
    out="$OUTD/${PFX}_${name}_pass${k}.csv"
    log "cooldown ${COOL}s -> $out (EXTRA='${extra}')"
    sleep "$COOL"
    EXTRA="$extra" "$HERE/g5_run_arm.sh" "$M" 64 "$out"
  done
  log "cooldown ${COOL}s -> llama-bench (pass $k)"
  sleep "$COOL"
  llama_bench "$OUTD/${PFX}_llama_pass${k}.csv"
  cp "$OUTD/${PFX}_llama_pass${k}.csv" "$OUTD/${PFX}_llama_bench.csv"
done
log "ALL DONE -> $OUTD/${PFX}_* (analyse: g5_stats.py $OUTD $PFX)"
