#!/bin/bash
# G5 §3 matrix runner for the ARM engine (E-A, inside a64-perf container).
# Usage: g5_run_arm.sh <model.asmbin> <n_gen> <outcsv>   (run from repo root,
#   or set BIN=/path/to/asm-llm)
# Emits one line per measured run:  cell,run,tokens,ms,toks_per_s,gen_tokens
set -u
M="$1"; N="$2"; OUT="$3"
E="${BIN:-aarch64/build/asm-llm}"
EXTRA="${EXTRA:-}"                 # e.g. EXTRA=--fast
NWARM="${NWARM:-3}"                # discarded warmups per cell
NRUNS="${NRUNS:-7}"                # measured runs per cell (protocol §3: 7)
: > "$OUT"
echo "cell,run,prompt_tok,decode_ms,skip,gen_tokens" >> "$OUT"

run_cell(){ # tag prompt_raw_or_chat raw_flag n threads
  local tag="$1" p="$2" raw="$3" n="$4" t="$5"
  local R=""; [ "$raw" = raw ] && R="--raw"
  local i
  for ((i=0; i<NWARM; i++)); do "$E" -m "$M" -p "$p" -n "$n" -t "$t" $R $EXTRA >/dev/null 2>&1; done
  for ((i=1; i<=NRUNS; i++)); do
    local o; o=$("$E" -m "$M" -p "$p" -n "$n" -t "$t" $R $EXTRA --print-tokens 2>&1)
    local dec pref gt
    dec=$(printf '%s\n' "$o" | grep -o 'decode : [0-9]* tok in [0-9]*\.[0-9]* ms' | grep -o '[0-9]*\.[0-9]* ms' | grep -o '[0-9]*\.[0-9]*')
    pref=$(printf '%s\n' "$o" | grep -o 'prefill: [0-9]* tok in [0-9]*\.[0-9]* ms' | grep -o '[0-9]* tok' | grep -o '[0-9]*')
    gt=$(printf '%s\n' "$o" | grep GEN_TOKENS | cut -d: -f2)
    printf '%s,%d,%s,%s,%s,%s\n' "$tag" "$i" "${pref:-NA}" "${dec:-NA}" "NA" "${gt:-NA}" >> "$OUT"
  done
}

for t in 1 2 4; do
  run_cell "W1-t$t" "Write a detailed step by step recipe for baking sourdough bread, including exact measurements and timings" chat "$N" "$t"
done
for t in 1 2 4; do
  run_cell "W2-t$t" "$(cat ${W2P:-scripts/g5_w2_prompt.txt})" raw 1 "$t"
done
echo "MATRIX DONE -> $OUT"
