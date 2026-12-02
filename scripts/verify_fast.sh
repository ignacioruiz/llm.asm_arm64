#!/bin/bash
# verify_fast.sh — post-build verification of the aarch64 engine after any
# kernel change (run inside the a64-build container, CWD = repo root):
#   1. kernel gates (test_math driver)
#   2. DEFAULT path byte-identical to the logits oracle at t=1/2/4 (G2 guard)
#   3. --fast banner: 0 by default, exactly 1 with --fast (plain / --raw)
#   4. --fast rc=0 and identical chain across t=1/2/4 (thread pool path)
#   5. usage text mentions --fast
# Usage: verify_fast.sh <model.asmbin> <oracle_logits.bin> [engine]
#   env: PROMPT (default Hi), N (default 9), DRIVER (default ../scripts/test_math_a64.py)
set -u
M="${1:?model}"; ORACLE="${2:?oracle logits}"; E="${3:-aarch64/build/asm-llm}"
PROMPT="${PROMPT:-Hi}"; N="${N:-9}"
# gate driver lives at ../scripts/ (m2: repo inside the workspace) or scripts/ (standalone clone)
DRIVER="${DRIVER:-$( [ -f ../scripts/test_math_a64.py ] && echo ../scripts/test_math_a64.py || echo scripts/test_math_a64.py )}"
fail=0
ok(){ echo "[PASS] $*"; }
bad(){ echo "[FAIL] $*"; fail=1; }

echo "=== 1. kernel gates (driver: $DRIVER) ==="
if [ ! -f "$DRIVER" ]; then bad "gate driver not found at $DRIVER (set DRIVER=...)"
elif python3 "$DRIVER" "${E%/*}/test_math" 2>&1 | tail -1 | grep -q "ALL STAGE 1C/1D GATES PASSED"; then ok "gates"; else bad "gates"; fi

echo "=== 2. default path byte-identical to oracle (t=1/2/4) ==="
for t in 1 2 4; do
  "$E" -m "$M" -p "$PROMPT" -n 0 -t "$t" --dump-logits "/tmp/verify_logits_t$t.bin" >/dev/null 2>&1
  if cmp -s "/tmp/verify_logits_t$t.bin" "$ORACLE"; then ok "t=$t logits == oracle"; else bad "t=$t logits DIFFER from oracle"; fi
done

echo "=== 3. --fast banner (expect 0 1 1) ==="
b0=$("$E" -m "$M" -p "$PROMPT" -n 2 -t 1            2>&1 >/dev/null | grep -c -e "fast: llama-style")
b1=$("$E" -m "$M" -p "$PROMPT" -n 2 -t 1 --fast     2>&1 >/dev/null | grep -c -e "fast: llama-style")
b2=$("$E" -m "$M" -p "$PROMPT" -n 2 -t 1 --fast --raw 2>&1 >/dev/null | grep -c -e "fast: llama-style")
echo "banner counts: default=$b0 fast=$b1 fast+raw=$b2"
[ "$b0" = 0 ] && ok "no banner by default" || bad "banner shown by default"
[ "$b1" = 1 ] && [ "$b2" = 1 ] && ok "banner exactly once with --fast" || bad "banner count with --fast"

echo "=== 4. --fast rc + chain across thread counts ==="
ref=""
for t in 1 2 4; do
  "$E" -m "$M" -p "$PROMPT" -n "$N" -t "$t" --fast --print-tokens >/dev/null 2>&1; rc=$?
  gt=$("$E" -m "$M" -p "$PROMPT" -n "$N" -t "$t" --fast --print-tokens 2>&1 >/dev/null | grep -e GEN_TOKENS)
  echo "t=$t rc=$rc $gt"
  [ "$rc" = 0 ] || bad "--fast rc=$rc at t=$t"
  [ -n "$gt" ] || bad "no GEN_TOKENS at t=$t"
  if [ -z "$ref" ]; then ref="$gt"; elif [ "$gt" != "$ref" ]; then bad "--fast chain differs at t=$t"; fi
done
[ "$fail" = 0 ] && ok "--fast chain identical across t=1/2/4"

echo "=== 5. usage text ==="
"$E" 2>&1 | grep -q -e "--fast" && ok "usage mentions --fast" || bad "usage lacks --fast"

echo "=== RESULT: $([ "$fail" = 0 ] && echo ALL CHECKS PASSED || echo FAILURES) ==="
exit "$fail"
