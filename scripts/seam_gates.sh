#!/bin/bash
# seam_gates.sh — Linux regression gates for the Stage-5 platform seam
# (notes/07 §4.6, step 5.3). Runs INSIDE the a64-perf container with CWD = repo
# root of a scratch copy of the seam branch, laid out as
#   <scratch>/repo/aarch64/...        the tree under test (builds into aarch64/build)
#   <scratch>/scripts/                verify_fast.sh + test_math_a64.py (this file's dir)
#   <scratch>/golden/baseline_1row_logits.bin   the m2 logits oracle
# and with the workspace mounted read-only at /llm (canonical engine + model).
# Checks
#   1. build (llm, testmath, test1a)
#   2. verify_fast.sh: kernel gates, default logits == oracle at t=1/2/4, --fast
#   3. --chat REPL smoke (stdin path: read_stdin_line moved into sys_linux.s)
#   4. GEN_TOKENS identity vs the canonical engine (t=1/2/4, default and --fast)
#   5. byte-identity of the syscalls.s split (.text/.rodata: old == head + strutil)
# Env: M, ORACLE, CANON (default /llm/repo/aarch64/build/asm-llm), OLDOBJ
set -u
M=${M:-/llm/models-bin/qwen3-0.6b-q8_0.asmbin}
ORACLE=${ORACLE:-/seam/golden/baseline_1row_logits.bin}
CANON=${CANON:-/llm/repo/aarch64/build/asm-llm}
OLDOBJ=${OLDOBJ:-/llm/repo/aarch64/build/syscalls.o}
E=aarch64/build/asm-llm
fail=0
ok(){ echo "[PASS] $*"; }
bad(){ echo "[FAIL] $*"; fail=1; }

echo "=== 1. build (default) ==="
if make -f aarch64/Makefile.aarch64 llm testmath test1a > /tmp/build.log 2>&1; then
  ok "make llm testmath test1a"; else tail -20 /tmp/build.log; bad "build"; fi
ls -la $E aarch64/build/test_math aarch64/build/test_stage1a aarch64/build/sys_linux.o aarch64/build/strutil.o aarch64/build/tp_hal_linux.o 2>&1
echo "svc sites per object: $(for o in sys_linux strutil tp_hal_linux threads tokenizer math matmul transformer main; do printf '%s=%s ' $o $(aarch64-linux-gnu-objdump -d aarch64/build/$o.o 2>/dev/null | grep -c 'svc'); done)"

echo "=== 2. verify_fast (kernel gates, logits == oracle, --fast chain) ==="
bash ../scripts/verify_fast.sh "$M" "$ORACLE" > /tmp/verify_fast.log 2>&1; rc=$?
cat /tmp/verify_fast.log
[ $rc = 0 ] && ok "verify_fast" || bad "verify_fast (rc=$rc)"

echo "=== 3. --chat REPL smoke (stdin path = read_stdin_line, now in sys_linux.s) ==="
printf 'hi\n/clear\nhi\n/quit\n' | timeout 300 $E -m "$M" --chat -t 2 > /tmp/chat.txt 2>&1; rc=$?
echo "rc=$rc, $(grep -c 'asm-llm>' /tmp/chat.txt) prompts seen, $(wc -c < /tmp/chat.txt) bytes; tail:"; tail -3 /tmp/chat.txt
[ "$rc" = 0 ] && grep -q 'asm-llm>' /tmp/chat.txt && ok "--chat smoke" || bad "--chat smoke"

echo "=== 4. GEN_TOKENS identity vs the canonical engine (t=1/2/4, default and --fast) ==="
P="Write a detailed step by step recipe for baking sourdough bread, including exact measurements and timings"
for t in 1 2 4; do for f in "" "--fast"; do
  a=$($E       -m "$M" -p "$P" -n 64 -t $t $f --print-tokens 2>&1 >/dev/null | grep GEN_TOKENS)
  b=$("$CANON" -m "$M" -p "$P" -n 64 -t $t $f --print-tokens 2>&1 >/dev/null | grep GEN_TOKENS)
  if [ -n "$a" ] && [ "$a" = "$b" ]; then ok "t=$t ${f:-default}: chain identical to canonical"
  else bad "t=$t ${f:-default}: chain differs (new: ${a:0:50}… canon: ${b:0:50}…)"; fi
done; done

echo "=== 5. byte-identity of the syscalls.s split ==="
if [ -f "$OLDOBJ" ]; then
  T=/tmp/split; mkdir -p $T
  for sec in text rodata; do
    objcopy -O binary --only-section=.$sec "$OLDOBJ" $T/old_$sec.bin 2>/dev/null || : > $T/old_$sec.bin
    objcopy -O binary --only-section=.$sec aarch64/build/sys_linux.o $T/slinux_$sec.bin 2>/dev/null || : > $T/slinux_$sec.bin
    objcopy -O binary --only-section=.$sec aarch64/build/strutil.o $T/strutil_$sec.bin 2>/dev/null || : > $T/strutil_$sec.bin
    o=$(stat -c %s $T/old_$sec.bin); s=$(stat -c %s $T/slinux_$sec.bin); u=$(stat -c %s $T/strutil_$sec.bin)
    if [ $o -ge $u ] && [ $s -ge $((o - u)) ]; then
      head -c $((o - u)) $T/slinux_$sec.bin > $T/head_$sec.bin
      cat $T/head_$sec.bin $T/strutil_$sec.bin > $T/new_$sec.bin
      if cmp -s $T/old_$sec.bin $T/new_$sec.bin; then ok ".$sec byte-identical: old $o B == head $((o - u)) B of sys_linux + strutil $u B"
      else bad ".$sec differs (old $o B; sys_linux $s B; strutil $u B)"; fi
    else
      bad ".$sec: sizes inconsistent (old $o, sys_linux $s, strutil $u)"
    fi
  done
  echo "  sys_linux .text tail = read_stdin_line: $(( $(stat -c %s $T/slinux_text.bin) - ($(stat -c %s $T/old_text.bin) - $(stat -c %s $T/strutil_text.bin)) )) B"
else
  echo "  (no $OLDOBJ to compare against — skipped)"
fi

echo "=== RESULT: $([ $fail = 0 ] && echo ALL SEAM GATES PASSED || echo FAILURES) ==="
exit $fail
