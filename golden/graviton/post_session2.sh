#!/bin/bash
# post_session2.sh — SVE llama.cpp build on the Graviton 5 host + ABAB bench against the
# pairing build, same boot (final run 2026-12-01 05:45Z, after post_session.sh had finished;
# it waits for that job's "POST DONE" first, so the two never overlap).
#   A: SVE build via host_up_linux.sh (LLAMA_MARCH2). Two earlier attempts died at cmake
#      configure: gcc rejects the kernel's /proc/cpuinfo feature names ("+svei8mm",
#      "+svebf16"); its names are "+i8mm" and "+sve-b16b16". The failed build dir is
#      re-configured in place.
#   B: proof that SVE code is in: cmake feature tests + SVE-register instruction count
#   C: llama-bench ABAB with 180 s cooldowns: sve1, pairing build (native3), sve2
# Usage: bash golden/post_session2.sh   (log: post_session2.log; ends "POST2 DONE")
set -u
WS=$HOME/llm-asm; cd "$WS" || exit 1
GGUF=models/qwen3-0.6b-q8_0.gguf; LL=$WS/thirdparty/llama.cpp; G=golden
log(){ echo "[post2 $(date -u +%T)Z] $*"; }
step(){ echo; echo "=== $* ==="; }

step "0. wait for post_session.sh"
until grep -q "POST DONE" post_session.log 2>/dev/null; do sleep 20; done
log "post_session.sh is done"

step "1. SVE llama.cpp build: LLAMA_MARCH2=armv9-a+sve2+i8mm+bf16+sve-b16b16"
LLAMA_MARCH2=armv9-a+sve2+i8mm+bf16+sve-b16b16 bash scripts/host_up_linux.sh > host_up4.log 2>&1
echo "host_up4 rc=$?"; tail -3 host_up4.log
grep -E "HAVE_[A-Z0-9_]+ " cmake-build-llama2.log | sed -E 's/-- Performing Test //' | tr '\n' ';'; echo
for b in build-llama build-llama2; do
  echo "$b: $(grep -E '^CMAKE_C_FLAGS:' $LL/$b/CMakeCache.txt 2>/dev/null)"
  echo "$b: SVE-register instruction lines in libggml-cpu: $(objdump -d $LL/$b/bin/libggml-cpu.so 2>/dev/null | grep -cE '[[:space:],]z[0-9]+[[:space:],.]')"
done

step "2. llama-bench ABAB: SVE build vs pairing build (180 s cooldowns)"
bench(){ # <llama-bench> <out-csv>   (LD_LIBRARY_PATH scoped: both builds ship the same sonames)
  local LB="$1" out="$2" full="${2%.csv}.txt" rc
  sleep 180
  ( export LD_LIBRARY_PATH="$(dirname "$LB")"; "$LB" -m "$GGUF" -t 1,2,4 -p 0 -n 64 -ngl 0 -r 7 -o csv ) > "$full" 2>&1; rc=$?
  grep -F "$(basename "$GGUF")" "$full" | grep '^"' > "$out"
  log "llama-bench $(basename "$(dirname "$(dirname "$LB")")") rc=$rc, $(wc -l < "$out") csv rows -> $out"
}
LB1=$LL/build-llama/bin/llama-bench; LB2=$LL/build-llama2/bin/llama-bench
ls -l "$LB1" "$LB2" 2>&1
if [ -x "$LB2" ]; then
  bench "$LB2" "$G/graviton_llama_sve1.csv"
  bench "$LB1" "$G/graviton_llama_native3.csv"
  bench "$LB2" "$G/graviton_llama_sve2.csv"
else
  echo "no SVE llama-bench: skipped"
fi
log "POST2 DONE"
