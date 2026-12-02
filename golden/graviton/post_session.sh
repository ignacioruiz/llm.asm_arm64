#!/bin/bash
# post_session.sh — follow-ups on the Graviton 5 host after the 3-pass G5 session
# (the session ran 2026-12-01 00:40-01:30Z; this ran in the NEXT boot, 05:12Z).
# Unattended; everything lands in $WS/golden/.
#   0 quiescence (boot-time package work must be over) + cpufreq/timers snapshot
#   1 journal of the previous boot (what else ran while the default kernel's pass 2
#     measured a bimodal W1-t2) and of this boot so far
#   2 gguf_diff.py (final revision): on-host convert vs canonical GGUF
#   3 builds: instrumented engine (make prof); SVE llama.cpp via host_up_linux.sh
#     LLAMA_MARCH2=armv9-a+sve2+svei8mm+svebf16 (-> build-llama2)
#   4 clean roofprobe (the pre-session one ran during the GGUF upload)
#   5 profile capture: default kernel, W1 n=64, t=1 and t=4, page cache warm
#   6 cross-boot control: default engine matrix -> graviton_dflt_pass4.csv
#   7 llama-bench, same boot, ABAB with 180 s cooldowns: pairing build vs SVE
#     build; pairing run 1 -> graviton_llama_pass4.csv (pairs with pass 4 in
#     g5_stats.py), pairing run 2 -> graviton_llama_native2.csv
# Usage: bash golden/post_session.sh   (log: post_session.log; ends "POST DONE")
set -u
WS=$HOME/llm-asm; cd "$WS" || exit 1
M=models/qwen3-0.6b-q8_0.asmbin; GGUF=models/qwen3-0.6b-q8_0.gguf
LL=$WS/thirdparty/llama.cpp; G=golden
PROMPT="Write a detailed step by step recipe for baking sourdough bread, including exact measurements and timings"
log(){ echo "[post $(date -u +%T)Z] $*"; }
step(){ echo; echo "=== $* ==="; }

step "0. quiescence (boot $(uptime -s))"
if command -v cloud-init >/dev/null 2>&1; then timeout 600 cloud-init status --wait >/dev/null 2>&1; cloud-init status 2>/dev/null | head -1; fi
for i in $(seq 1 180); do                       # up to 15 min
  load=$(cut -d' ' -f1 /proc/loadavg)
  busy=$(systemctl is-active apt-daily.service apt-daily-upgrade.service packagekit.service 2>/dev/null | grep -c '^active$')
  if [ "$busy" = 0 ] && awk -v l="$load" 'BEGIN{exit !(l < 0.5)}'; then break; fi
  sleep 5
done
echo "load1 $load, apt/packagekit services active: $busy (waited $((i*5))s)"
systemctl list-timers --all 2>/dev/null | grep -E 'apt|snap|unattended|update-notifier|motd|ua-|tmpfiles|fstrim|man-db|e2scrub|dpkg|ssm|amazon' | sed 's/^/timer: /'
for f in scaling_governor scaling_driver scaling_cur_freq cpuinfo_max_freq cpuinfo_min_freq; do
  echo "cpufreq $f: $(cat /sys/devices/system/cpu/cpu0/cpufreq/$f 2>/dev/null)"
done
ps -eo pcpu,pmem,comm --sort=-pcpu | head -8

step "1. journals -> $G/graviton_journal_{prevboot,boot}.txt"
sudo -n journalctl -b -1 --no-pager -o short-iso > "$G/graviton_journal_prevboot.txt" 2>&1
wc -l "$G/graviton_journal_prevboot.txt"
sudo -n journalctl -b 0 --no-pager -o short-iso > "$G/graviton_journal_boot.txt" 2>&1
wc -l "$G/graviton_journal_boot.txt"

step "2. gguf_diff (vmconvert vs canonical) -> $G/graviton_gguf_diff.txt"
venv/bin/python scripts/gguf_diff.py models/qwen3-0.6b-q8_0.vmconvert.gguf "$GGUF" > "$G/graviton_gguf_diff.txt" 2>&1
echo "rc=$?"; tail -4 "$G/graviton_gguf_diff.txt"

step "3. builds: instrumented engine; SVE llama.cpp (build-llama2)"
if make -C repo -f aarch64/Makefile.aarch64 prof > build_prof.log 2>&1; then ls -l repo/aarch64/build-prof/asm-llm-prof; else tail -5 build_prof.log; fi
LLAMA_MARCH2=armv9-a+sve2+svei8mm+svebf16 bash scripts/host_up_linux.sh > host_up3.log 2>&1
echo "host_up3 rc=$?"; tail -3 host_up3.log
for b in build-llama build-llama2; do
  echo "$b: $(grep -E '^CMAKE_C_FLAGS:' $LL/$b/CMakeCache.txt 2>/dev/null)"
  echo "$b: SVE-register instruction lines in libggml-cpu: $(objdump -d $LL/$b/bin/libggml-cpu*.so 2>/dev/null | grep -cE '[[:space:],]z[0-9]+[[:space:],.]')"
done

step "4. clean roofprobe (host idle) -> $G/graviton_roofprobe2.txt"
sleep 180
scripts/roofprobe_run.sh "$M" "$G/graviton_roofprobe2.txt" | tail -14

step "5. profile capture (default kernel, W1 n=64)"
PROF=$WS/repo/aarch64/build-prof/asm-llm-prof
if [ -x "$PROF" ]; then
  mkdir -p "$G/prof"; sleep 60
  "$PROF" -m "$M" -p "$PROMPT" -n 64 -t 1 >/dev/null 2>&1            # warm-up: faults the model in
  for t in 1 4; do
    sleep 30
    "$PROF" -m "$M" -p "$PROMPT" -n 64 -t "$t" > "$G/prof/decode_t${t}.folded" 2> "$G/prof/decode_t${t}.csv"
    grep -E "prefill:|decode :" "$G/prof/decode_t${t}.csv"
    grep -m1 '^# ctx' "$G/prof/decode_t${t}.csv"
  done
else
  echo "no profiler binary"
fi

step "6. cross-boot control: default engine matrix -> $G/graviton_dflt_pass4.csv"
sleep 180
BIN=$WS/repo/aarch64/build/asm-llm W2P=$WS/scripts/g5_w2_prompt.txt NRUNS=10 \
  scripts/g5_run_arm.sh "$M" 64 "$G/graviton_dflt_pass4.csv" | tail -3

step "7. llama-bench same boot, ABAB: pairing build vs SVE build"
bench(){ # <llama-bench> <out-csv>   (LD_LIBRARY_PATH scoped to the subshell: both builds ship the same sonames)
  local LB="$1" out="$2" full="${2%.csv}.txt" rc
  sleep 180
  ( export LD_LIBRARY_PATH="$(dirname "$LB")"; "$LB" -m "$GGUF" -t 1,2,4 -p 0 -n 64 -ngl 0 -r 7 -o csv ) > "$full" 2>&1; rc=$?
  grep -F "$(basename "$GGUF")" "$full" | grep '^"' > "$out"
  log "llama-bench $(basename "$(dirname "$(dirname "$LB")")") rc=$rc, $(wc -l < "$out") csv rows -> $out"
}
LB1=$LL/build-llama/bin/llama-bench; LB2=$LL/build-llama2/bin/llama-bench
ls -l "$LB1" "$LB2" 2>&1
bench "$LB1" "$G/graviton_llama_pass4.csv"
[ -x "$LB2" ] && bench "$LB2" "$G/graviton_llama_sve1.csv"
bench "$LB1" "$G/graviton_llama_native2.csv"
[ -x "$LB2" ] && bench "$LB2" "$G/graviton_llama_sve2.csv"

log "POST DONE"
