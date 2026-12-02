#!/bin/bash
# g5_x86_prep.sh — prepare the x86 VirtualBox VM (notes/05 §6, venue E-X) for the
# paired G5 session (the "Q-table"): install what is missing, unpack and build the
# pinned pairing llama.cpp (AVX2, OpenMP off — the mirror of the ARM pairing
# build), check the engine, the model and the GGUF. Idempotent: every step is
# skipped when already done.
#
# What it adds to the VM (the VM is disposable; all reversible):
#   apt (sudo) : cmake only, when missing (g++/make/nasm/git are expected to exist)
#   files      : ~/llama.cpp (source f6d944f6 from ~/llama-f6d944f6.tar.gz + build/),
#                ~/golden/ (logs, facts, smoke runs)
# Undo: sudo apt-get remove --autoremove cmake ; rm -rf ~/llama.cpp ~/golden
# It never edits shell rc files or system config, and never deletes anything.
#
# Before running: scp this script + g5_host_session.sh + g5_run_arm.sh +
# g5_w2_prompt.txt + llama-f6d944f6.tar.gz to the VM's home, and the canonical
# GGUF to ~/models/qwen3-0.6b-q8_0.gguf.
# Run unattended:
#   ssh x86vm "( exec setsid nohup env VM_SUDO_PW=<sudo password> bash \$HOME/g5_x86_prep.sh > \$HOME/golden/prep.log 2>&1 < /dev/null ) > /dev/null 2>&1 & disown"
# VM_SUDO_PW = the VM's sudo password (a public throwaway password); when unset,
#              passwordless sudo is assumed.
set -u
H=$HOME; LL=$H/llama.cpp; G=$H/golden; M=$H/models-qwen3.asmbin
GGUF=$H/models/qwen3-0.6b-q8_0.gguf; ENGINE=$H/llm-asm/build/asm-llm; LB=$LL/build/bin/llama-bench
TARBALL=$H/llama-f6d944f6.tar.gz
LLAMA_SHA=f6d944f6d5d3fd08e21414811d592a68d1f2c558
GGUF_SHA=563db96e8c701013d6eea6392345d4f6bae5fb50047569fe80dadd25fff4192c
ASMBIN_SHA=14dc92c18dfd4182be6627558f716b9e7c5ebf9bc657b0ff700304e5a6502796
log(){ echo "[x86-prep $(date +%T)] $*"; }
die(){ log "FAILED: $*"; echo "PREP FAILED"; exit 1; }
sudorun(){ # <cmd...> — sudo with the password from the environment (never echoed)
  if [ -n "${VM_SUDO_PW:-}" ]; then
    printf '%s\n' "$VM_SUDO_PW" | sudo -S -p '' env DEBIAN_FRONTEND=noninteractive "$@"
  else
    sudo -n "$@"
  fi
}
sha(){ sha256sum "$1" 2>/dev/null | cut -c1-64; }
mkdir -p "$G" "$H/models"

log "=== 0. facts -> $G/lscpu.txt ==="
{ date -u; hostname; uptime; echo "nproc: $(nproc)"; lscpu; free -m; df -h "$H"; uname -a
  grep -m1 flags /proc/cpuinfo; } > "$G/lscpu.txt" 2>&1
log "host: $(lscpu | grep -m1 'Model name' | cut -d: -f2- | sed 's/^ *//'), $(nproc) cpus, $(free -m | awk '/Mem:/{print $2}') MB"

log "=== 1. quiescence: load < 0.6, no apt/dpkg work (up to 10 min) ==="
for i in $(seq 60); do
  busy=$( { pgrep -x apt-get; pgrep -x dpkg; pgrep -x apt; } 2>/dev/null | wc -l)
  apton=$(systemctl is-active apt-daily.service apt-daily-upgrade.service 2>/dev/null | grep -c active)
  load=$(cut -d' ' -f1 /proc/loadavg)
  if [ "$busy" = 0 ] && [ "$apton" = 0 ] && awk -v l="$load" 'BEGIN{exit !(l<0.6)}'; then
    log "quiet (load $load)"; break
  fi
  [ "$i" = 1 ] && log "waiting: load $load, apt/dpkg procs $busy, apt-daily units active $apton"
  sleep 10
done

log "=== 2. tools ==="
if command -v cmake >/dev/null; then
  log "cmake present: $(cmake --version | head -1)"
else
  sudorun apt-get update -qq || die "apt-get update failed"
  sudorun apt-get install -y -qq --no-install-recommends cmake || die "apt install cmake failed"
  log "installed: $(cmake --version | head -1)"
fi
command -v g++ >/dev/null && command -v make >/dev/null && command -v nasm >/dev/null || die "g++/make/nasm missing"

log "=== 3. engine, model, GGUF ==="
[ -x "$ENGINE" ] || die "engine $ENGINE missing (cd ~/llm-asm && make inference FAST_Q8=1)"
[ -f "$H/llm-asm/build/.fast_q8_1" ] || log "note: no .fast_q8_1 marker next to the engine"
[ "$(sha "$M")" = "$ASMBIN_SHA" ] || die "asmbin sha mismatch: $(sha "$M")"
[ "$(sha "$GGUF")" = "$GGUF_SHA" ] || die "gguf sha mismatch: $(sha "$GGUF")"
log "engine $(ls -l "$ENGINE" | awk '{print $5}') B, sha $(sha "$ENGINE" | cut -c1-16); asmbin + gguf sha OK"
( cd "$H/llm-asm" && "$ENGINE" -m "$M" -p Hi -n 4 -t 1 --print-tokens > "$G/engine_smoke.txt" 2>&1 ) || die "engine smoke run failed"
grep -q GEN_TOKENS "$G/engine_smoke.txt" || die "engine smoke: no GEN_TOKENS"
log "engine smoke OK: $(grep -o 'decode : [0-9]* tok in [0-9.]* ms' "$G/engine_smoke.txt")"

log "=== 4. llama.cpp $LLAMA_SHA: GGML_NATIVE=OFF GGML_AVX2=ON GGML_OPENMP=OFF (pairing build) ==="
if [ ! -x "$LB" ]; then
  [ -f "$TARBALL" ] || die "missing $TARBALL"
  mkdir -p "$LL"
  tar -xzf "$TARBALL" -C "$LL" || die "untar failed"
  log "source unpacked: $(ls "$LL" | wc -l) entries"
  cmake -S "$LL" -B "$LL/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_AVX2=ON \
        -DGGML_METAL=OFF -DGGML_OPENMP=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
        > "$G/cmake-build-llama.log" 2>&1 || { tail -15 "$G/cmake-build-llama.log"; die "cmake configure failed"; }
  log "configured; building llama-bench with -j$(nproc) -> $G/build-llama.log"
  cmake --build "$LL/build" -j "$(nproc)" --target llama-bench > "$G/build-llama.log" 2>&1 \
        || { tail -15 "$G/build-llama.log"; die "cmake build failed"; }
fi
log "llama-bench: $(ls -l "$LB" | awk '{print $5}') B"
export LD_LIBRARY_PATH="$LL/build/bin"
{ "$LB" --version; "$LB" -m "$GGUF" -t 1 -p 0 -n 4 -ngl 0 -r 1 -o csv; echo "smoke rc=$?"; } > "$G/llama_smoke.txt" 2>&1
grep -q "smoke rc=0" "$G/llama_smoke.txt" || { tail -20 "$G/llama_smoke.txt"; die "llama-bench smoke failed"; }
log "llama smoke OK: $(grep -E 'AVX2|version' "$G/llama_smoke.txt" | head -2 | tr -s ' ' | tr '\n' '|')"
log "PREP DONE"
