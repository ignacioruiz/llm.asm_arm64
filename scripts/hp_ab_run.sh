#!/bin/bash
# hp_ab_run.sh — huge-page A/B of the THP=1 engine (notes/07 §7.1). Runs INSIDE
# the colima VM as the default user (reading /proc/<pid>/smaps of your own
# process needs no root), NOT in the container: the tmpfs mounts live in the VM.
#   A = $A_MODEL (default /tmp/hp_ab2/model4k.asmbin): a plain copy of the model
#       on the VM's ext4 disk -> 4 KiB page-cache pages -> 4 KiB PTEs
#   B = $B_MODEL (default /mnt/hp_always2/model.asmbin): tmpfs huge=always,
#       written with dd bs=2M -> huge folios; the THP=1 engine aligns the
#       mapping, so the kernel maps those regions with 2 MiB entries
# Same binary both arms: the only variable is the backing. Sequence A B A B
# (never_pass1, always2_pass1, never_pass2, always2_pass2), cooldown between
# passes; every pass is the standard G5 matrix (scripts/g5_run_arm.sh, W1/W2
# at t=1/2/4). Analyse with scripts/g5_gain.py never_p1 never_p2 always_p1 always_p2.
# Usage: hp_ab_run.sh [engine] [outdir]      Env: COOL (s, 120), NRUNS (10),
#   A_MODEL, B_MODEL, SRC (canonical model for the A copy)
# Needs next to it: g5_run_arm.sh, g5_w2_prompt.txt. It writes nothing outside
# <outdir>, the A copy and run6.log, and never unmounts or deletes anything.
set -u
E=${1:-/tmp/colima/seam/repo/aarch64/build-thp/asm-llm}
OUT=${2:-/tmp/colima/seam/out/hp_ab}
COOL=${COOL:-120}
NRUNS=${NRUNS:-10}
W=/tmp/hp_ab2
SRC=${SRC:-/Users/trader/Documents/ZCode/Porting/llm-asm/models-bin/qwen3-0.6b-q8_0.asmbin}
A_MODEL=${A_MODEL:-$W/model4k.asmbin}
B_MODEL=${B_MODEL:-/mnt/hp_always2/model.asmbin}
P="Write a detailed step by step recipe for baking sourdough bread, including exact measurements and timings"
log(){ echo "[hp_ab $(date +%T)] $*"; }
mkdir -p "$OUT"
[ -f "$A_MODEL" ] || { log "A copy: cp $SRC -> $A_MODEL"; cp "$SRC" "$A_MODEL"; }
sync

log "engine: $E ($(stat -c %s "$E") B)"
log "THP: $(cat /sys/kernel/mm/transparent_hugepage/enabled) | shmem: $(cat /sys/kernel/mm/transparent_hugepage/shmem_enabled)"
grep -E "hp_(never|always)" /proc/mounts | sed 's/^/[hp_ab] mount: /'
ls -l "$A_MODEL" "$B_MODEL" | sed 's/^/[hp_ab] model: /'
grep -iE "huge" /proc/meminfo | grep -v "HugePages_\|Hugetlb" | sed 's/^/[hp_ab] meminfo: /'

smaps_of(){ # <pid> -> every VMA >= 16 MiB (the model, the arena) with its page state
  python3 - "$1" <<'PY'
import sys, re
pid = sys.argv[1]; cur = None; vmas = []
for line in open(f"/proc/{pid}/smaps"):
    if re.match(r"^[0-9a-f]+-[0-9a-f]+ ", line):
        cur = {"hdr": line.strip()}; vmas.append(cur)
    elif cur is not None:
        k, _, v = line.partition(":"); cur[k] = v.strip()
for v in vmas:
    a, b = v["hdr"].split()[0].split("-"); mib = (int(b, 16) - int(a, 16)) >> 20
    if mib >= 16 or re.search(r"model.*\.asmbin", v["hdr"]):
        print(f"[hp_ab]   {v['hdr']}\n[hp_ab]      size={mib}MiB KernelPageSize={v.get('KernelPageSize')} "
              f"Rss={v.get('Rss')} ShmemHugePages={v.get('ShmemHugePages')} "
              f"ShmemPmdMapped={v.get('ShmemPmdMapped')} AnonHugePages={v.get('AnonHugePages')}")
PY
}

pmd_kb(){ # <pid> -> ShmemPmdMapped (kB) of the model VMA
  python3 - "$1" <<'PY'
import sys, re
cur = None
for line in open(f"/proc/{sys.argv[1]}/smaps"):
    if re.match(r"^[0-9a-f]+-[0-9a-f]+ ", line):
        cur = line
    elif cur and re.search(r"model.*\.asmbin", cur) and line.startswith("ShmemPmdMapped:"):
        print(int(line.split()[1])); break
PY
}

verify(){ # <model> <label> -> mapping state 3 s into a decode; sets PMD_KB; rc 1 if the engine died
  local model=$1 lbl=$2 pid
  "$E" -m "$model" -p "$P" -n 600 -t 1 >/dev/null 2>&1 &
  pid=$!
  sleep 3
  if ! kill -0 "$pid" 2>/dev/null; then
    wait "$pid"; log "$lbl ($model): ENGINE DIED within 3 s, rc=$?"; return 1
  fi
  log "$lbl ($model), pid $pid, 3 s into the decode:"
  smaps_of "$pid"
  PMD_KB=$(pmd_kb "$pid")
  kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
  log "$lbl: model ShmemPmdMapped = ${PMD_KB} kB"
}

log "=== B2: does the THP engine map the model with 2 MiB entries? ==="
verify "$B_MODEL" "B huge=always tmpfs" || { log "HPAB FAILED"; echo "HPAB FAILED"; exit 1; }
B_PMD=$PMD_KB
verify "$A_MODEL" "A ext4 copy"        || { log "HPAB FAILED"; echo "HPAB FAILED"; exit 1; }
A_PMD=$PMD_KB
if [ "$B_PMD" -le 0 ]; then
  log "no 2 MiB mapping on B: A and B would be identical in backing -> no A/B"
  echo "HPAB STOP (no huge mapping on B)"; exit 1
fi
[ "$A_PMD" -gt 0 ] && log "WARNING: A has $((A_PMD / 1024)) MiB under 2 MiB entries too (control not clean)"
log "B has $((B_PMD / 1024)) MiB of the model under 2 MiB entries; A has $((A_PMD / 1024)) MiB"

pass(){ # <tag> <model>
  log "pass $1 -> $OUT/hp_$1.csv ($2, NRUNS=$NRUNS)"
  ( cd "$W" && NRUNS=$NRUNS BIN="$E" W2P="$W/g5_w2_prompt.txt" \
    bash g5_run_arm.sh "$2" 64 "$OUT/hp_$1.csv" )
}
log "=== B3: matrix A B A B, cooldown ${COOL}s between passes ==="
for p in 1 2; do
  pass "never_pass$p" "$A_MODEL";  log "cooldown ${COOL}s"; sleep "$COOL"
  pass "always2_pass$p" "$B_MODEL"
  if [ "$p" = 1 ]; then log "cooldown ${COOL}s"; sleep "$COOL"; fi
done
log "outputs:"; ls -l "$OUT"
log "HPAB DONE"; echo "HPAB DONE"
