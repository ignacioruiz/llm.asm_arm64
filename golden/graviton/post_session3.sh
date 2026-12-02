#!/bin/bash
# post_session3.sh — does llama.cpp stream the GGUF's DUPLICATED embedding table in decode?
# The G5 gate's bandwidth-normalization factor 1.2611 assumes it does (llama 798.5 vs our
# 633.2 MB/token). Decode looks the input token up with get_rows, so it should not.
# Method: drop the page cache, run ONE cold decode (llama-bench -t 1 -n 16 -r 1), then ask
# the kernel (mincore) which pages of the GGUF are resident again, per region:
#   whole file resident      -> both tables touched -> 798.5 MB/token -> factor justified
#   ~633 MB, one table cold  -> the duplicate is not streamed -> the factor is a file-size
#                               artefact and the raw ratio IS the bandwidth ratio
# Same for the engine's asmbin (one table) as the control.
# Usage: bash golden/post_session3.sh   (waits for post_session2.sh; log post_session3.log)
set -u
WS=$HOME/llm-asm; cd "$WS" || exit 1
GGUF=$WS/models/qwen3-0.6b-q8_0.gguf; ASM=$WS/models/qwen3-0.6b-q8_0.asmbin
LL=$WS/thirdparty/llama.cpp; G=golden; LB=$LL/build-llama/bin/llama-bench
log(){ echo "[post3 $(date -u +%T)Z] $*"; }
step(){ echo; echo "=== $* ==="; }
cached(){ awk '/^Cached:/{printf "%d", $2/1024}' /proc/meminfo; }
cat > /tmp/resident.py <<'PY'
# resident.py <file> [gguf]  — resident (page-cached) bytes of a file, whole and per GGUF region
import ctypes, mmap, os, sys
path = sys.argv[1]; f = open(path, "rb"); size = os.path.getsize(path)
mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)   # private mapping: writable buffer for ctypes, no copy unless written
libc = ctypes.CDLL(None, use_errno=True); ps = os.sysconf("SC_PAGE_SIZE")
n = (size + ps - 1) // ps; vec = (ctypes.c_ubyte * n)()
addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
rc = libc.mincore(ctypes.c_void_p(addr), ctypes.c_size_t(size), vec)
if rc != 0: sys.exit(f"mincore failed: errno {ctypes.get_errno()}")
def resident(a, b):
    p0, p1 = a // ps, min(n, (b + ps - 1) // ps)
    return sum(1 for i in range(p0, p1) if vec[i] & 1) * ps, (p1 - p0) * ps
print(f"  whole file: {resident(0, size)[0]/2**20:8.1f} MiB resident of {size/2**20:.1f} MiB "
      f"({100*resident(0, size)[0]/size:5.1f} %)")
if len(sys.argv) > 2:
    from gguf import GGUFReader
    r = GGUFReader(path, "r"); T = {t.name: (t.data_offset, t.n_bytes) for t in r.tensors}
    blk = [(o, o + nb) for k, (o, nb) in T.items() if k.startswith("blk.")]
    regions = [("header + KV + tokenizer", 0, min(T["token_embd.weight"][0], T["output.weight"][0]))] if "token_embd.weight" in T else []
    for name in ("token_embd.weight", "output.weight", "output_norm.weight"):
        if name in T: regions.append((name, T[name][0], T[name][0] + T[name][1]))
    regions.append(("28 transformer blocks", min(a for a, _ in blk), max(b for _, b in blk)))
    for name, a, b in sorted(regions, key=lambda x: x[1]):
        res, tot = resident(a, b)
        print(f"  {name:26s} {res/2**20:8.1f} MiB resident of {tot/2**20:8.1f}  ({100*res/tot:5.1f} %)  [offset {a}]")
PY
step "0. wait for post_session2.sh"
until grep -q "POST2 DONE" post_session2.log 2>/dev/null; do sleep 20; done
log "post_session2.sh is done"

step "1. llama.cpp, cold: caches dropped -> llama-bench -t 1 -n 16 -r 1 -> mincore"
venv/bin/python /tmp/resident.py "$GGUF" gguf | sed 's/^/before:/'
sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null
echo "Cached after drop_caches: $(cached) MiB"
venv/bin/python /tmp/resident.py "$GGUF" gguf | sed 's/^/dropped:/'
( export LD_LIBRARY_PATH="$(dirname "$LB")"; "$LB" -m "$GGUF" -t 1 -p 0 -n 16 -ngl 0 -r 1 -o csv ) > "$G/graviton_llama_cold16.txt" 2>&1
echo "llama-bench rc=$?  Cached after the run: $(cached) MiB   (cold 16-token run, not a rate measurement)"
venv/bin/python /tmp/resident.py "$GGUF" gguf | tee "$G/graviton_llama_cold16_resident.txt"

step "2. control: the engine's asmbin (one table), cold, default kernel -n 16 -t 1"
sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null
"$WS/repo/aarch64/build/asm-llm" -m "$ASM" -p "Write a detailed step by step recipe for baking sourdough bread" -n 16 -t 1 >/dev/null 2>&1
echo "engine rc=$?  Cached after the run: $(cached) MiB"
venv/bin/python /tmp/resident.py "$ASM" | tee -a "$G/graviton_llama_cold16_resident.txt"
log "POST3 DONE"
