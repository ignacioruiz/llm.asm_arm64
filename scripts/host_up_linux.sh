#!/bin/bash
# host_up_linux.sh — bring a fresh ARM64 Linux host (a cloud VM: Azure
# Cobalt-100, AWS Graviton) up to "can run a G5 session".
#
# Venue difference vs host_up_apple.sh: NO container. The engine is a Linux
# ELF and runs natively; llama.cpp is built on the host with the Cobalt pairing
# flags (-march=armv8.2-a+dotprod+fp16+i8mm, GGML_NATIVE=OFF, no METAL/OPENMP),
# so Graviton pairs with Cobalt the way the Macs pair with m2.
#
# What it adds to the host (all reversible; a disposable VM is just destroyed):
#   apt (sudo) : build-essential cmake git curl ca-certificates python3 python3-venv
#   venv       : $WS/venv = numpy pyyaml gguf sentencepiece torch transformers
#                (torch/transformers only for convert_hf_to_gguf.py)
#   files      : $WS/{repo,scripts,models,thirdparty,golden}, ~6 GB
# Undo: rm -rf "$WS"; sudo apt-get remove --autoremove build-essential cmake git curl
# It never edits shell rc files or system config.
#
# Run on the host after pushing the tree (idempotent; done steps are skipped):
#   ssh graviton 'mkdir -p ~/llm-asm/repo ~/llm-asm/golden'
#   rsync -a --exclude=.git repo/ graviton:llm-asm/repo/
#   rsync -a --exclude=__pycache__ scripts graviton:llm-asm/
#   scp golden/m4/baseline_1row_logits.bin graviton:llm-asm/golden/   # m2 logits oracle
#   ssh -n graviton "( cd ~/llm-asm && exec setsid nohup bash scripts/host_up_linux.sh > host_up.log 2>&1 < /dev/null ) > /dev/null 2>&1 & disown"
#   ssh -n graviton 'tail -5 ~/llm-asm/host_up.log'        # ends with "HOST UP"
# Env: WS=$HOME/llm-asm  JOBS=$(nproc)
#      HF=https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main
#      ASMBIN_SHA=14dc92c18dfd4182  GGUF_SHA=563db96e8c701013   (first 16 hex digits)
#      LLAMA_SHA=f6d944f6d5d3fd08e21414811d592a68d1f2c558  LLAMA_URL=https://github.com/ggml-org/llama.cpp
#      LLAMA_MARCH=armv8.2-a+dotprod+fp16+i8mm       -> build-llama
#      LLAMA_MARCH2=<unset>  2nd pairing build      -> build-llama2 (optional; e.g.
#                  armv9-a+sve2+i8mm+bf16+sve-b16b16 for the SVE paths on Graviton 5 —
#                  gcc's feature names, not /proc/cpuinfo's: +i8mm, +sve-b16b16)
set -u
WS="${WS:-$HOME/llm-asm}"
JOBS="${JOBS:-$(nproc)}"
HF="${HF:-https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main}"
ASMBIN_SHA="${ASMBIN_SHA:-14dc92c18dfd4182}"
GGUF_SHA="${GGUF_SHA:-563db96e8c701013}"
LLAMA_SHA="${LLAMA_SHA:-f6d944f6d5d3fd08e21414811d592a68d1f2c558}"
LLAMA_URL="${LLAMA_URL:-https://github.com/ggml-org/llama.cpp}"
LLAMA_MARCH="${LLAMA_MARCH:-armv8.2-a+dotprod+fp16+i8mm}"
LLAMA_MARCH2="${LLAMA_MARCH2:-}"
HFDIR="$WS/models/qwen3-0.6b"; ASMBIN="$WS/models/qwen3-0.6b-q8_0.asmbin"
F16="$WS/models/qwen3-0.6b-f16.gguf"; GGUF="$WS/models/qwen3-0.6b-q8_0.gguf"
LL="$WS/thirdparty/llama.cpp"
PY="$WS/venv/bin/python"
ENGINE="$WS/repo/aarch64/build/asm-llm"

step(){ echo; echo "=== $* ==="; }
die(){ echo "ABORT: $*" >&2; echo "HOST UP FAILED at: $*"; exit 1; }
t0=$(date +%s)
elapsed(){ echo "[t+$(( $(date +%s) - t0 ))s]"; }

step "0. preflight"
[ "$(uname -m)" = aarch64 ] || die "not aarch64 (uname -m = $(uname -m))"
for f in repo/aarch64/Makefile.aarch64 repo/scripts/export_weights.py scripts/g5_host_session.sh \
         scripts/verify_fast.sh scripts/test_math_a64.py golden/baseline_1row_logits.bin; do
  [ -f "$WS/$f" ] || die "tree not pushed: missing \$WS/$f"
done
free_gb=$(df -BG "$WS" | awk 'NR==2{gsub("G","",$4); print $4}')
need_gb=2                                   # headroom
[ -s "$ASMBIN" ] || need_gb=$((need_gb + 3))          # HF download 1.5 GB + asmbin 0.6 GB
[ -s "$GGUF" ] || need_gb=$((need_gb + 4))            # f16 GGUF 1.5 GB + Q8_0 GGUF 0.8 GB
[ -x "$LL/build-llama/bin/llama-bench" ] || need_gb=$((need_gb + 1))
[ "$free_gb" -ge "$need_gb" ] || die "need >= ${need_gb} GB free on \$WS (have ${free_gb}G)"
. /etc/os-release; echo "os: $PRETTY_NAME  kernel $(uname -r)  $(hostname)"
lscpu | grep -E 'Model name|^CPU\(s\)|L1d|L2|L3' | sed 's/   */ /g'
echo "RAM: $(free -g | awk 'NR==2{print $2}') GiB   free disk: ${free_gb}G"
for f in asimddp asimdhp i8mm bf16 sve sve2 svei8mm svebf16; do
  if grep -qw -m1 "$f" /proc/cpuinfo; then echo "cpu flag: $f"; else echo "cpu flag: $f (absent)"; fi
done
# AWS only (best effort; other clouds print nothing)
tok=$(curl -s -m 2 -X PUT "http://169.254.169.254/latest/api/token" -H "X-aws-ec2-metadata-token-ttl-seconds: 60" 2>/dev/null)
if [ -n "$tok" ]; then
  echo "ec2 instance-type: $(curl -s -m 2 -H "X-aws-ec2-metadata-token: $tok" http://169.254.169.254/latest/meta-data/instance-type)   az: $(curl -s -m 2 -H "X-aws-ec2-metadata-token: $tok" http://169.254.169.254/latest/meta-data/placement/availability-zone)"
fi

step "1. build tools (apt, sudo)"
if command -v aarch64-linux-gnu-as >/dev/null && command -v make >/dev/null && command -v cmake >/dev/null \
   && command -v g++ >/dev/null && command -v git >/dev/null && command -v curl >/dev/null; then
  echo "already present"
else
  export DEBIAN_FRONTEND=noninteractive
  sudo -E apt-get update -qq || die "apt-get update failed"
  sudo -E apt-get install -y -qq --no-install-recommends \
      build-essential cmake git curl ca-certificates python3 python3-venv || die "apt install failed"
fi
echo "$(aarch64-linux-gnu-as --version | head -1)"
echo "$(make --version | head -1) | $(cmake --version | head -1) | $(g++ --version | head -1) | $(git --version)"
echo "python3: $(python3 --version)"; elapsed

step "2. python venv (\$WS/venv: numpy pyyaml gguf sentencepiece transformers torch)"
if ! "$PY" -c 'import numpy, yaml, gguf, sentencepiece, torch, transformers' 2>/dev/null; then
  [ -x "$PY" ] || python3 -m venv "$WS/venv" || die "python3 -m venv failed (is python3-venv installed?)"
  "$WS/venv/bin/pip" install -q numpy pyyaml gguf sentencepiece transformers || die "pip install failed"
  "$PY" -c 'import torch' 2>/dev/null \
    || "$WS/venv/bin/pip" install -q torch \
    || "$WS/venv/bin/pip" install -q torch --index-url https://download.pytorch.org/whl/cpu \
    || die "torch install failed"
fi
"$PY" -c 'import numpy, yaml, sentencepiece, torch, transformers; from importlib.metadata import version
print("venv ok: numpy", numpy.__version__, "torch", torch.__version__, "transformers", transformers.__version__,
      "gguf", version("gguf"), "sentencepiece", sentencepiece.__version__)'; elapsed

step "3. model: HF -> asmbin (sha256 prefix $ASMBIN_SHA)"
mkdir -p "$HFDIR"
for f in config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt model.safetensors; do
  if [ -s "$HFDIR/$f" ]; then echo "have $f"; continue; fi
  echo "download $f"
  curl -sSL --retry 3 -o "$HFDIR/$f.part" "$HF/$f" || die "download $f failed"
  mv "$HFDIR/$f.part" "$HFDIR/$f"
done
ls -l "$HFDIR" | awk '{print $5, $9}'
if [ ! -s "$ASMBIN" ]; then
  "$PY" "$WS/repo/scripts/export_weights.py" --model-dir "$HFDIR" --out "$ASMBIN" --scale-dtype fp16 \
    || die "export_weights failed"
fi
sha=$(sha256sum "$ASMBIN" | cut -c1-16)
echo "asmbin sha256 (first 16): $sha  ($(du -h "$ASMBIN" | cut -f1))"
[ "$sha" = "$ASMBIN_SHA" ] || die "asmbin sha mismatch (want $ASMBIN_SHA)"; elapsed

step "4. llama.cpp @ ${LLAMA_SHA:0:8} (llama-bench + llama-quantize, -march=$LLAMA_MARCH)"
[ -d "$LL/.git" ] || { mkdir -p "$LL" && git -C "$LL" init -q && git -C "$LL" remote add origin "$LLAMA_URL"; }
if ! git -C "$LL" rev-parse -q --verify HEAD >/dev/null 2>&1; then
  git -C "$LL" fetch -q --depth 1 origin "$LLAMA_SHA" || die "git fetch $LLAMA_SHA failed"
  git -C "$LL" checkout -q FETCH_HEAD || die "checkout $LLAMA_SHA failed"
fi
[ "$(git -C "$LL" rev-parse HEAD)" = "$LLAMA_SHA" ] || die "llama.cpp HEAD != $LLAMA_SHA"
build_llama(){ # <build-dir> <march>
  if [ -x "$LL/$1/bin/llama-bench" ] && [ -x "$LL/$1/bin/llama-quantize" ]; then echo "$1: already built"; return; fi
  cmake -S "$LL" -B "$LL/$1" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_METAL=OFF -DGGML_OPENMP=OFF \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
        -DCMAKE_C_FLAGS="-march=$2" -DCMAKE_CXX_FLAGS="-march=$2" > "$WS/cmake-$1.log" 2>&1 \
    || { tail -15 "$WS/cmake-$1.log"; die "cmake configure $1 failed"; }
  cmake --build "$LL/$1" -j "$JOBS" --target llama-bench llama-quantize > "$WS/build-$1.log" 2>&1 \
    || { tail -15 "$WS/build-$1.log"; die "cmake build $1 failed"; }
  echo "$1: built ($(ls -l "$LL/$1/bin/llama-bench" | awk '{print $5}') bytes)"
}
build_llama build-llama "$LLAMA_MARCH"; elapsed

step "5. GGUF: convert_hf_to_gguf (f16) + llama-quantize Q8_0 (sha256 prefix $GGUF_SHA)"
# The on-host conversion only reproduces the m2 GGUF byte-for-byte with the same
# gguf-py/transformers versions m2 had; otherwise it is kept as $GGUF.vmconvert
# and the canonical file must be copied from m2 (scripts/gguf_diff.py shows why).
if [ ! -s "$F16" ]; then
  "$PY" "$LL/convert_hf_to_gguf.py" "$HFDIR" --outfile "$F16" --outtype f16 > "$WS/convert.log" 2>&1 \
    || { tail -15 "$WS/convert.log"; rm -f "$F16"; die "convert_hf_to_gguf failed"; }
fi
if [ ! -s "$GGUF" ] && [ ! -s "$GGUF.vmconvert" ]; then
  "$LL/build-llama/bin/llama-quantize" "$F16" "$GGUF" Q8_0 > "$WS/quantize.log" 2>&1 \
    || { tail -15 "$WS/quantize.log"; rm -f "$GGUF"; die "llama-quantize failed"; }
  sha=$(sha256sum "$GGUF" | cut -c1-16)
  if [ "$sha" != "$GGUF_SHA" ]; then
    mv "$GGUF" "$GGUF.vmconvert"
    die "this host's convert+quantize gives gguf sha256 $sha, not the canonical $GGUF_SHA (kept as \$(basename $GGUF).vmconvert). Copy the canonical GGUF from m2 to $GGUF and re-run."
  fi
fi
sha=$(sha256sum "$GGUF" | cut -c1-16)
echo "gguf sha256 (first 16): $sha  ($(du -h "$GGUF" | cut -f1))"
[ "$sha" = "$GGUF_SHA" ] || die "gguf at $GGUF is not the canonical file (want $GGUF_SHA)"; elapsed

step "6. engine build + kernel gates"
if ! make -C "$WS/repo" -f aarch64/Makefile.aarch64 llm testmath > "$WS/build_engine.log" 2>&1; then
  tail -20 "$WS/build_engine.log"; die "engine build failed"
fi
tail -2 "$WS/build_engine.log"
sha256sum "$WS/repo/aarch64/matmul.s" "$WS/repo/aarch64/main.s" | sed 's/^/source /'
gate=$("$PY" "$WS/scripts/test_math_a64.py" "$WS/repo/aarch64/build/test_math" 2>&1 | tail -1)
echo "gates: $gate"
case "$gate" in *"ALL STAGE 1C/1D GATES PASSED"*) ;; *) die "kernel gates failed";; esac

step "7. verify_fast: default kernel == m2 logits oracle at t=1/2/4; --fast banner + chain"
( cd "$WS/repo" && PATH="$WS/venv/bin:$PATH" bash "$WS/scripts/verify_fast.sh" "$ASMBIN" "$WS/golden/baseline_1row_logits.bin" ) \
  || die "verify_fast failed"; elapsed

step "8. quiescence (boot-time background work must be over before measuring)"
if command -v cloud-init >/dev/null 2>&1; then
  timeout 600 cloud-init status --wait >/dev/null 2>&1
  cloud-init status 2>/dev/null | head -1
fi
busy=?; load=?
for i in $(seq 1 120); do          # up to 10 min
  load=$(cut -d' ' -f1 /proc/loadavg)
  # the units that actually run package work; unattended-upgrades.service only waits for
  # shutdown and snapd.seeded.service stays "active (exited)" once seeding is DONE
  busy=$(systemctl is-active apt-daily.service apt-daily-upgrade.service packagekit.service 2>/dev/null | grep -c '^active$')
  if [ "$busy" = 0 ] && awk -v l="$load" 'BEGIN{exit !(l < 0.5)}'; then break; fi
  sleep 5
done
echo "load1 $load, apt/packagekit services still active: $busy (waited $((i*5))s); snapd seeded: $(systemctl is-active snapd.seeded.service 2>/dev/null)"
systemctl list-timers --all 2>/dev/null | grep -E 'apt|snap|unattended|update-notifier' | sed 's/^/timer: /'
[ "$busy" = 0 ] || echo "WARNING: background work still running — do not measure yet"
[ -n "$LLAMA_MARCH2" ] && { step "9. optional 2nd pairing build (-march=$LLAMA_MARCH2)"; build_llama build-llama2 "$LLAMA_MARCH2"; elapsed; }

cat <<NEXT

=== HOST UP (total $(($(date +%s) - t0))s) — G5 session from here, CWD=\$WS ===
cd $WS && setsid nohup env BIN=$ENGINE W2P=$WS/scripts/g5_w2_prompt.txt NRUNS=10 \\
  scripts/g5_host_session.sh graviton models/qwen3-0.6b-q8_0.asmbin models/qwen3-0.6b-q8_0.gguf \\
  $LL/build-llama/bin/llama-bench golden 3 180 dflt fast:--fast > golden/graviton_session.log 2>&1 < /dev/null &
# progress: tail -3 $WS/golden/graviton_session.log   (ends with "ALL DONE")
NEXT
echo "HOST UP"
