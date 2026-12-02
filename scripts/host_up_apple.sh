#!/bin/bash
# host_up_apple.sh — bring a fresh Apple Silicon Mac up to "can run a G5 session".
#
# The engine is a Linux ELF (no macOS build), so it runs in a Linux VM under
# colima — the SAME venue as m2 (6 vCPU / 4 GB / vz) — inside the a64-perf
# container built from infra/Dockerfile.a64-perf. llama.cpp is built with the
# m2 flags (Release, -march=armv8.2-a+dotprod+fp16, GGML_NATIVE=OFF,
# GGML_METAL=OFF, GGML_OPENMP=OFF) so the pairing is comparable across Macs.
#
# Run from the coordination Mac AFTER pushing the tree (idempotent; every step
# is skipped when already done):
#   ssh m4 'mkdir -p ~/llm-asm/repo ~/llm-asm/golden ~/llm-asm/models-bin'
#   rsync -a repo/aarch64 m4:llm-asm/repo/
#   rsync -a scripts infra m4:llm-asm/
#   ssh m4 'bash -s' < scripts/host_up_apple.sh
# Env: WS=~/llm-asm  COLIMA_CPU=6  COLIMA_MEM=4  COLIMA_DISK=40
#      LLAMA_SHA=f6d944f6  LLAMA_URL=https://github.com/ggml-org/llama.cpp
#      LLAMA_MARCH=armv8.2-a+dotprod+fp16
# Data (model, GGUF, logits oracle) is copied from m2 afterwards — the script
# prints the exact commands under "NEXT". Only prerequisite: Homebrew.
set -u
WS="${WS:-$HOME/llm-asm}"
M4="${M4:-m4}"                    # ssh alias of THIS host as seen from the coordination Mac (for the NEXT printout)
COLIMA_CPU="${COLIMA_CPU:-6}"; COLIMA_MEM="${COLIMA_MEM:-4}"; COLIMA_DISK="${COLIMA_DISK:-40}"
LLAMA_SHA="${LLAMA_SHA:-f6d944f6}"
LLAMA_URL="${LLAMA_URL:-https://github.com/ggml-org/llama.cpp}"
LLAMA_MARCH="${LLAMA_MARCH:-armv8.2-a+dotprod+fp16}"
export PATH="/opt/homebrew/bin:$PATH"
step(){ echo; echo "=== $* ==="; }
die(){ echo "ABORT: $*" >&2; exit 1; }

step "0. preflight"
[ "$(uname -m)" = arm64 ] || die "not Apple Silicon (uname -m = $(uname -m))"
echo "chip: $(sysctl -n machdep.cpu.brand_string)   $(awk -v b="$(sysctl -n hw.memsize)" 'BEGIN{printf "%.0f", b/1073741824}') GiB RAM   macOS $(sw_vers -productVersion)"
free_gb=$(df -g "$HOME" | awk 'NR==2{print $4}')
echo "free disk: ${free_gb} GB on \$HOME"
[ "$free_gb" -ge 12 ] || die "need >= 12 GB free (docker image ~1 GB + llama build ~1.5 GB + model data 1.5 GB)"
[ -x /opt/homebrew/bin/brew ] || die "Homebrew not found at /opt/homebrew/bin/brew — install it first (brew.sh), no sudo needed afterwards"
[ -d "$WS/repo/aarch64" ] && [ -d "$WS/scripts" ] && [ -f "$WS/infra/Dockerfile.a64-perf" ] \
  || die "tree not pushed: need \$WS/repo/aarch64, \$WS/scripts, \$WS/infra (WS=$WS)"
mkdir -p "$WS/golden" "$WS/models-bin" "$WS/thirdparty"

step "1. brew packages (colima, docker)"
brew list colima >/dev/null 2>&1 || brew install colima
brew list docker >/dev/null 2>&1 || brew install docker
colima version 2>/dev/null | head -1; docker --version

step "2. colima VM (${COLIMA_CPU} vCPU / ${COLIMA_MEM} GB / vz)"
if ! colima status >/dev/null 2>&1; then
  colima start --cpu "$COLIMA_CPU" --memory "$COLIMA_MEM" --disk "$COLIMA_DISK" --vm-type vz
fi
colima status
# non-interactive ssh shells need /opt/homebrew/bin on PATH to find docker. This
# touches the user's shell config, so it is OPT-IN: run with ADD_ZSHENV=1.
if [ "${ADD_ZSHENV:-0}" = 1 ]; then
  grep -q "llm-asm env" ~/.zshenv 2>/dev/null || printf '\n# llm-asm env (added by host_up_apple.sh)\nexport PATH="/opt/homebrew/bin:$PATH"\n' >> ~/.zshenv
  echo "added PATH line to ~/.zshenv"
else
  echo "(~/.zshenv untouched; set ADD_ZSHENV=1 to add /opt/homebrew/bin to PATH for non-interactive ssh)"
fi
docker info --format 'docker server {{.ServerVersion}}, cpus {{.NCPU}}, mem {{.MemTotal}}' 2>/dev/null || die "docker not reachable after colima start"

step "3. build container image a64-perf (infra/Dockerfile.a64-perf)"
docker image inspect a64-perf >/dev/null 2>&1 || docker build -t a64-perf -f "$WS/infra/Dockerfile.a64-perf" "$WS/infra"
docker images --format '{{.Repository}}:{{.Tag}} {{.Size}}' | grep a64-perf

step "4. llama.cpp @ $LLAMA_SHA (llama-bench, m2 flags)"
if [ ! -d "$WS/thirdparty/llama.cpp/.git" ]; then
  git clone -q "$LLAMA_URL" "$WS/thirdparty/llama.cpp"
fi
git -C "$WS/thirdparty/llama.cpp" checkout -q "$LLAMA_SHA" || die "checkout $LLAMA_SHA failed"
if [ ! -x "$WS/thirdparty/llama.cpp/build-llama/bin/llama-bench" ]; then
  docker run --rm -v "$WS":/llm -w /llm/thirdparty/llama.cpp a64-perf bash -c \
    "cmake -B build-llama -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_METAL=OFF -DGGML_OPENMP=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DCMAKE_C_FLAGS='-march=$LLAMA_MARCH' -DCMAKE_CXX_FLAGS='-march=$LLAMA_MARCH' && cmake --build build-llama -j$COLIMA_CPU --target llama-bench" \
    || die "llama-bench build failed"
fi
"$WS/thirdparty/llama.cpp/build-llama/bin/llama-bench" --version 2>/dev/null | head -1 || echo "(llama-bench is a Linux ELF; it runs only inside the container)"

step "5. engine build + kernel gates (container, CWD=/llm/repo)"
docker run --rm -v "$WS":/llm -w /llm/repo a64-perf bash -c \
  "make -f aarch64/Makefile.aarch64 llm testmath && python3 ../scripts/test_math_a64.py aarch64/build/test_math | tail -1"

cat <<NEXT

=== NEXT (from the coordination Mac; $M4 = this host's ssh alias) ===
# data from m2 (streamed through this Mac, nothing stored here):
ssh m2 'cat ~/Documents/ZCode/Porting/llm-asm/models-bin/qwen3-0.6b-q8_0.asmbin' | ssh $M4 'cat > $WS/models-bin/qwen3-0.6b-q8_0.asmbin'
ssh m2 'cat ~/Documents/ZCode/Porting/llm-asm/models-bin/qwen3-0.6b-q8_0.gguf'   | ssh $M4 'cat > $WS/models-bin/qwen3-0.6b-q8_0.gguf'
ssh m2 'cat ~/Documents/ZCode/Porting/llm-asm/golden/g5/baseline_1row_logits.bin' | ssh $M4 'cat > $WS/golden/baseline_1row_logits.bin'
ssh $M4 'shasum -a 256 $WS/models-bin/*'      # asmbin must be 14dc92c1...2796
# verify (default kernel bit-exact on this host):
ssh $M4 'docker run --rm -v $WS:/llm -w /llm/repo a64-perf bash /llm/scripts/verify_fast.sh /llm/models-bin/qwen3-0.6b-q8_0.asmbin /llm/golden/baseline_1row_logits.bin'
# session (3 paired passes, ~80 min, unattended; the subshell-redirect form
# keeps ssh from hanging — macOS has no setsid):
ssh $M4 "( exec nohup docker run --rm --name g5-m4 -v $WS:/llm -w /llm a64-perf bash -c 'BIN=/llm/repo/aarch64/build/asm-llm W2P=/llm/scripts/g5_w2_prompt.txt NRUNS=10 scripts/g5_host_session.sh m4 /llm/models-bin/qwen3-0.6b-q8_0.asmbin /llm/models-bin/qwen3-0.6b-q8_0.gguf /llm/thirdparty/llama.cpp/build-llama/bin/llama-bench /llm/golden 3 180 dflt fast:--fast' > $WS/golden/m4_session.log 2>&1 < /dev/null ) > /dev/null 2>&1 & disown"
# progress:  ssh $M4 'tail -3 $WS/golden/m4_session.log'
# fetch + analyse:
rsync $M4:$WS/golden/ golden/m4/ && python3 scripts/g5_stats.py golden/m4 m4
NEXT
