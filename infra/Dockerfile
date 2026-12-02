# infra/Dockerfile — the evaluator's image: build the AArch64 engine and ship
# nothing but it. Two stages:
#   build   : Debian + binutils (aarch64-linux-gnu-as/ld) + make. Runs natively
#             on the build host, x86-64 or ARM64: the engine is assembled and
#             statically linked, so no emulation is needed to BUILD it.
#   runtime : FROM scratch + the ~67 KB static ELF (zero libc, zero runtime
#             dependencies). Platform: linux/arm64.
# Build context = the repository root (sources in aarch64/; the .dockerignore
# ships only those). With the aarch64/ tree elsewhere: --build-arg SRC=<dir>.
#
#   docker build --platform linux/arm64 -t llm-asm-a64 -f infra/Dockerfile .
#   docker run --rm --platform linux/arm64 -v "$PWD/models:/m:ro" llm-asm-a64 \
#       -m /m/qwen3-0.6b-q8_0.asmbin -p "Hi" -n 32 --print-tokens
#
# Requires BuildKit (docker buildx; the legacy builder cannot resolve
# $BUILDPLATFORM): Docker Desktop has it; Homebrew `brew install docker-buildx`,
# Debian/Ubuntu `apt install docker-buildx-plugin`.
# The development/benchmark environment (gates, numpy reference, llama.cpp
# pairing; Linux arm64 only) is infra/Dockerfile.a64-perf.

FROM --platform=$BUILDPLATFORM debian:bookworm-slim AS build
# binutils-aarch64-linux-gnu is the native binutils on arm64 Debian and the
# cross binutils on amd64; the Makefile already calls aarch64-linux-gnu-as/ld.
RUN apt-get update && apt-get install -y --no-install-recommends \
        binutils-aarch64-linux-gnu make \
    && rm -rf /var/lib/apt/lists/*
ARG SRC=.
WORKDIR /src
COPY ${SRC}/aarch64/ /src/aarch64/
RUN make -f aarch64/Makefile.aarch64 llm

FROM scratch
COPY --from=build /src/aarch64/build/asm-llm /asm-llm
ENTRYPOINT ["/asm-llm"]
