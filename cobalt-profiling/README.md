# cobalt-profiling/ — everything measured on the Azure Cobalt-100 VM

Collected 2026-11-30 at the user's request ("fetch all profiling results, logs,
flamegraph files"). One directory for the Cobalt material that is not already a
G5 statistic — phase profiles, flamegraphs, share charts, the kernel-level
probe — plus a complete mirror of the VM's `~/golden/` (raw matrices,
llama-bench CSVs, session logs). The statistics computed from these files live
in `../golden/g5/G5_RESULTS.txt` and `../notes/06-g5-assessment.md` (§2–3, §9).

Host: Azure Cobalt-100 bare metal, 4 vCPU / 8 GB, Neoverse-N2 (`lscpu` dump:
`../cobalt100-lscpu`), default engine = 2-block bit-exact kernel, model
`qwen3-0.6b-q8_0.asmbin` sha256 `14dc92c18dfd4182…`, pairing GGUF sha256
`563db96e8c701013…`, llama.cpp `f6d944f6`. Times below are US Eastern (the
collecting Mac's clock, same as the file mtimes); the session logs inside the
files print the VM's clock, UTC = EST + 5 h.

## 1. `profiling/fresh-2026-11-30/` — phase profile, current kernel, warm cache

Instrumented engine (`make prof` → `aarch64/build-prof/asm-llm-prof`, default
kernel, matmul.s/main.s of `9b406ed`), W1 prompt ("Write a detailed step by step
recipe for baking sourdough bread…", 31 prompt tokens, chat template), 64
generated tokens, page cache warm, host idle.

| file | what |
|---|---|
| `decode_t1.csv`, `decode_t4.csv` | stderr+stdout of one run each at `-t 1` / `-t 4`: token lists, the two `[asm-llm]` wall-time lines, then the per-phase table `# ctx,phase,ns,calls,ns_per_call` (prefill 15 rows + decode 16 rows) |
| `decode_t1.folded`, `decode_t4.folded` | flamegraph folded output of the same runs (`ctx;transformer_forward;phase ns`); `decode.folded`, `prefill.folded` = the t=1 run split per context |
| `prefill_t1_flame.svg`, `decode_t1_flame.svg`, `prefill_t4_flame.svg`, `decode_t4_flame.svg` | flamegraphs (tools/flamegraph.pl, counts in ns) |
| `prof_shares.png`, `prof_shares.svg` | `scripts/prof_chart.py`: stacked phase shares + µs per phase invocation (t=1) |
| `roofprobe_2026-11-30.txt` | raw output of `roofprobe/roofprobe.c` (below) |

| capture | wall decode | matmuls | qkv | gate_up | down | o_proj | lm_head | attention |
|---|---|---|---|---|---|---|---|---|
| t=1 decode (4098 ms instrumented) | 4097 ms | 96.3 % | 19.2 % | 29.0 % | 15.1 % | 9.2 % | 23.7 % | 2.9 % |
| t=4 decode (1074 ms) | 1073 ms | 92.6 % | 18.1 % | 26.0 % | 15.6 % | 10.3 % | 22.6 % | 4.3 % |
| t=1 prefill (1508 ms) | 1507 ms | 97.9 % | 25.8 % | 38.8 % | 20.3 % | 11.7 % | 1.4 % | 1.1 % |
| t=4 prefill (406 ms) | 405 ms | 92.9 % | 23.9 % | 34.4 % | 20.3 % | 13.1 % | 1.2 % | 3.4 % |

Reading notes: `calls` are laps — 1764 = 63 decode forwards × 28 layers (the
64th token needs no forward); `lm_head` is called twice per forward (2 row
ranges), so its per-call figure is half a token's lm-head; the instrumented
total reproduces the wall time to within 1 ms in every capture.

Earlier recaptures of the same t=1 run that morning landed on a just-rebooted,
cold-cache VM (prefill 5.1 s / 11.5 s / 6.6 s instead of ~1.5 s) and were
discarded; the files here are the final warm capture.

## 2. `profiling/session-1-original-2026-11-30/` — first capture (2026-11-29 19:46 EST)

| file | what |
|---|---|
| `cobalt_prof.csv` | the original capture, unmodified — **defect: the CSV header is fused to the first row** (`# ctx,phase,ns,calls,ns_per_cprefill:embed,…`): `prof.s` wrote 29 of the 32 header bytes (fixed in the port repo, `6db99c0`, `CSV_HDR_LEN`). Content is intact: prefill 1547 ms, decode 4165 ms at t=1 |
| `cobalt_prof.folded` | original folded stdout, unmodified — starts with the engine's generated-text line (stdout carries both), then the 31 phase lines |
| `prefill.folded`, `decode.folded`, `prefill_t1_flame.svg`, `decode_t1_flame.svg` | the same capture cleaned up: folded lines split per context (generated-text line dropped) and rendered |
| `cobalt_decode_flame.svg` | the flamegraph as rendered on 2026-11-29 (identical to `../golden/cobalt/cobalt_decode_flame.svg`) |

Engine tree at capture time: the default kernel as it stood on 2026-11-29
19:46 — between `cobalt_pass2.csv` (19:45) and the first 2-block matrix
(20:06), i.e. before the 2-block kernel.

## 3. `roofprobe/` — kernel-level scheme probe

`roofprobe.c` (same file as `../scripts/roofprobe.c`, kept here next to its
output): C intrinsics over the real weights, three schemes — mode 1 loads+SDOT
only, mode 2 = engine scheme (FP convert + horizontal reduce per 32-wide
block), mode 3 = llama scheme (fmla, one reduce per row). Usage:
`roofprobe <model.asmbin> <offset_hex> <M> <K> <scale_bytes> <iters>`, build
`gcc -O3 -march=armv8.2-a+dotprod+fp16`.

Result on the N2 (full text in `profiling/fresh-2026-11-30/roofprobe_2026-11-30.txt`):

| tensor | mode 2 (engine) | mode 3 (llama) | llama advantage |
|---|---|---|---|
| lm_head, DRAM-cold (155.6 MB, 3 runs) | 16.48–16.93 GB/s | 18.57–18.91 GB/s | +10–13 % |
| gate_proj L0, cache-resident (200 iters) | 22.25 GB/s | 27.30–27.39 GB/s | +23 % |

Caveat: **mode 1 with dropped caches is page-fault bound, not a bandwidth
number** — the first touch of an mmap'd 155 MB costs a major fault per 4 KiB
page, hence 0.12 GB/s. Warm, mode 1 reaches 42.78 GB/s (13.20 GB/s on its
first, still-cold iteration). The DRAM bandwidth roof of the VM was therefore
not established by this probe (`scripts/roofprobe_run.sh` adds a bandwidth
probe for later hosts); the mode 2 vs mode 3 comparison is unaffected — both
stream the same pages under identical conditions after mode 1's faults.

## 4. `golden/` — mirror of the VM's `~/golden/` (31 files)

Everything the VM had in `~/golden/` on 2026-11-30 12:43 EST. ★ = byte-identical
copy already committed under `../golden/cobalt/`; the others existed only on
the VM. Not mirrored (they never were in that directory): the session-1
profiler capture (see §2) and two standalone llama-bench CSVs in
`../golden/cobalt/` — `llama_bench_r3.csv` (= `cobalt_llama_bench.csv`) and
`llama_bench_r3a.csv` (the markdown-table run transcribed into the CSV shape),
both `--llama` inputs of the session-1 `--fast` analysis.

| group | files | what |
|---|---|---|
| first matrix, 2026-11-29 19:38–19:45 | `cobalt_pass1.csv` ★, `cobalt_pass2.csv` ★ | 2 passes, 7 runs/cell, default kernel before the 2-block change |
| 2-block kernel, 20:06–20:12 | `cobalt_2b_pass1.csv` ★, `cobalt_2b_pass2.csv` ★ | same matrix, 2-block kernel (the current default) |
| llama-bench, 2026-11-29 | `llama_bench_r1.csv` (19:17), `llama_bench_r2.csv` ★ (19:19), `llama_bench_sdot_r1.csv` ★, `llama_bench_sdot_r2.csv` ★ (20:33–20:34) | pairing build (`+dotprod+fp16+i8mm`) and the sdot-only build — the "i8mm is not llama's advantage" measurement (notes/06 §2) |
| `--fast` session 1, 2026-11-30 10:36–11:04 | `cobalt_dflt_pass{1,2}.csv` ★, `cobalt_fast_pass{1,2}.csv` ★, `cobalt_session.log` ★ | first dflt/fast interleaved session (2 passes × 7 runs), llama measured once at the end |
| llama re-run, 11:12 | `cobalt_llama_bench.csv`, `cobalt_llama_bench_full.txt` (its full output), `cobalt_llama_rerun.log` ★ | the session-1 llama-bench: first attempt produced 0 CSV rows (no `-o csv`), re-run with it |
| `cobalt2`, 2026-11-30 11:35–12:43 | `cobalt2_{dflt,fast}_pass{1,2,3}.csv` ★, `cobalt2_llama_pass{1,2,3}.csv` ★ (+ `.txt` full outputs), `cobalt2_llama_bench.csv`, `cobalt2_session.log` ★ | the 3-pass paired re-run with 10 runs/cell (the basis of the "on the threshold" verdict) |
| oracle | `baseline_1row_logits.bin` | copy of the m2 logits oracle that lived on the VM (md5 `2a05570d2a08ca849b8a71b837644286`); git-ignored (`*.bin`), present only in a local checkout |

Matrix CSV format (`scripts/g5_run_arm.sh`): `cell,run,prompt_tok,decode_ms,skip,gen_tokens…`
— W1 = chat-templated recipe prompt, W2 = raw long prompt (`scripts/g5_w2_prompt.txt`),
`t1/t2/t4` = threads; cells `W*-t*`, one line per measured run. llama-bench CSV =
`-o csv` rows: t = column 12, avg decode tokens/s = column 40.

Known defects in this material: the two empty split files committed on
2026-11-29 (`../golden/cobalt/decode.folded`, `prefill.folded` — 0 bytes, now
filled from §2); the fused header (§2); `cobalt_session.log` shows the
session-1 script shape (engine matrix first, llama once at the end) that was
replaced by the per-pass pairing in `g5_host_session.sh`.

## 5. Reproduce on a bare ARM Linux host

```bash
# profile: build the instrumented engine, run, render (flamegraph + charts need perl + matplotlib)
make -C repo -f aarch64/Makefile.aarch64 prof
repo/aarch64/build-prof/asm-llm-prof -m <model.asmbin> -p "Write a detailed step by step recipe for baking sourdough bread, including exact measurements and timings" -n 64 -t 1 > out/decode_t1.folded 2> out/decode_t1.csv
scripts/prof_run.sh render out 1
# scheme probe (lm_head offset 0x9830c0, M=151936, K=1024, fp16 scales = 2 B; gate_proj L0 offset 0xad89cc0, M=3072)
# — one call does both cold (drop_caches) and cache-resident runs + a bandwidth probe:
scripts/roofprobe_run.sh <model.asmbin> roofprobe.txt
# or by hand:
gcc -O3 -march=armv8.2-a+dotprod+fp16 -o roofprobe scripts/roofprobe.c
./roofprobe <model.asmbin> 9830c0 151936 1024 2 1      # after: echo 3 | sudo tee /proc/sys/vm/drop_caches
./roofprobe <model.asmbin> ad89cc0 3072 1024 2 200     # cache-resident
```

Tools: `repo/aarch64/prof.s` (+ `prof.s.inc`), `scripts/prof_run.sh`,
`scripts/prof_chart.py`, `scripts/roofprobe.c`, `tools/flamegraph.pl`.
