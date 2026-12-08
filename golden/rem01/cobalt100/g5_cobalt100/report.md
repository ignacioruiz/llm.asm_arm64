# Gate-5 Benchmark Report — `azure-cobalt100`

## Platform Fingerprint
| Field | Value |
|---|---|
| **Family / Cloud** | `azure-cobalt100` (`azure`) |
| **Timestamp (UTC)** | `2026-12-08T17:51:34Z` |
| **OS / Kernel** | Ubuntu 24.04.5 LTS — `Linux llmrem 7.0.0-1020-azure #21~24.04.2-Ubuntu SMP PREEMPT Tue Nov 10 01:19:17 UTC 2026 aarch64 aarch64` |
| **Page Size / THP** | `4096 B` / `always [madvise] never` |
| **CPU / MIDR** | `Neoverse-N2` (`0x00000000410fd490`, `nproc=16`, `aff=16`) |
| **Caches** | L1d `None`, L2 `None` (sysfs `1024K`), L3 `None` |
| **HWCAP / ISA** | `0xeeffffff` / `0x73f7` (`dotprod=True`, `lse=True`, **`i8mm=True`**, `sve2=True`) |
| **NUMA / Cgroup** | nodes=`0` (count=`1`, auto-interleave=`False`) / cgroup `v2` (`cpu.max=None`) |
| **BW Probe (2 GB)** | status=`ok`, medians(GB/s)=`{'1': 22.16, '16': 267.52}`, est_weights=`0.633496 GB` |
| **Repo / Binaries** | `e254bc4` (dirty=`False`), `asm-llm=29120 B`, `thp=29232 B` |
| **Model (.asmbin)** | `v2` `fp16` (`dim=1024`, `layers=28`, `sha256=14dc92c18dfd4182…`) |
| **Model Mount** | `/mnt/huge tmpfs  rw,relatime,size=4194304k,inode64,huge=always` |
| **llama-bench** | `f6d944f6d` |

## Decode Throughput (tok/s, median)
| Threads | exact | --fast | --fast --no-i8mm | THP=1 --fast | i8mm/sdot | llama-bench | fast/llama | fast %BW |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 14.71 | 30.70 | 30.14 | 30.09 | 1.02x | 29.15 | 1.05x | 87.8% |
| 2 | 28.94 | 55.87 | 55.50 | 56.39 | 1.01x | 52.88 | 1.06x | 13.2% |
| 4 | 55.33 | 100.66 | 100.13 | 103.16 | 1.01x | 92.27 | 1.09x | 23.8% |
| 8 | 101.71 | 170.84 | 168.17 | 174.45 | 1.02x | 147.48 | 1.16x | 40.5% |
| 16 | 172.21 | 247.92 | 250.50 | 265.55 | 0.99x | 215.96 | 1.15x | 58.7% |

## Prefill Throughput (tok/s, median)
| Threads | exact | --fast | --fast --no-i8mm | THP=1 --fast | i8mm/sdot | llama-bench | fast/llama |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 18.53 | 92.69 | 68.83 | 89.47 | 1.35x | 42.00 | 2.21x |
| 2 | 37.14 | 160.39 | 123.70 | 159.04 | 1.30x | 84.00 | 1.91x |
| 4 | 71.28 | 278.94 | 223.18 | 281.28 | 1.25x | 167.55 | 1.66x |
| 8 | 129.36 | 448.45 | 373.38 | 456.11 | 1.20x | 289.15 | 1.55x |
| 16 | 213.84 | 610.85 | 555.94 | 643.70 | 1.10x | 565.38 | 1.08x |

## Determinism & Parity Guard
- PASS: fast == fast_no_i8mm == thp_fast identical across all reps/threads (sha=f3f8c124e17e)
