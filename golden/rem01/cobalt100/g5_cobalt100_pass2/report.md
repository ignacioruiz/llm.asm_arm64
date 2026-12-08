# Gate-5 Benchmark Report — `azure-cobalt100`

## Platform Fingerprint
| Field | Value |
|---|---|
| **Family / Cloud** | `azure-cobalt100` (`azure`) |
| **Timestamp (UTC)** | `2026-12-08T18:15:43Z` |
| **OS / Kernel** | Ubuntu 24.04.5 LTS — `Linux llmrem 7.0.0-1020-azure #21~24.04.2-Ubuntu SMP PREEMPT Tue Nov 10 01:19:17 UTC 2026 aarch64 aarch64` |
| **Page Size / THP** | `4096 B` / `always [madvise] never` |
| **CPU / MIDR** | `Neoverse-N2` (`0x00000000410fd490`, `nproc=16`, `aff=16`) |
| **Caches** | L1d `None`, L2 `None` (sysfs `1024K`), L3 `None` |
| **HWCAP / ISA** | `0xeeffffff` / `0x73f7` (`dotprod=True`, `lse=True`, **`i8mm=True`**, `sve2=True`) |
| **NUMA / Cgroup** | nodes=`0` (count=`1`, auto-interleave=`False`) / cgroup `v2` (`cpu.max=None`) |
| **BW Probe (2 GB)** | status=`ok`, medians(GB/s)=`{'1': 22.38, '16': 220.9}`, est_weights=`0.633496 GB` |
| **Repo / Binaries** | `e254bc4` (dirty=`False`), `asm-llm=29120 B`, `thp=29232 B` |
| **Model (.asmbin)** | `v2` `fp16` (`dim=1024`, `layers=28`, `sha256=14dc92c18dfd4182…`) |
| **Model Mount** | `/mnt/huge tmpfs  rw,relatime,size=4194304k,inode64,huge=always` |
| **llama-bench** | `f6d944f6d` |

## Decode Throughput (tok/s, median)
| Threads | exact | --fast | --fast --no-i8mm | THP=1 --fast | i8mm/sdot | llama-bench | fast/llama | fast %BW |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 14.76 | 30.67 | 30.20 | 29.89 | 1.02x | 29.25 | 1.05x | 86.8% |
| 2 | 28.97 | 55.87 | 55.47 | 56.29 | 1.01x | 53.39 | 1.05x | 16.0% |
| 4 | 55.20 | 101.41 | 100.17 | 102.78 | 1.01x | 92.47 | 1.10x | 29.1% |
| 8 | 100.78 | 169.46 | 166.34 | 175.49 | 1.02x | 150.83 | 1.12x | 48.6% |
| 16 | 174.03 | 253.65 | 251.31 | 270.27 | 1.01x | 219.55 | 1.16x | 72.7% |

## Prefill Throughput (tok/s, median)
| Threads | exact | --fast | --fast --no-i8mm | THP=1 --fast | i8mm/sdot | llama-bench | fast/llama |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 18.60 | 93.82 | 68.26 | 88.99 | 1.37x | 41.97 | 2.24x |
| 2 | 36.96 | 159.86 | 123.59 | 159.04 | 1.29x | 83.79 | 1.91x |
| 4 | 70.94 | 283.57 | 222.90 | 282.53 | 1.27x | 167.38 | 1.69x |
| 8 | 128.89 | 442.28 | 373.61 | 458.27 | 1.18x | 289.12 | 1.53x |
| 16 | 216.64 | 620.03 | 555.30 | 651.69 | 1.12x | 565.01 | 1.10x |

## Determinism & Parity Guard
- PASS: fast == fast_no_i8mm == thp_fast identical across all reps/threads (sha=f3f8c124e17e)
