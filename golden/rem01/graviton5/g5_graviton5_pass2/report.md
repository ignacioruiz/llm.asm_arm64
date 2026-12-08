# Gate-5 Benchmark Report — `aws-graviton5`

## Platform Fingerprint
| Field | Value |
|---|---|
| **Family / Cloud** | `aws-graviton5` (`aws`) |
| **Timestamp (UTC)** | `2026-12-06T20:10:06Z` |
| **OS / Kernel** | Ubuntu 24.04.5 LTS — `Linux ip-172-31-5-16 7.0.0-1021-aws #22~24.04.1-Ubuntu SMP PREEMPT Wed Dec  2 14:44:05 UTC 2026 aarch64 aarch64` |
| **Page Size / THP** | `4096 B` / `always [madvise] never` |
| **CPU / MIDR** | `Neoverse-V3` (`0x00000000410fd841`, `nproc=16`, `aff=16`) |
| **Caches** | L1d `None`, L2 `None` (sysfs `2048K`), L3 `None` |
| **HWCAP / ISA** | `0xeff3ffff` / `0x801bf3bf` (`dotprod=True`, `lse=True`, **`i8mm=True`**, `sve2=True`) |
| **NUMA / Cgroup** | nodes=`0` (count=`1`, auto-interleave=`False`) / cgroup `v2` (`cpu.max=None`) |
| **BW Probe (2 GB)** | status=`ok`, medians(GB/s)=`{'1': 30.11, '16': 89.31}`, est_weights=`0.633496 GB` |
| **Repo / Binaries** | `9b0a4e0` (dirty=`False`), `asm-llm=29120 B`, `thp=29232 B` |
| **Model (.asmbin)** | `v2` `fp16` (`dim=1024`, `layers=28`, `sha256=14dc92c18dfd4182…`) |
| **Model Mount** | `/mnt/huge tmpfs  rw,relatime,size=4194304k,inode64,huge=always` |
| **llama-bench** | `f6d944f6d` |

## Decode Throughput (tok/s, median)
| Threads | exact | --fast | --fast --no-i8mm | THP=1 --fast | i8mm/sdot | llama-bench | fast/llama | fast %BW |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32.96 | 47.38 | 47.15 | 49.39 | 1.00x | 47.73 | 0.99x | 99.7% |
| 2 | 57.76 | 82.34 | 84.15 | 82.86 | 0.98x | 83.58 | 0.99x | 58.4% |
| 4 | 100.40 | 133.05 | 135.33 | 142.36 | 0.98x | 134.77 | 0.99x | 94.4% |
| 8 | 162.61 | 184.82 | 198.43 | 200.35 | 0.93x | 181.57 | 1.02x | 131.1% |
| 16 | 188.77 | 186.83 | 176.72 | 193.24 | 1.06x | 185.72 | 1.01x | 132.5% |

## Prefill Throughput (tok/s, median)
| Threads | exact | --fast | --fast --no-i8mm | THP=1 --fast | i8mm/sdot | llama-bench | fast/llama |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 39.70 | 144.18 | 124.29 | 146.60 | 1.16x | 55.14 | 2.61x |
| 2 | 69.22 | 243.74 | 213.57 | 244.28 | 1.14x | 110.36 | 2.21x |
| 4 | 120.60 | 404.01 | 361.39 | 407.50 | 1.12x | 216.39 | 1.87x |
| 8 | 196.40 | 564.42 | 535.48 | 591.74 | 1.05x | 377.01 | 1.50x |
| 16 | 233.60 | 616.42 | 615.77 | 654.37 | 1.00x | 732.69 | 0.84x |

## Determinism & Parity Guard
- PASS: fast == fast_no_i8mm == thp_fast identical across all reps/threads (sha=f3f8c124e17e)
