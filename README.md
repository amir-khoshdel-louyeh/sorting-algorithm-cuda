# CPU vs. GPU Sorting — CUDA Benchmark

A measured comparison of single-threaded `std::sort` against NVIDIA Thrust's `thrust::sort`, including host↔device transfer, across dataset sizes from 1,000 to 5,000,000 elements.

![CPU vs GPU sorting benchmark](assets/benchmark_chart.png)

`C++17` · `CUDA / Thrust` · Systems benchmarking · Complete

## At a glance

| | |
|---|---|
| **Question** | At what input size does a GPU sort beat a CPU sort once memory transfer is included? |
| **Implementations** | `std::sort` (one CPU thread) vs. `thrust::sort` (H2D + sort + D2H) |
| **Method** | 3 runs per size, median reported, CUDA context pre-warmed |
| **Correctness** | Element-wise `std::equal` on every run; mismatch exits non-zero |
| **Measured crossover** | **~10,000 elements** |
| **Best measured speed-up** | **29.3× at 5M elements** (147.4 ms → 5.0 ms) |
| **Environment** | RTX 5070 Laptop, CUDA 13.5, Linux |
| **Role** | Solo — CUDA implementation, benchmark harness, analysis |

## Overview

GPU sorting demos often report a single large-N result, or time the first CUDA call and quietly include driver initialization. Both distort the answer. This benchmark fixes the second problem explicitly: it pre-warms the CUDA context with a one-element sort, then measures three runs per size and reports the median. GPU timing includes the host-to-device copy, the sort and the device-to-host copy, so the speed-up is end-to-end rather than kernel-only.

The result is a clean crossover story: below ~10k elements the fixed cost of a device round-trip dominates; above it, parallelism wins quickly, reaching roughly 8.5× at 100k and 29× at 5M.

## Results

Measured with `python scripts/plot_results.py` (RTX 5070 Laptop, CUDA 13.5, 3-run median, data generated with `srand(1337)`):

| Elements | CPU `std::sort` | GPU `thrust::sort` (end-to-end) | Speed-up |
|---:|---:|---:|---:|
| 1,000 | **0.022 ms** | 0.051 ms | 0.4× |
| 10,000 | 0.313 ms | **0.202 ms** | 1.5× |
| 50,000 | 1.473 ms | 0.281 ms | 5.2× |
| 100,000 | 2.960 ms | 0.350 ms | 8.5× |
| 200,000 | 5.803 ms | 0.469 ms | 12.4× |
| 500,000 | 14.904 ms | 0.764 ms | 19.5× |
| 1,000,000 | 29.967 ms | 1.145 ms | 26.2× |
| 2,000,000 | 58.861 ms | 2.254 ms | 26.1× |
| 5,000,000 | 147.362 ms | 5.030 ms | **29.3×** |

All nine sizes reported `PASSED` — the sorted outputs were identical. The raw table is committed as [`assets/benchmark_results.csv`](assets/benchmark_results.csv), and the chart's crossover annotation is computed from the data rather than hard-coded.

![Runtime comparison](assets/benchmark-runtime.png)

![Speed-up curve](assets/benchmark-speedup.png)

The runtime chart includes both transfer directions; the speed-up curve crosses 1× at the measured ~10k crossover.

**Why the first version of this benchmark was wrong:** timing began before the first CUDA allocation, so each process paid ~150 ms of context/JIT initialization inside the "GPU sort" measurement. That made the GPU look uniformly slower and produced a fictitious ~200k crossover. Warming the context first is the difference between measuring CUDA and measuring CUDA's start-up.

## Method

```text
generate base array (srand 1337)
        │
        ├── warm-up: 1-element device sort (context + allocator init)
        │
        ├── CPU ── 3× copy + std::sort ──────────────────► median
        │
        └── GPU ── 3× H2D + thrust::sort + D2H ─────────► median
                                                        │
                                   std::equal + CSV + chart
```

- **Same input** for both paths within each size; the base array is copied before every run.
- **Median of 3** reduces scheduler noise without hiding variance behind a mean.
- **CSV mode** (`--csv`) makes the benchmark scriptable and is what the plotting script consumes.
- **Fail loudly:** a mismatch returns exit code 1 instead of printing a timing that looks valid.

## Repository structure

```text
sorting-algorithm-cuda/
├── src/sorting_algorithm.cu      # CPU/GPU implementations + benchmark harness
├── scripts/plot_results.py       # Measured sweep, CSV export, chart
├── assets/
│   ├── benchmark_chart.png       # Generated from measured data
│   └── benchmark_results.csv
├── CMakeLists.txt
└── requirements.txt              # Plotting dependencies only
```

## Build and run

Requirements: NVIDIA GPU, CUDA Toolkit (Thrust ships with it), CMake ≥ 3.18, a C++17 compiler.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

./build/sort_app 1000000                 # human-readable
./build/sort_app 5000000 --iters 5       # custom iteration count
./build/sort_app 1000000 --csv           # CSV row for scripting
```

Output example:

```text
GPU vs CPU Sorting Benchmark (N = 1000000)
 median of 3 runs, CUDA pre-warmed
[+] CPU sort time: 29.967 ms
[+] GPU sort time: 1.145 ms (incl. H2D/D2H)
[+] Speedup (CPU / GPU): 26.17x
[+] Sorting results match? Yes
```

## Reproducing the chart

```bash
pip install -r requirements.txt
python scripts/plot_results.py
```

The script refuses to plot if the binary is missing or any run fails verification — there is no synthetic fallback dataset.

## Limitations

- CPU baseline is single-threaded by design; a parallel `std::sort`/`__gnu_parallel` or a tuned radix sort would narrow the gap.
- Inputs are uniformly random `float` values in [0, 1000], which is favourable to radix-based GPU sorting and not representative of all distributions.
- Transfer cost depends on PCIe generation and pinned vs. pageable memory; Thrust uses pageable host vectors here, so the measured H2D/D2H is not the best case.
- Timings are specific to this laptop GPU and driver; only the shape of the crossover is portable.
- No profiler counters (occupancy, memory throughput) are collected.

## Tech stack

`C++17` · `CUDA` · `Thrust` · `CMake` · `Python / Matplotlib` (analysis only)

## Author

**Amir Khoshdel Louyeh**
[GitHub](https://github.com/amir-khoshdel-louyeh) · [LinkedIn](https://www.linkedin.com/in/amir-khoshdel-louyeh)
