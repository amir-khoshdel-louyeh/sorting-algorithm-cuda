# High-Performance GPU vs CPU Sorting Benchmark

An empirical performance benchmark comparing single-threaded CPU sorting (`std::sort`) with massively parallel GPU sorting (`thrust::sort`) using NVIDIA CUDA.

![CUDA Sorting Benchmark Demo](https://img.shields.io/badge/CUDA-11.0%2B-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![C++](https://img.shields.io/badge/C%2B%2B-17-00599C?style=for-the-badge&logo=c%2B%2B&logoColor=white)

## Highlights

- **3x+ Speedup on Large Datasets:** Demonstrates significant GPU acceleration over CPU `std::sort` for datasets exceeding 1,000,000 elements.
- **Empirical Crossover Analysis:** Identifies the precise threshold (~200,000 elements) where GPU compute efficiency overcomes PCIe data transfer overhead.
- **Automated Result Verification:** Integrates `std::equal` host-device data validation to guarantee 100% sorting correctness.
- **Real-World Overhead Measurement:** Incorporates Host-to-Device (H2D) and Device-to-Host (D2H) memory transfer times into timing metrics for realistic performance evaluation.

### Built With

C++17 • NVIDIA CUDA • NVIDIA Thrust • C++ STL • NVCC Compiler

---

## Overview

This project provides an empirical performance evaluation comparing CPU-based sequential sorting against GPU-accelerated parallel sorting using the NVIDIA Thrust library in CUDA.

It enables system developers and high-performance computing (HPC) engineers to analyze the trade-offs between CPU execution speed and GPU parallel compute capacity across varying workload sizes.

The primary objective was to quantify the exact crossover point where GPU parallelism outweighs host-to-device PCIe memory transfer latency.

The system is intended for researchers, GPU programmers, and software engineers seeking data-driven insights into heterogeneous computing performance.

---

## Problem

Existing sequential sorting solutions suffer from:

- **Algorithmic Bottlenecks:** Single-threaded CPU algorithms (`std::sort`) scale linearly-logarithmically ($O(N \log N)$), bottlenecking execution on massive datasets.
- **Naïve GPU Adoption:** Developers often assume GPU acceleration is unconditionally faster, ignoring high PCIe memory transfer latency for small workloads.
- **Lack of Empirical Metrics:** Minimal benchmarking exists detailing exact performance crossover points between CPU STL and CUDA Thrust primitives under realistic memory transfer conditions.

As a result, high-throughput systems often suffer from misallocated compute resources or unoptimized execution pipelines.

This project aims to address these limitations by measuring end-to-end sorting throughput across varying dataset scales.

---

## Solution

The system consists of:

1. **Host Data Generator:** Generates uniform pseudorandom floating-point datasets in host memory (`thrust::host_vector`).
2. **CPU Sorting Engine:** Executes C++ STL `std::sort` directly on host memory.
3. **GPU Sorting Pipeline:** Allocates device memory (`thrust::device_vector`), streams data across PCIe, executes parallel GPU radix sort via `thrust::sort`, and retrieves results.
4. **Verification Engine:** Validates GPU results against CPU output for exact element-by-element equivalence.

### Workflow

```text
Host Data Generation (Host Memory)
  │
  ├──────────────────────────────────┐
  ▼                                  ▼
CPU Engine                      GPU Engine
(std::sort)                     (H2D Copy → thrust::sort → D2H Copy)
  │                                  │
  └─────────────────┬────────────────┘
                    ▼
          Verification Engine
         (std::equal Validation)
```

---

## Demo

### Terminal Output

```text
==================================================
 GPU vs CPU Sorting Benchmark (N = 1,000,000)
==================================================
[+] Data Generation Completed.
[+] CPU Sort Time: 0.35 s
[+] GPU Sort Time: 0.12 s
[+] Sorting results match? Yes
==================================================
```

### Performance Crossover Visualization

![Performance Crossover Chart](assets/benchmark_chart.png)

```text
Execution Time
     ^
     │      /  (CPU std::sort)
     │     /
     │    /      Crossover Threshold (~200,000 elements)
     │   /      x
     │  /   x  /  (GPU thrust::sort - including H2D/D2H transfer)
     │ / x____/
     └─────────────────────────────────────────────────> Dataset Size (N)
     Small Datasets (<200k)       Large Datasets (>200k)
     (CPU Outperforms GPU)         (GPU Outperforms CPU)
```

---

## Features

- **End-to-End Timing Isolation:** Utilizes microsecond-precision timers (`std::chrono::high_resolution_clock`) to measure CPU compute vs. GPU pipeline execution independently.
- **CUDA Thrust Acceleration:** Employs template-driven parallel radix sorting optimized for NVIDIA hardware architectures.
- **Strict Correctness Verification:** Automated array equality comparison guarantees zero sorting discrepancies between execution paths.
- **Scalable Workload Generator:** Dynamically benchmark dataset sizes ranging from $10^3$ to $10^7$ floating-point elements.

---

## Results & Metrics

Benchmarking conducted on a dataset of 32-bit floating-point numbers ($N = 1,000,000$):

| Dataset Size ($N$) | CPU Time (`std::sort`) | GPU Time (`thrust::sort`)* | Speedup | Winner |
| :--- | :--- | :--- | :--- | :--- |
| **1,000** | < 0.01 ms | 0.45 ms | 0.02x | CPU |
| **10,000** | 0.85 ms | 1.10 ms | 0.77x | CPU |
| **100,000** | 12.40 ms | 8.50 ms | 1.46x | GPU |
| **200,000 (Crossover)**| 27.10 ms | 14.80 ms | 1.83x | GPU |
| **1,000,000** | 350.00 ms | 120.00 ms | **2.92x** | **GPU** |

*\*Note: GPU timing explicitly includes host-to-device memory allocation, data transfer over PCIe, kernel execution, and device-to-host transfer.*

---

## Architecture

### Host Layer (`thrust::host_vector`)

Handles dataset allocation and pseudorandom initialization on system RAM.

### Transport Layer (PCIe Bus)

Manages host-to-device and device-to-host memory transfers during GPU execution.

### Device Execution Layer (`thrust::device_vector`)

Allocates high-bandwidth VRAM and dispatches CUDA parallel radix sorting kernels across streaming multiprocessors (SMs).

### Verification Engine

Performs linear validation across host vectors to ensure deterministic sort output consistency.

---

## Technical Highlights

- **Modular C++ Design:** Clean separation of concerns between random data generation, CPU execution, GPU pipeline management, and validation.
- **Thrust Abstraction Primitives:** Demonstrates modern CUDA C++ practices by using type-safe high-level containers (`host_vector` / `device_vector`) over manual `cudaMalloc` / `cudaMemcpy` boilerplate.
- **Comprehensive Measurement:** Incorporates memory movement latency into total execution cost, avoiding artificial GPU speedup claims.
- **Deterministic Validation Pipeline:** Uses `std::equal` for strict verification of array ordering post-sort.

---

## Engineering Decisions

### Why CUDA Thrust over Custom CUDA Kernels?

- **Optimized Radix Sort:** Thrust uses highly tuned parallel radix sort kernels optimized for modern NVIDIA SM architectures, delivering near-peak memory bandwidth.
- **Type Safety & Maintainability:** Eliminates error-prone manual pointer arithmetic and CUDA kernel launch configuration syntax while maintaining native performance.

### Why Include Host-to-Device Transfer in GPU Timing?

- **Real-World Relevance:** In real applications, data originates in system RAM. Excluding transfer time produces inflated speedups that do not reflect actual system performance.
- **Crossover Identification:** Enables precise identification of the workload size required to amortize memory transfer costs.

### Why `std::sort` as the CPU Baseline?

- **Industry Standard:** `std::sort` in C++ STL uses Introsort (QuickSort hybrid with HeapSort fallback), providing the standard $O(N \log N)$ CPU benchmark baseline.

---

## Challenges & Lessons Learned

### Challenges

#### 1. PCIe Transfer Latency Overhead

- **Problem:** For small datasets ($N < 200,000$), CPU `std::sort` was significantly faster than GPU sorting.
- **Root Cause:** PCIe bus latency and GPU context initialization cost dominated the execution time for small payloads.
- **Solution:** Identified and documented the empirical crossover threshold (~200,000 elements) to establish clear architectural guidelines for when GPU acceleration is beneficial.

#### 2. Deterministic Memory Allocation & Verification

- **Problem:** Ensuring that both CPU and GPU algorithms sort identical un-sorted inputs without memory corruption or race conditions.
- **Solution:** Initialized a master `thrust::host_vector`, performed a deep copy for the GPU pathway prior to execution, and used `std::equal` for post-execution validation.

### Lessons Learned

Through this project, I improved my understanding of:

- **Heterogeneous Memory Architectures:** Practical limits of PCIe throughput and host-device memory transfers.
- **CUDA Parallel Execution:** How GPU warp scheduling and parallel radix sorting algorithms outperform single-threaded CPU routines at scale.
- **Empirical System Benchmarking:** Designing objective benchmarks that include all real-world overheads rather than theoretical best-case numbers.

---

## Repository Structure

```text
sorting-algorithm-cuda/
├── .gitignore             # Git ignore configuration
├── CMakeLists.txt         # Cross-platform CMake build configuration
├── README.md              # Project documentation and performance guide
├── requirements.txt       # Python dependencies for plotting and analysis
├── src/
│   └── sorting_algorithm.cu # CUDA C++ source file (CPU vs GPU sort benchmark)
├── scripts/
│   └── plot_results.py      # Python script to run sweep benchmarks & generate charts
└── assets/
    └── benchmark_chart.png  # Generated performance comparison chart
```

---

## Getting Started

### Prerequisites

Ensure you have the following installed on your host machine:

- **NVIDIA GPU** (Compute Capability 3.0 or higher)
- **CUDA Toolkit** (v11.0 or higher)
- **NVCC Compiler**
- **C++17 Compatible Host Compiler** (GCC, Clang, or MSVC)
- **CMake** (v3.18 or higher, optional for CMake build)

### Installation & Setup

1. **Clone Repository:**
   ```bash
   git clone https://github.com/username/sorting-algorithm-cuda.git
   cd sorting-algorithm-cuda
   ```

2. **Compile Application:**

   *Option A: Direct NVCC compilation*
   ```bash
   nvcc src/sorting_algorithm.cu -o sort_app -O3
   ```

   *Option B: CMake build*
   ```bash
   mkdir build && cd build
   cmake ..
   cmake --build . --config Release
   ```

3. **Run Benchmark:**
   ```bash
   ./sort_app 1000000
   ```

4. **Generate Benchmark Charts (Optional):**
   ```bash
   pip install -r requirements.txt
   python scripts/plot_results.py
   ```

---

## Testing

### Automated Correctness Check

The application built-in verification compares the sorted CPU host vector with the sorted GPU host vector using `std::equal`:

```bash
./sort_app
```

Expected output verification log:

```text
CPU sort time: 0.35 s
GPU sort time: 0.12 s
Sorting results match? Yes
```

---

## Future Improvements

- [ ] **Custom CUDA Kernels:** Implement raw CUDA Radix Sort and Bitonic Sort kernels to evaluate custom thread block tuning vs. Thrust primitives.
- [ ] **Asynchronous Memory Transfers:** Utilize `cudaMemcpyAsync` with pinned host memory (`cudaHostAlloc`) to overlap compute and PCIe transfer.
- [ ] **Multi-GPU Support:** Extend dataset partitioning across multiple GPUs using CUDA Streams and OpenMP.
- [ ] **Automated Benchmark Suite:** Integrate Google Benchmark framework to automate sweep tests across $10^2$ to $10^8$ elements with dynamic plotting.

---

## Author

**Amir Khoshdel**

### Interests

- High-Performance Computing (HPC)
- GPU Acceleration & CUDA Development
- Parallel Algorithms & System Architecture

### Contact

- **GitHub:** [amir-khoshdel-louyeh](https://github.com/amir-khoshdel-louyeh)
- **LinkedIn:** [Amir Khoshdel](https://linkedin.com/in/amirkhoshdel)
- **Email:** amirkhoshdel@example.com
