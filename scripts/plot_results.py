"""Run the compiled sorting benchmark and plot measured CPU/GPU timings.

Usage:
    python scripts/plot_results.py [--binary build/sort_app] [--iters 3]
"""

import argparse
import csv
import os
import subprocess
import sys

import matplotlib.pyplot as plt

SIZES = [1_000, 10_000, 50_000, 100_000, 200_000, 500_000,
         1_000_000, 2_000_000, 5_000_000]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def measure(binary: str, iterations: int):
    rows = []
    for n in SIZES:
        out = subprocess.run(
            [binary, str(n), "--csv", "--iters", str(iterations)],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        parts = out.split(",")
        if len(parts) != 4 or parts[3] != "PASSED":
            raise RuntimeError(f"Benchmark failed or mismatched for N={n}: {out!r}")
        rows.append((int(parts[0]), float(parts[1]), float(parts[2])))
        print(f"N={n:>9,}  CPU={float(parts[1]):9.3f} ms  GPU={float(parts[2]):9.3f} ms")
    return rows


def plot(rows, out_png: str):
    sizes = [r[0] for r in rows]
    cpu = [r[1] for r in rows]
    gpu = [r[2] for r in rows]
    speedup = [c / g if g else 0 for c, g in zip(cpu, gpu)]

    crossover = next((n for n, s in zip(sizes, speedup) if s > 1), None)

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=160)
    fig.patch.set_facecolor("white")

    ax1.plot(sizes, cpu, "o-", color="#c0392b", linewidth=2, label="CPU std::sort")
    ax1.plot(sizes, gpu, "s-", color="#1f6f4a", linewidth=2,
             label="GPU thrust::sort (incl. H2D/D2H)")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Dataset size (elements)")
    ax1.set_ylabel("Median execution time (ms, log scale)")
    ax1.set_title("Execution time")
    ax1.legend(frameon=False, loc="upper left")

    ax2.plot(sizes, speedup, "o-", color="#2c5f8a", linewidth=2)
    ax2.axhline(1.0, color="#888888", linestyle="--", linewidth=1, label="Break-even")
    ax2.set_xscale("log")
    ax2.set_xlabel("Dataset size (elements)")
    ax2.set_ylabel("CPU time / GPU time")
    ax2.set_title("GPU speed-up (>1 means GPU faster)")
    ax2.legend(frameon=False, loc="upper left")
    if crossover:
        ax2.annotate(f"measured crossover\nN ≈ {crossover:,}",
                     xy=(crossover, 1.0), xytext=(crossover * 12, 4.0),
                     arrowprops=dict(arrowstyle="->", color="#444444"),
                     fontsize=9)
    else:
        ax2.text(0.03, 0.08, "GPU never overtakes CPU in this range",
                 transform=ax2.transAxes, fontsize=9, color="#444444")

    fig.suptitle("CPU vs. GPU sorting — measured on RTX 5070 Laptop, 3-run median",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    print(f"Saved {out_png}")
    if crossover:
        print(f"Measured crossover: N ≈ {crossover:,}")
    else:
        print("Measured crossover: none within the tested range")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", default=os.path.join(ROOT, "build", "sort_app"))
    parser.add_argument("--iters", type=int, default=3)
    args = parser.parse_args()

    if not os.path.exists(args.binary):
        sys.exit(f"Benchmark binary not found at {args.binary}. Build first: "
                 "cmake -S . -B build && cmake --build build -j")

    rows = measure(args.binary, args.iters)

    os.makedirs(os.path.join(ROOT, "assets"), exist_ok=True)
    csv_path = os.path.join(ROOT, "assets", "benchmark_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["elements", "cpu_ms", "gpu_ms", "speedup_cpu_over_gpu"])
        for n, c, g in rows:
            writer.writerow([n, f"{c:.6f}", f"{g:.6f}", f"{c / g:.3f}"])
    print(f"Saved {csv_path}")

    plot(rows, os.path.join(ROOT, "assets", "benchmark_chart.png"))


if __name__ == "__main__":
    main()
