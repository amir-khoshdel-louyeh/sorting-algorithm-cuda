#include <iostream>
#include <vector>
#include <cstdlib>
#include <algorithm>
#include <thrust/host_vector.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <chrono>
#include <string>

namespace {

using Clock = std::chrono::high_resolution_clock;

void generate_random_data(thrust::host_vector<float>& data) {
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<float>(std::rand() % 1001);
    }
}

void cpu_sort(thrust::host_vector<float>& data) {
    std::sort(data.begin(), data.end());
}

double gpu_sort_ms(const thrust::host_vector<float>& input,
                   thrust::host_vector<float>& output) {
    const auto start = Clock::now();
    thrust::device_vector<float> device_vec = input;
    thrust::sort(device_vec.begin(), device_vec.end());
    thrust::copy(device_vec.begin(), device_vec.end(), output.begin());
    const auto end = Clock::now();
    return std::chrono::duration<double, std::milli>(end - start).count();
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    if (n % 2 == 1) return values[n / 2];
    return 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

}  // namespace

int main(int argc, char* argv[]) {
    int N = 1000000;
    int iterations = 3;
    bool csv_mode = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--csv") {
            csv_mode = true;
        } else if (arg == "--iters" && i + 1 < argc) {
            iterations = std::max(1, std::atoi(argv[++i]));
        } else {
            N = std::atoi(argv[i]);
        }
    }

    if (N <= 0) N = 1000000;

    std::srand(1337);

    thrust::host_vector<float> base(N);
    generate_random_data(base);

    // Warm up the CUDA context and Thrust allocations so the first timed run
    // does not include one-off driver/JIT initialization (~150 ms on this GPU).
    {
        thrust::host_vector<float> warm(1, 0.0f);
        thrust::host_vector<float> warm_out(1);
        gpu_sort_ms(warm, warm_out);
    }

    thrust::host_vector<float> data_cpu(N);
    thrust::host_vector<float> data_gpu(N);
    std::vector<double> cpu_runs;
    std::vector<double> gpu_runs;

    for (int run = 0; run < iterations; ++run) {
        data_cpu = base;
        const auto cpu_start = Clock::now();
        cpu_sort(data_cpu);
        const auto cpu_end = Clock::now();
        cpu_runs.push_back(
            std::chrono::duration<double, std::milli>(cpu_end - cpu_start).count());

        data_gpu.resize(N);
        gpu_runs.push_back(gpu_sort_ms(base, data_gpu));
    }

    const double cpu_ms = median(cpu_runs);
    const double gpu_ms = median(gpu_runs);
    const bool equal = std::equal(data_cpu.begin(), data_cpu.end(), data_gpu.begin());

    if (csv_mode) {
        std::cout << N << "," << cpu_ms << "," << gpu_ms << ","
                  << (equal ? "PASSED" : "FAILED") << "\n";
    } else {
        std::cout << "==================================================\n";
        std::cout << " GPU vs CPU Sorting Benchmark (N = " << N << ")\n";
        std::cout << " median of " << iterations << " runs, CUDA pre-warmed\n";
        std::cout << "==================================================\n";
        std::cout << "[+] CPU sort time: " << cpu_ms << " ms\n";
        std::cout << "[+] GPU sort time: " << gpu_ms << " ms (incl. H2D/D2H)\n";
        std::cout << "[+] Speedup (CPU / GPU): " << (cpu_ms / gpu_ms) << "x\n";
        std::cout << "[+] Sorting results match? " << (equal ? "Yes" : "No") << "\n";
        std::cout << "==================================================\n";
    }

    return equal ? 0 : 1;
}
