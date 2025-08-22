%%writefile app.cu

#include <iostream>
#include <vector>
#include <cstdlib>
#include <ctime>
#include <algorithm>
#include <thrust/host_vector.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <chrono>

void generate_random_data(thrust::host_vector<float>& data) {
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<float>(std::rand() % 1001); // 0 to 1000
    }
}

// CPU sort function
void cpu_sort(thrust::host_vector<float>& data) {
    std::sort(data.begin(), data.end());
}

// GPU sort function
void gpu_sort(thrust::host_vector<float>& data) {
    thrust::device_vector<float> device_vec = data;
    thrust::sort(device_vec.begin(), device_vec.end());
    thrust::copy(device_vec.begin(), device_vec.end(), data.begin());
}

int main() {
    const int N = 1000000;

    // Create host vector and fill with random data
    thrust::host_vector<float> data_cpu(N);
    generate_random_data(data_cpu);

    // Copy for GPU sorting
    thrust::host_vector<float> data_gpu = data_cpu;

    // CPU sorting timing
    auto cpu_start = std::chrono::high_resolution_clock::now();
    cpu_sort(data_cpu);
    auto cpu_end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> cpu_duration = cpu_end - cpu_start;
    std::cout << "CPU sort time: " << cpu_duration.count() << " s\n";

    // GPU sorting timing
    auto gpu_start = std::chrono::high_resolution_clock::now();
    gpu_sort(data_gpu);
    auto gpu_end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> gpu_duration = gpu_end - gpu_start;
    std::cout << "GPU sort time: " << gpu_duration.count() << " s\n";

    // Verify correctness
    bool equal = std::equal(data_cpu.begin(), data_cpu.end(), data_gpu.begin());
    if (equal) {
        std::cout << "Sorting results match? Yes\n";
    } else {
        std::cout << "Sorting results match? No\n";
    }

    return 0;
}
