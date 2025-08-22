GPU vs CPU Sorting with CUDA Thrust

This project demonstrates a performance comparison between CPU-based sorting and GPU-based sorting using the Thrust library in CUDA.
The implementation sorts an array of randomly generated floating-point numbers and measures execution time for both CPU (std::sort) and GPU (thrust::sort) approaches.

Features

Random data generation (0 - 1000).

Sorting with:

CPU: std::sort

GPU: thrust::sort (using device_vector)

Independent timing of CPU and GPU execution.

Result verification to ensure sorting correctness.

Code Overview

Data Generation: Random floats stored in a thrust::host_vector.

CPU Sorting: Uses C++ STL std::sort.

GPU Sorting: Transfers data to device_vector, sorts with thrust::sort, and copies back to host.

Performance Measurement: Uses std::chrono for precise timing.

How to Compile & Run

Make sure you have CUDA Toolkit installed. Then compile and run:

nvcc app.cu -o sort_app
./sort_app

Example Output
CPU sort time: 0.35 s
GPU sort time: 0.12 s
Sorting results match? Yes

Experimental Results

We tested different dataset sizes, starting from 1,000 elements and increasing up to 1,000,000 elements:

For datasets smaller than 200,000 elements, CPU outperforms GPU due to lower overhead in sequential processing.

For datasets larger than 200,000 elements, GPU outperforms CPU significantly, taking advantage of massive parallelism.

As the dataset grows, the performance gap increases in favor of the GPU.

Conclusion

CPU is more efficient for smaller sorting tasks.

GPU becomes the superior choice for larger datasets, making it highly effective for big data applications.

The Thrust library provides a powerful and simple interface to harness GPU acceleration for sorting tasks.

📊 This project highlights the trade-off between CPU and GPU execution, showing how problem size directly influences which architecture provides the best performance.
