cmake_minimum_required(VERSION 3.18)
project(sorting_algorithm_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Optimization flags
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Executable target
add_executable(sort_app src/sorting_algorithm.cu)

# Set CUDA properties
set_target_properties(sort_app PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)
