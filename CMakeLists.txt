cmake_minimum_required(VERSION 3.20)
project(flashqwen_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "75" CACHE STRING "Target CUDA SM architectures (75=T4, 80=A100, 86=A10/3090, 89=L4/4090, 90=H100)")
endif()

find_package(CUDAToolkit REQUIRED)

option(FLASHQWEN_BUILD_TESTS "Build numerical parity CUDA kernel tests" ON)

set(COMMON_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# ── Core CUDA Library ────────────────────────────────────────────────────────
add_library(flashqwen_kernels STATIC
    src/kernels.cu
)
target_include_directories(flashqwen_kernels PUBLIC ${COMMON_INCLUDE_DIRS})
target_link_libraries(flashqwen_kernels PUBLIC CUDA::cudart CUDA::cublas)
target_compile_options(flashqwen_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra>
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
)

# ── Standalone Zero-Python Inference & Benchmark Binary ──────────────────────
add_executable(flashqwen
    src/model.cu
    src/main.cpp
)
target_include_directories(flashqwen PRIVATE ${COMMON_INCLUDE_DIRS})
target_link_libraries(flashqwen PRIVATE flashqwen_kernels CUDA::cudart CUDA::cublas)
target_compile_options(flashqwen PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter>
)

# ── Numerical Parity Test Suite ──────────────────────────────────────────────
if(FLASHQWEN_BUILD_TESTS)
    enable_testing()
    add_executable(test_kernels tests/test_kernels.cu)
    target_include_directories(test_kernels PRIVATE ${COMMON_INCLUDE_DIRS})
    target_link_libraries(test_kernels PRIVATE flashqwen_kernels CUDA::cudart)
    target_compile_options(test_kernels PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O2 --expt-relaxed-constexpr>
        $<$<COMPILE_LANGUAGE:CXX>:-O2 -Wall -Wextra>
    )
    add_test(NAME kernel_parity COMMAND test_kernels)
endif()
