cmake_minimum_required(VERSION 3.20) 
project(NeuralNet LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP)

add_library(nn_core
    src/matrix.cpp
    src/mnist.cpp
    src/network.cpp
    src/metrics.cpp
    src/cli.cpp
    src/dataset_split.cpp
    src/trainer.cpp
    src/commands.cpp
)

target_include_directories(nn_core PUBLIC include)

# ---- SIMD settings (PUBLIC: Matrix::operator() is inline in the header, so
# every exe that links nn_core must be compiled the same way).
#   SSE2: MSVC's x64 default, 4 floats per instruction.
#   AVX2: 8 floats per instruction (needs a CPU from ~2013 on; Ryzen 5800X has it).
#   FMA:  a*b+c as one instruction with one rounding. AVX2 only. Changes results
#         in the last bits, so runs aren't bit-identical to non-FMA builds.
#         OFF for now: measured ~8% SLOWER with the current matmul. Its inner loop
#         stores and reloads C every p step, so each C element is a serial chain
#         and FMA's longer latency sits on it. Re-test once C stays in registers.
set(NN_ARCH "AVX2" CACHE STRING "SIMD instruction set: SSE2 or AVX2")
set_property(CACHE NN_ARCH PROPERTY STRINGS SSE2 AVX2)
option(NN_FMA "Allow fused multiply-add (/fp:contract); AVX2 only" OFF)

if(NN_ARCH STREQUAL "AVX2")
    set(nn_simd "avx2")
    if(MSVC)
        target_compile_options(nn_core PUBLIC /arch:AVX2)
    endif()
    if(NN_FMA)
        set(nn_simd "avx2_fma")
        if(MSVC)
            target_compile_options(nn_core PUBLIC /fp:contract)
        endif()
    endif()
elseif(NN_ARCH STREQUAL "SSE2")
    set(nn_simd "sse2")
else()
    message(FATAL_ERROR "NN_ARCH must be SSE2 or AVX2, got '${NN_ARCH}'")
endif()
message(STATUS "nn_core SIMD: ${nn_simd}")
# Lets the code label logs with what it was actually built with.
target_compile_definitions(nn_core PUBLIC NN_SIMD="${nn_simd}")
target_compile_definitions(nn_core PUBLIC
    DATA_DIR="${CMAKE_SOURCE_DIR}/data"
    MODELS_DIR="${CMAKE_SOURCE_DIR}/models"
    LOGS_DIR="${CMAKE_SOURCE_DIR}/logs"
    SUBMISSIONS_DIR="${CMAKE_SOURCE_DIR}/submissions"
    BUILD_CONFIG="$<CONFIG>")

 add_executable(NeuralNet src/main.cpp)
 target_link_libraries(NeuralNet PRIVATE nn_core)

 add_executable(test_matrix src/test_matrix.cpp)
 target_link_libraries(test_matrix PRIVATE nn_core)

 add_executable(test_grad src/test_grad.cpp)
 target_link_libraries(test_grad PRIVATE nn_core)

 add_executable(bench src/bench.cpp)
 target_link_libraries(bench PRIVATE nn_core)

 add_executable(test_matmul src/test_matmul.cpp)
 target_link_libraries(test_matmul PRIVATE nn_core)


if(OpenMP_CXX_FOUND)
    target_link_libraries(nn_core PUBLIC OpenMP::OpenMP_CXX)
endif()

if(MSVC)
    target_compile_options(nn_core PRIVATE /W4)
    target_compile_options(NeuralNet PRIVATE /W4)
    target_compile_options(test_matrix PRIVATE /W4)
    target_compile_options(test_grad PRIVATE /W4)
    target_compile_options(test_matmul PRIVATE /W4)
    target_compile_options(bench PRIVATE /W4)
endif() 

# Auto-vectoriser report for nn_core: which loops became SIMD and why not.
#   cmake -DNN_VEC_REPORT=ON out/build/x64-release   (then build; turn OFF after)
option(NN_VEC_REPORT "Print MSVC /Qvec-report:2 for nn_core" OFF)
if(MSVC AND NN_VEC_REPORT)
    target_compile_options(nn_core PRIVATE /Qvec-report:2)
endif()
