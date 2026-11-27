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
