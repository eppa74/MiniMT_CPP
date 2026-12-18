cmake_minimum_required(VERSION 3.18)
project(MiniMTCPP CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(USE_CUDA "Enable CUDA in LibTorch code" OFF)

find_package(Torch REQUIRED)

include_directories(${CMAKE_SOURCE_DIR})

add_executable(train_pretrain train_pretrain.cpp)
target_link_libraries(train_pretrain ${TORCH_LIBRARIES})

add_executable(train_sft train_sft.cpp)
target_link_libraries(train_sft ${TORCH_LIBRARIES})

add_executable(infer infer.cpp)
target_link_libraries(infer ${TORCH_LIBRARIES})

if(USE_CUDA)
  target_compile_definitions(train_pretrain PRIVATE USE_CUDA)
  target_compile_definitions(train_sft PRIVATE USE_CUDA)
  target_compile_definitions(infer PRIVATE USE_CUDA)
endif()