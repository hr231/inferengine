cmake_minimum_required(VERSION 3.24)
project(inferengine LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Metal kernels are compiled at runtime; embed the source into the binary.
set(KERNEL_SRC ${CMAKE_SOURCE_DIR}/src/kernels.metal)
set(KERNEL_HDR ${CMAKE_BINARY_DIR}/generated/kernels_src.h)
add_custom_command(
  OUTPUT ${KERNEL_HDR}
  COMMAND ${CMAKE_COMMAND} -DIN=${KERNEL_SRC} -DOUT=${KERNEL_HDR} -P ${CMAKE_SOURCE_DIR}/cmake/embed.cmake
  DEPENDS ${KERNEL_SRC} ${CMAKE_SOURCE_DIR}/cmake/embed.cmake
  COMMENT "Embedding kernels.metal")

add_executable(ge
  src/main.mm
  src/model.mm
  src/metal_ctx.mm
  src/json.cpp
  src/safetensors.cpp
  src/config.cpp
  src/tokenizer.cpp
  ${KERNEL_HDR})
target_include_directories(ge PRIVATE src ${CMAKE_BINARY_DIR}/generated)
target_compile_options(ge PRIVATE -Wall -Wextra -O3 $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
target_link_libraries(ge PRIVATE "-framework Metal" "-framework Foundation")
