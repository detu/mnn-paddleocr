cmake_minimum_required(VERSION 3.16)
project(mnn_paddleocr LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
# MNN source: either a prebuilt install (-DMNN_DIR=/path/to/install with
# include/ and lib/) or the third_party/MNN submodule (default).
set(MNN_DIR "" CACHE PATH "Prebuilt MNN install prefix (include/, lib/)")

# GPU backend for the bundled MNN build. Only ONE may be ON per build.
option(PPOCR_USE_CUDA   "Build MNN with the CUDA backend"   OFF)
option(PPOCR_USE_VULKAN "Build MNN with the Vulkan backend" OFF)
option(PPOCR_USE_OPENCL "Build MNN with the OpenCL backend" OFF)
option(PPOCR_BUILD_CONVERTER "Also build MNNConvert from the submodule" OFF)
option(PPOCR_BUILD_TESTS "Build unit tests" ON)

set(_gpu_count 0)
foreach(_opt PPOCR_USE_CUDA PPOCR_USE_VULKAN PPOCR_USE_OPENCL)
  if(${_opt})
    math(EXPR _gpu_count "${_gpu_count}+1")
  endif()
endforeach()
if(_gpu_count GREATER 1)
  message(FATAL_ERROR "Enable only one of PPOCR_USE_CUDA / PPOCR_USE_VULKAN / PPOCR_USE_OPENCL per build.")
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)

# ---------------------------------------------------------------------------
# MNN
# ---------------------------------------------------------------------------
if(MNN_DIR)
  message(STATUS "Using prebuilt MNN at ${MNN_DIR}")
  find_path(MNN_INCLUDE_DIR MNN/Interpreter.hpp PATHS ${MNN_DIR}/include NO_DEFAULT_PATH REQUIRED)
  find_library(MNN_LIBRARY MNN PATHS ${MNN_DIR}/lib ${MNN_DIR}/lib64 NO_DEFAULT_PATH REQUIRED)
  # With MNN_SEP_BUILD=ON the GPU backends live in separate libraries that
  # must be linked so their backend creators get registered.
  set(MNN_LIBS ${MNN_LIBRARY})
  foreach(_b MNN_Cuda_Main MNN_CUDA MNN_Vulkan MNN_CL)
    find_library(_lib_${_b} ${_b} PATHS ${MNN_DIR}/lib ${MNN_DIR}/lib64 NO_DEFAULT_PATH)
    if(_lib_${_b})
      message(STATUS "  + ${_lib_${_b}}")
      list(APPEND MNN_LIBS ${_lib_${_b}})
    endif()
  endforeach()
  add_library(mnn_dep INTERFACE)
  target_include_directories(mnn_dep INTERFACE ${MNN_INCLUDE_DIR})
  target_link_libraries(mnn_dep INTERFACE ${MNN_LIBS})
elseif(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/third_party/MNN/CMakeLists.txt)
  message(STATUS "Building MNN from third_party/MNN")
  set(MNN_BUILD_SHARED_LIBS ON  CACHE BOOL "" FORCE)
  set(MNN_SEP_BUILD         OFF CACHE BOOL "" FORCE)  # bake GPU backend into libMNN
  set(MNN_BUILD_TOOLS       OFF CACHE BOOL "" FORCE)
  set(MNN_BUILD_DEMO        OFF CACHE BOOL "" FORCE)
  set(MNN_BUILD_TEST        OFF CACHE BOOL "" FORCE)
  set(MNN_BUILD_BENCHMARK   OFF CACHE BOOL "" FORCE)
  set(MNN_BUILD_CONVERTER   ${PPOCR_BUILD_CONVERTER} CACHE BOOL "" FORCE)
  set(MNN_CUDA   ${PPOCR_USE_CUDA}   CACHE BOOL "" FORCE)
  set(MNN_VULKAN ${PPOCR_USE_VULKAN} CACHE BOOL "" FORCE)
  set(MNN_OPENCL ${PPOCR_USE_OPENCL} CACHE BOOL "" FORCE)
  add_subdirectory(third_party/MNN EXCLUDE_FROM_ALL)
  add_library(mnn_dep INTERFACE)
  target_include_directories(mnn_dep INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/MNN/include)
  target_link_libraries(mnn_dep INTERFACE MNN)
  if(PPOCR_BUILD_CONVERTER)
    add_custom_target(mnnconvert ALL DEPENDS MNNConvert)
  endif()
else()
  message(FATAL_ERROR
    "MNN not found. Either run `git submodule update --init --depth 1` "
    "or pass -DMNN_DIR=/path/to/mnn/install.")
endif()

# ---------------------------------------------------------------------------
# Library + app
# ---------------------------------------------------------------------------
add_library(ppocr
  src/mnn_runner.cpp
  src/text_detector.cpp
  src/text_recognizer.cpp
  src/orientation.cpp
  src/enhance.cpp
  src/ocr_pipeline.cpp)
target_include_directories(ppocr PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ppocr PUBLIC mnn_dep ${OpenCV_LIBS})
target_include_directories(ppocr PUBLIC ${OpenCV_INCLUDE_DIRS})
if(NOT MSVC)
  target_compile_options(ppocr PRIVATE -Wall -Wextra)
endif()

add_executable(ppocr_cli apps/ppocr_cli.cpp)
target_link_libraries(ppocr_cli PRIVATE ppocr)

add_executable(ocr_image examples/ocr_image.cpp)
target_link_libraries(ocr_image PRIVATE ppocr)

if(PPOCR_BUILD_TESTS)
  enable_testing()
  add_executable(test_postprocess tests/test_postprocess.cpp)
  target_link_libraries(test_postprocess PRIVATE ppocr)
  add_test(NAME test_postprocess COMMAND test_postprocess)
endif()
