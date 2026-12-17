# =============================================================================
# Copyright 2025, Sirius Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not
# use this file except in compliance with the License. You may obtain a copy of
# the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
# License for the specific language governing permissions and limitations under
# the License.
# =============================================================================

# Set SIRIUS_ENABLE_VORTEX=ON to build the reader. Point SIRIUS_VORTEX_SOURCE_DIR
# at a Vortex checkout (default third_party/vortex) with the vortex-cuda/ffi
# Rust crate, the C++/cuDF bridge in lang/cpp/cudf, and matching vortex-ffi
# headers and CUDA CMake helpers. The checks below verify the required APIs.
option(SIRIUS_ENABLE_VORTEX "Build the Vortex file-format reader" OFF)
set(SIRIUS_VORTEX_SOURCE_DIR
    ""
    CACHE PATH "Vortex source checkout (default: third_party/vortex)")

if(SIRIUS_ENABLE_VORTEX)
  if(SIRIUS_VORTEX_SOURCE_DIR STREQUAL "")
    set(SIRIUS_VORTEX_SOURCE_DIR
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/vortex")
  endif()
  if(VCPKG_BUILD)
    message(
      FATAL_ERROR
        "SIRIUS_ENABLE_VORTEX is not supported with VCPKG_BUILD: the static "
        "distribution build disables RPATH and Vortex is a shared library")
  endif()
  cmake_path(ABSOLUTE_PATH SIRIUS_VORTEX_SOURCE_DIR BASE_DIRECTORY
             "${CMAKE_CURRENT_SOURCE_DIR}" NORMALIZE)
  set(_vortex_manifest "${SIRIUS_VORTEX_SOURCE_DIR}/vortex-cuda/ffi/Cargo.toml")
  if(NOT EXISTS "${_vortex_manifest}")
    message(
      FATAL_ERROR
        "Missing ${_vortex_manifest}. Set SIRIUS_VORTEX_SOURCE_DIR to a Vortex checkout with CUDA support."
    )
  endif()
  set(_vortex_cudf_cmake
      "${SIRIUS_VORTEX_SOURCE_DIR}/lang/cpp/cudf/CMakeLists.txt")
  if(NOT EXISTS "${_vortex_cudf_cmake}")
    message(
      FATAL_ERROR
        "The Vortex checkout at ${SIRIUS_VORTEX_SOURCE_DIR} lacks the "
        "C++/cuDF APIs required by Sirius (missing ${_vortex_cudf_cmake})")
  endif()
  foreach(
    _vortex_api IN
    ITEMS "lang/cpp/cudf/include/vortex/cudf.hpp|open_mmap_source"
          "vortex-ffi/cinclude/vortex.h|vx_file_statistics_get_bound"
          "vortex-ffi/cinclude/vortex.h|vx_expression_like"
          "lang/cpp/include/vortex/dtype.hpp|struct_fields"
          "lang/cpp/include/vortex/dtype.hpp|TypeSupport readable"
          "lang/cpp/include/vortex/data_source.hpp|local_file_path")
    string(REPLACE "|" ";" _vortex_api_parts "${_vortex_api}")
    list(GET _vortex_api_parts 0 _vortex_header)
    list(GET _vortex_api_parts 1 _vortex_symbol)
    set(_vortex_header "${SIRIUS_VORTEX_SOURCE_DIR}/${_vortex_header}")
    set(_vortex_declaration "")
    if(EXISTS "${_vortex_header}")
      set_property(
        DIRECTORY
        APPEND
        PROPERTY CMAKE_CONFIGURE_DEPENDS "${_vortex_header}")
      file(
        STRINGS "${_vortex_header}" _vortex_declaration
        REGEX "${_vortex_symbol}"
        LIMIT_COUNT 1)
    endif()
    if(NOT _vortex_declaration)
      message(
        FATAL_ERROR
          "The Vortex checkout at ${SIRIUS_VORTEX_SOURCE_DIR} lacks the required "
          "API ${_vortex_symbol} in ${_vortex_header}")
    endif()
  endforeach()
  if(NOT COMMAND corrosion_import_crate)
    message(
      FATAL_ERROR
        "sirius-vortex.cmake must be included after Corrosion is available "
        "(rust/crates/telemetry/bridge)")
  endif()

  # A cdylib shares the base and CUDA APIs without duplicating the telemetry
  # bridge's Rust runtime. Use release even in debug builds to avoid CUDA
  # device-debug kernels.
  corrosion_import_crate(
    MANIFEST_PATH
    "${_vortex_manifest}"
    CRATES
    vortex-cuda-ffi
    CRATE_TYPES
    cdylib
    PROFILE
    release
    LOCKED)

  # Cargo invokes nvcc directly. Pass it the same architectures and compiler as
  # CMake.
  include("${SIRIUS_VORTEX_SOURCE_DIR}/vortex-ffi/cmake/Cuda.cmake")
  if(NOT COMMAND _vortex_resolve_cuda_architectures
     OR NOT COMMAND _vortex_resolve_cuda_host_compiler)
    message(
      FATAL_ERROR
        "The Vortex checkout at ${SIRIUS_VORTEX_SOURCE_DIR} lacks the CUDA policy "
        "helpers this build needs (vortex-ffi/cmake/Cuda.cmake)")
  endif()
  _vortex_resolve_cuda_architectures(_vortex_arch_flags)
  _vortex_resolve_cuda_host_compiler(_vortex_host_compiler)
  string(JOIN " " _vortex_arch_flags ${_vortex_arch_flags})
  set(_vortex_env "VORTEX_CUDA_ARCH_FLAGS=${_vortex_arch_flags}"
                  "VORTEX_CUDA_HOST_COMPILER=${_vortex_host_compiler}")
  if(CMAKE_CUDA_COMPILER)
    if("$ENV{PATH}" MATCHES ";")
      message(
        FATAL_ERROR "PATH must not contain ';' when SIRIUS_ENABLE_VORTEX=ON")
    endif()
    cmake_path(GET CMAKE_CUDA_COMPILER PARENT_PATH _vortex_nvcc_dir)
    list(APPEND _vortex_env "PATH=${_vortex_nvcc_dir}:$ENV{PATH}")
  endif()
  corrosion_set_env_vars(vortex_cuda_ffi ${_vortex_env})

  target_include_directories(
    vortex_cuda_ffi
    INTERFACE
      "$<BUILD_INTERFACE:${SIRIUS_VORTEX_SOURCE_DIR}/vortex-ffi/cinclude>"
      "$<BUILD_INTERFACE:${SIRIUS_VORTEX_SOURCE_DIR}/vortex-cuda/ffi/cinclude>")
  target_compile_definitions(vortex_cuda_ffi INTERFACE SIRIUS_ENABLE_VORTEX)

  # Both C++ wrapper variants consume the same Corrosion cdylib. Providing these
  # targets prevents lang/cpp from starting a second Rust FFI build.
  add_library(Vortex::ffi_static ALIAS vortex_cuda_ffi)
  add_library(Vortex::ffi_shared ALIAS vortex_cuda_ffi)
  add_library(Vortex::ffi ALIAS vortex_cuda_ffi)
  block()
  set(BUILD_SHARED_LIBS OFF)
  set(VORTEX_ENABLE_CUDA ON)
  set(VORTEX_BUILD_CUDF ON)
  set(VORTEX_BUILD_TESTS OFF)
  set(VORTEX_BUILD_EXAMPLES OFF)
  add_subdirectory("${SIRIUS_VORTEX_SOURCE_DIR}/lang/cpp" vortex-cpp)
  endblock()
  # Force-include DuckDB's ArrowSchema/ArrowArray definitions in every embedded
  # wrapper TU, as vortex.h requires.
  foreach(_target IN ITEMS vortex_cxx_static vortex_cxx_shared
                           vortex_cudf_static vortex_cudf_shared)
    target_compile_options(
      ${_target}
      PRIVATE
        "SHELL:-include \"${SIRIUS_DUCKDB_SOURCE_DIR}/src/include/duckdb/common/arrow/arrow.hpp\""
    )
  endforeach()
endif()
