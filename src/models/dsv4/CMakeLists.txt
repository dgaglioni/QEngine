# DSV4 engine (DeepSeek-V4.1-Flash): dsv4_run (CLI) and libqdsv4.so (server C API), added by the top-level
# CMakeLists.txt (Linux only, not in `all`). Build: `cmake --build <dir> --target dsv4_run qdsv4`, or
# `bash src/models/dsv4/build.sh` (configures and builds <repo>/build_dsv4/, where the server and the gates look).
#
# The flags are the ones the former build.sh used and must not change:
# - sm_86 only (`-arch=sm_86`, whatever CMAKE_CUDA_ARCHITECTURES the rest of the tree builds for);
# - no --use_fast_math (the reference numerics need IEEE exp / division), so this directory starts from the user's
#   own CUDA flags, not the top-level ones; `-lineinfo` on engine.cu only;
# - -O3 on every object and no -DNDEBUG (the host asserts stay): the build-type flags are cleared here;
# - no -march: the CPU lane kernels (tier_lane_isa.cpp) are compiled three times, AVX-512 (Zen 4 set),
#   AVX-512BW (Skylake-SP / Cascade Lake, opt-in DSV4_CPU_ISA=skx), and AVX2 (x86-64-v3), each by a target pragma
#   inside the file, picked at run time (cpuid); -mtune never changes the ISA; GCC >= 13;
# - no project-wide defines (QE_CUDA_ARCHS); C++20 without GNU extensions; cuBLAS + cuBLASLt; the CUDA runtime
#   linked static (as the nvcc link did); nvcc runs through cmake/nvcc_repro.sh (the top-level launcher).
# Every source compiles once (OBJECT libraries, position independent); dsv4_run and libqdsv4.so link the same
# objects, only main.cpp / capi.cpp are their own.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 13)
  message(STATUS "QEngine: DSV4 targets skipped: ${CMAKE_CXX_COMPILER} is GCC ${CMAKE_CXX_COMPILER_VERSION}; "
                 "the DSV4 CPU kernels need GCC >= 13")
  return()
endif()
list(GET CUDAToolkit_INCLUDE_DIRS 0 QE_DSV4_CUDA_INC)   # the host compiles see the CUDA headers (nvcc's own -I)

set(CMAKE_CUDA_FLAGS "${QE_CUDA_FLAGS_USER}")
foreach(cfg DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
  set(CMAKE_CUDA_FLAGS_${cfg} "")
  set(CMAKE_CXX_FLAGS_${cfg} "")
endforeach()
set_property(DIRECTORY PROPERTY COMPILE_DEFINITIONS "")
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CUDA_ARCHITECTURES OFF)

# Multi-arch CUDA SASS + PTX (Generalization §1): default covers Ampere/Ada/Hopper/Blackwell (80;86;89;90;120) + PTX on last arch;
# NO --use_fast_math (IEEE exp/div required for lossless DeepSeek-V4.1 numerics).
set(QE_DSV4_CUDA_ARCHS "80;86;89;90;120" CACHE STRING "CUDA SASS targets for DSV4 (PTX emitted on last arch)")
set(QE_CPU_TUNE "generic" CACHE STRING "Portable -mtune for baseline DSV4 host objects (never -march=native)")
option(QE_DSV4_XRAY_BUILD "Compile optional DSV4 X-Ray / behavioral telemetry hooks (0-overhead when DSV4_XRAY=0)" ON)
set(QE_DSV4_XRAY_DEF "-DDSV4_XRAY_BUILD=$<IF:$<BOOL:${QE_DSV4_XRAY_BUILD}>,1,0>")
set(QE_DSV4_GENCODE)
list(LENGTH QE_DSV4_CUDA_ARCHS _n_archs)
set(_idx 0)
foreach(_a IN LISTS QE_DSV4_CUDA_ARCHS)
  math(EXPR _idx "${_idx} + 1")
  list(APPEND QE_DSV4_GENCODE $<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_${_a},code=sm_${_a}>)
  if(_idx EQUAL _n_archs)
    list(APPEND QE_DSV4_GENCODE $<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_${_a},code=compute_${_a}>)
  endif()
endforeach()

set(QE_DSV4_COMMON ${QE_DSV4_GENCODE} ${QE_DSV4_XRAY_DEF} $<$<COMPILE_LANGUAGE:CUDA>:--threads=0> -O3 $<$<COMPILE_LANGUAGE:CXX>:-mtune=${QE_CPU_TUNE}>)

# the engine: one device TU + sampling + the plain CPU lane, GGUF reader, safetensors reader
add_library(dsv4_obj OBJECT engine.cu tier_lane.cpp load_gguf.cpp ../../common/load_safetensors.cpp sample.cu
                            ../../common/kernels/sample.cu)
set_source_files_properties(engine.cu PROPERTIES COMPILE_OPTIONS "-lineinfo;-Xcompiler=-O3,-mtune=${QE_CPU_TUNE}")
# the CPU lane kernels, three tiers (baseline objects stay portable; AVX2/AVX-512 isolated via target pragmas)
foreach(isa avx512 skx avx2)
  add_library(dsv4_lane_${isa} OBJECT tier_lane_isa.cpp)
endforeach()
target_compile_options(dsv4_lane_avx512 PRIVATE -mtune=znver4)
target_compile_options(dsv4_lane_skx PRIVATE -mtune=skylake-avx512)
target_compile_options(dsv4_lane_avx2 PRIVATE -mtune=${QE_CPU_TUNE})
target_compile_definitions(dsv4_lane_avx512 PRIVATE DSV4_ISA_AVX512=1 DSV4_ISA_SKX=0)
target_compile_definitions(dsv4_lane_skx PRIVATE DSV4_ISA_AVX512=1 DSV4_ISA_SKX=1)
target_compile_definitions(dsv4_lane_avx2 PRIVATE DSV4_ISA_AVX512=0 DSV4_ISA_SKX=0)

set(QE_DSV4_OBJS $<TARGET_OBJECTS:dsv4_obj> $<TARGET_OBJECTS:dsv4_lane_avx512> $<TARGET_OBJECTS:dsv4_lane_skx> $<TARGET_OBJECTS:dsv4_lane_avx2>)
add_executable(dsv4_run main.cpp ${QE_DSV4_OBJS})
set_target_properties(dsv4_run PROPERTIES POSITION_INDEPENDENT_CODE OFF)
add_library(qdsv4 SHARED capi.cpp ${QE_DSV4_OBJS})
set_target_properties(qdsv4 PROPERTIES DEFINE_SYMBOL "")   # no qdsv4_EXPORTS define (the former build had none)

# Standalone QEngine Performance Tunner Level 1 Hardware Profiler CLI (common for all QEngine models)
set(QE_DSV4_EXTRA_TARGETS)
if(EXISTS ${CMAKE_SOURCE_DIR}/src/common/perf_tuner/qe_hwprobe_main.cu)
  add_executable(qe_hwprobe ${CMAKE_SOURCE_DIR}/src/common/perf_tuner/qe_hwprobe_main.cu)
  set_target_properties(qe_hwprobe PROPERTIES POSITION_INDEPENDENT_CODE OFF)
  list(APPEND QE_DSV4_EXTRA_TARGETS qe_hwprobe)
endif()
# Synthetic GPU kernel exactness unit test (Wave 2: MXFP4 MMA, F8 MMA, vectorized deq, head MMA, FP8 mapped Engram)
if(EXISTS ${CMAKE_SOURCE_DIR}/tests/dsv4_kernels_unit.cu)
  add_executable(dsv4_kernels_unit ${CMAKE_SOURCE_DIR}/tests/dsv4_kernels_unit.cu)
  set_target_properties(dsv4_kernels_unit PROPERTIES POSITION_INDEPENDENT_CODE OFF)
  list(APPEND QE_DSV4_EXTRA_TARGETS dsv4_kernels_unit)
endif()

foreach(t dsv4_obj dsv4_lane_avx512 dsv4_lane_skx dsv4_lane_avx2 dsv4_run qdsv4 ${QE_DSV4_EXTRA_TARGETS})
  target_compile_options(${t} PRIVATE ${QE_DSV4_COMMON})
  target_include_directories(${t} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/src $<$<COMPILE_LANGUAGE:CXX>:${QE_DSV4_CUDA_INC}>)
  set_target_properties(${t} PROPERTIES EXCLUDE_FROM_ALL ON)
endforeach()
foreach(t dsv4_run qdsv4 ${QE_DSV4_EXTRA_TARGETS})   # linked as nvcc linked them: static CUDA runtime, -lcublas -lcublasLt -lpthread
  set_target_properties(${t} PROPERTIES LINKER_LANGUAGE CUDA CUDA_RUNTIME_LIBRARY Static
                        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR} LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
  target_link_libraries(${t} PRIVATE cublas cublasLt pthread)
endforeach()
