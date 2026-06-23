set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${BINARY_LOCATION}/benchmark)

if(GPUNTT_BUILD_BENCHMARK_SWEEP)
    add_executable(benchmark_sweep bench_sweep.cu)
    target_link_libraries(benchmark_sweep PRIVATE ntt CUDA::cudart)
    target_include_directories(benchmark_sweep PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    set_target_properties(benchmark_sweep PROPERTIES
        CUDA_SEPARABLE_COMPILATION OFF
        POSITION_INDEPENDENT_CODE ON
        CUDA_RUNTIME_LIBRARY Static
        CUDA_ARCHITECTURES ${CMAKE_CUDA_ARCHITECTURES}
    )
endif()

if(GPUNTT_BUILD_BENCHMARKS)
    include(FetchContent)
    FetchContent_Declare(
      nvbench
      GIT_REPOSITORY https://github.com/NVIDIA/nvbench.git
      GIT_TAG        2d9eafc7654c1d00ab7a14d5e5bd659f6fea0c69
      GIT_SHALLOW    OFF
      PATCH_COMMAND patch -p1 --forward --silent
                    -i ${CMAKE_CURRENT_SOURCE_DIR}/patches/nvbench-cuda13-device_info.patch
      UPDATE_DISCONNECTED TRUE
    )
    set(FETCHCONTENT_UPDATES_DISCONNECTED nvbench ON)
    FetchContent_MakeAvailable(nvbench)

    set(EXECUTABLES
        benchmark_merge_ntt bench_merge_ntt.cu
        benchmark_4step_ntt bench_4step_ntt.cu
    )

    function(add_benchmark exe source)
        add_executable(${exe} ${source})
        target_link_libraries(${exe} PRIVATE ntt CUDA::cudart nvbench::main)
        set_target_properties(${exe} PROPERTIES
            CUDA_SEPARABLE_COMPILATION OFF
            POSITION_INDEPENDENT_CODE ON
            CUDA_RUNTIME_LIBRARY Static
            CUDA_ARCHITECTURES ${CMAKE_CUDA_ARCHITECTURES}
        )
    endfunction()

    list(LENGTH EXECUTABLES EXECUTABLES_LENGTH)
    math(EXPR EXECUTABLES_COUNT "${EXECUTABLES_LENGTH} / 2")
    math(EXPR EXECUTABLES_COUNT_LOOP "${EXECUTABLES_COUNT} - 1")

    foreach(i RANGE 0 ${EXECUTABLES_COUNT_LOOP})
        math(EXPR index1 "${i} * 2")
        math(EXPR index2 "${i} * 2 + 1")
        list(GET EXECUTABLES ${index1} exe)
        list(GET EXECUTABLES ${index2} source)
        add_benchmark(${exe} ${source})
    endforeach()
endif()
