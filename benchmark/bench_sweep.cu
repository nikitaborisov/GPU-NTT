// Copyright 2024 Alişah Özcan
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <thrust/counting_iterator.h>
#include <thrust/device_vector.h>
#include <thrust/transform.h>

#include "bench_util.cuh"
#include "gpuntt/ntt_4step/ntt_4step.cuh"
#include "gpuntt/ntt_merge/ntt.cuh"

using namespace gpuntt;

namespace
{

struct sweep_config
{
    int device = 0;
    int logn_min = 12;
    int logn_max = 24;
    int batch = 1;
    int warmup = 3;
    int iters = 20;
};

void check_cuda(cudaError_t err, const char* what)
{
    if (err != cudaSuccess)
    {
        fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

template <typename T>
void fill_random(thrust::device_vector<T>& data, std::uint32_t seed)
{
    thrust::transform(thrust::counting_iterator<int>(0),
                      thrust::counting_iterator<int>(static_cast<int>(data.size())),
                      data.begin(), random_functor<T>(seed));
}

double median_ms(std::vector<double> samples)
{
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

template <typename T>
double time_merge_ntt(int logn, type direction, int batch, int warmup, int iters,
                      cudaStream_t stream)
{
    const int ring_size = 1 << logn;
    thrust::device_vector<T> inout(static_cast<std::size_t>(ring_size) * batch);
    thrust::device_vector<Root<T>> roots(static_cast<std::size_t>(ring_size >> 1));
    fill_random(inout, 1234);
    fill_random(roots, 5678);

    Modulus<T> modulus(static_cast<T>(10000ULL));
    Ninverse<T> n_inv(static_cast<T>(20000ULL));

    ntt_configuration<T> cfg = {
        .n_power = logn,
        .ntt_type = direction,
        .ntt_layout = PerPolynomial,
        .reduction_poly = ReductionPolynomial::X_N_minus,
        .zero_padding = false,
        .mod_inverse = n_inv,
        .stream = stream,
    };

    auto run = [&]()
    {
        GPU_NTT_Inplace(thrust::raw_pointer_cast(inout.data()),
                        thrust::raw_pointer_cast(roots.data()), modulus, cfg,
                        batch);
    };

    for (int i = 0; i < warmup; ++i)
    {
        run();
    }
    check_cuda(cudaStreamSynchronize(stream), "warmup sync");

    cudaEvent_t start;
    cudaEvent_t stop;
    check_cuda(cudaEventCreate(&start), "cudaEventCreate start");
    check_cuda(cudaEventCreate(&stop), "cudaEventCreate stop");

    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(iters));
    for (int i = 0; i < iters; ++i)
    {
        check_cuda(cudaEventRecord(start, stream), "cudaEventRecord start");
        run();
        check_cuda(cudaEventRecord(stop, stream), "cudaEventRecord stop");
        check_cuda(cudaEventSynchronize(stop), "cudaEventSynchronize stop");

        float ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&ms, start, stop), "cudaEventElapsedTime");
        samples.push_back(static_cast<double>(ms));
    }

    check_cuda(cudaEventDestroy(start), "cudaEventDestroy start");
    check_cuda(cudaEventDestroy(stop), "cudaEventDestroy stop");

    return median_ms(std::move(samples));
}

template <typename T>
double time_4step_ntt(int logn, type direction, int batch, int warmup, int iters,
                      cudaStream_t stream)
{
    const int ring_size = 1 << logn;
    const std::vector<int> shape = bench_matrix_dimention(logn);

    thrust::device_vector<T> input(static_cast<std::size_t>(ring_size) * batch);
    thrust::device_vector<T> output(static_cast<std::size_t>(ring_size) * batch);
    thrust::device_vector<Root<T>> w_table(static_cast<std::size_t>(ring_size));
    thrust::device_vector<Root<T>> n1_table(static_cast<std::size_t>(shape[0] >> 1));
    thrust::device_vector<Root<T>> n2_table(static_cast<std::size_t>(shape[1] >> 1));
    fill_random(input, 1234);
    fill_random(output, 2345);
    fill_random(w_table, 3456);
    fill_random(n1_table, 4567);
    fill_random(n2_table, 5678);

    Modulus<T> modulus(static_cast<T>(10000ULL));
    Ninverse<T> n_inv(static_cast<T>(20000ULL));

    ntt4step_configuration<T> cfg = {
        .n_power = logn,
        .ntt_type = direction,
        .mod_inverse = n_inv,
        .stream = stream,
    };

    auto run = [&]()
    {
        GPU_4STEP_NTT(thrust::raw_pointer_cast(input.data()),
                      thrust::raw_pointer_cast(output.data()),
                      thrust::raw_pointer_cast(n2_table.data()),
                      thrust::raw_pointer_cast(n1_table.data()),
                      thrust::raw_pointer_cast(w_table.data()), modulus, cfg,
                      batch);
    };

    for (int i = 0; i < warmup; ++i)
    {
        run();
    }
    check_cuda(cudaStreamSynchronize(stream), "warmup sync");

    cudaEvent_t start;
    cudaEvent_t stop;
    check_cuda(cudaEventCreate(&start), "cudaEventCreate start");
    check_cuda(cudaEventCreate(&stop), "cudaEventCreate stop");

    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(iters));
    for (int i = 0; i < iters; ++i)
    {
        check_cuda(cudaEventRecord(start, stream), "cudaEventRecord start");
        run();
        check_cuda(cudaEventRecord(stop, stream), "cudaEventRecord stop");
        check_cuda(cudaEventSynchronize(stop), "cudaEventSynchronize stop");

        float ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&ms, start, stop), "cudaEventElapsedTime");
        samples.push_back(static_cast<double>(ms));
    }

    check_cuda(cudaEventDestroy(start), "cudaEventDestroy start");
    check_cuda(cudaEventDestroy(stop), "cudaEventDestroy stop");

    return median_ms(std::move(samples));
}

template <typename T>
void run_sweep(const sweep_config& cfg, const char* bits_label, cudaStream_t stream)
{
    static const char* algos[] = {"merge", "4step"};
    static const type directions[] = {FORWARD, INVERSE};
    static const char* direction_labels[] = {"forward", "inverse"};

    for (int logn = cfg.logn_min; logn <= cfg.logn_max; ++logn)
    {
        for (const char* algo : algos)
        {
            for (int d = 0; d < 2; ++d)
            {
                double ms = 0.0;
                if (std::string(algo) == "merge")
                {
                    ms = time_merge_ntt<T>(logn, directions[d], cfg.batch, cfg.warmup,
                                           cfg.iters, stream);
                }
                else if (logn >= 12)
                {
                    ms = time_4step_ntt<T>(logn, directions[d], cfg.batch, cfg.warmup,
                                           cfg.iters, stream);
                }
                else
                {
                    continue;
                }

                const double us = ms * 1000.0;
                printf("%s,%s,%s,%d,%.3f\n", bits_label, algo, direction_labels[d],
                       logn, us);
                fflush(stdout);
            }
        }
    }
}

void print_usage(const char* prog)
{
    fprintf(stderr,
            "Usage: %s [options]\n"
            "\n"
            "Sweep GPU NTT timings (CUDA events, median of iterations).\n"
            "\n"
            "Options:\n"
            "  --device N       CUDA device index (default: 0)\n"
            "  --logn-min N     minimum log ring size (default: 12)\n"
            "  --logn-max N     maximum log ring size (default: 24)\n"
            "  --batch N        batch count (default: 1)\n"
            "  --warmup N       warmup iterations per case (default: 3)\n"
            "  --iters N        timed iterations per case (default: 20)\n"
            "\n"
            "CSV columns: bits,algo,direction,logN,gpu_us\n",
            prog);
}

bool parse_args(int argc, char** argv, sweep_config& cfg)
{
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        auto need_value = [&](const char* flag) -> const char*
        {
            if (i + 1 >= argc)
            {
                fprintf(stderr, "missing value for %s\n", flag);
                print_usage(argv[0]);
                std::exit(1);
            }
            return argv[++i];
        };

        if (arg == "--device")
        {
            cfg.device = std::atoi(need_value("--device"));
        }
        else if (arg == "--logn-min")
        {
            cfg.logn_min = std::atoi(need_value("--logn-min"));
        }
        else if (arg == "--logn-max")
        {
            cfg.logn_max = std::atoi(need_value("--logn-max"));
        }
        else if (arg == "--batch")
        {
            cfg.batch = std::atoi(need_value("--batch"));
        }
        else if (arg == "--warmup")
        {
            cfg.warmup = std::atoi(need_value("--warmup"));
        }
        else if (arg == "--iters")
        {
            cfg.iters = std::atoi(need_value("--iters"));
        }
        else if (arg == "--help" || arg == "-h")
        {
            print_usage(argv[0]);
            return false;
        }
        else
        {
            fprintf(stderr, "unknown argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            std::exit(1);
        }
    }
    return true;
}

} // namespace

int main(int argc, char** argv)
{
    sweep_config cfg;
    if (!parse_args(argc, argv, cfg))
    {
        return 0;
    }

    if (cfg.logn_min > cfg.logn_max)
    {
        fprintf(stderr, "logn-min must be <= logn-max\n");
        return 1;
    }
    if (cfg.logn_min < 12)
    {
        fprintf(stderr, "note: 4-step cases are skipped for logN < 12\n");
    }

    check_cuda(cudaSetDevice(cfg.device), "cudaSetDevice");

    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, cfg.device), "cudaGetDeviceProperties");
    fprintf(stderr, "device [%d] %s | logN %d..%d | warmup %d | iters %d\n",
            cfg.device, prop.name, cfg.logn_min, cfg.logn_max, cfg.warmup, cfg.iters);

    cudaStream_t stream{};
    check_cuda(cudaStreamCreate(&stream), "cudaStreamCreate");

    printf("bits,algo,direction,logN,gpu_us\n");
    run_sweep<Data32>(cfg, "32", stream);
    run_sweep<Data64>(cfg, "64", stream);

    check_cuda(cudaStreamDestroy(stream), "cudaStreamDestroy");
    return 0;
}
