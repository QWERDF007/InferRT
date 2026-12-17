#include <cxxopts.hpp>

#ifdef _MSC_VER
#    pragma warning(push)
#    pragma warning(disable : 4244)
#endif
#include <faiss/Index.h>
#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/IndexIVFPQ.h>
#include <faiss/index_io.h>
#if INFERRT_BUILD_TENSORRT
#    include <cuda_runtime_api.h>
#    include <faiss/gpu/GpuCloner.h>
#    include <faiss/gpu/StandardGpuResources.h>
#endif
#ifdef _MSC_VER
#    pragma warning(pop)
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#    include <psapi.h>
#    pragma comment(lib, "psapi.lib")
#else
#    include <sys/resource.h>
#endif

namespace {

struct BuiltIndex
{
    std::string                         device    = "cpu";
    std::string                         precision = "FP32";
    bool                                is_gpu    = false;
    std::unique_ptr<faiss::IndexFlatIP> quantizer;
#if INFERRT_BUILD_TENSORRT
    std::unique_ptr<faiss::gpu::StandardGpuResources> gpu_res;
#endif
    std::unique_ptr<faiss::Index> index;
    double                        build_ms      = 0.0;
    double                        vram_delta_mb = -1.0;
};

double currentPeakRssMb()
{
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
    {
        return static_cast<double>(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0);
    }
    return -1.0;
#else
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0)
    {
#    ifdef __APPLE__
        return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
#    else
        return static_cast<double>(ru.ru_maxrss) / 1024.0;
#    endif
    }
    return -1.0;
#endif
}

std::uint64_t measureIndexBytes(const BuiltIndex &built, const std::filesystem::path &temp_dir)
{
    const std::filesystem::path base_dir = temp_dir.empty() ? std::filesystem::current_path() : temp_dir;
    const std::filesystem::path tmp_path = base_dir / "measured_index.faiss";
    struct Guard
    {
        std::filesystem::path path;
        ~Guard()
        {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    } cleanup{tmp_path};

    const faiss::Index *cpu_index = built.index.get();
#if INFERRT_BUILD_TENSORRT
    std::unique_ptr<faiss::Index> cloned_cpu;
    if (built.is_gpu)
    {
        cloned_cpu.reset(faiss::gpu::index_gpu_to_cpu(built.index.get()));
        cpu_index = cloned_cpu.get();
    }
#endif
    const std::string path_str = tmp_path.string();
    faiss::write_index(cpu_index, path_str.c_str());
    return static_cast<std::uint64_t>(std::filesystem::file_size(tmp_path));
}

std::vector<float> readFloatMatrix(const std::string &path, size_t rows, size_t cols)
{
    const size_t  expected = rows * cols;
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in)
        throw std::runtime_error("Cannot open float matrix file: " + path);
    const auto bytes = in.tellg();
    if (bytes != static_cast<std::streamoff>(expected * sizeof(float)))
        throw std::runtime_error("Float matrix size mismatch for " + path);
    std::vector<float> data(expected);
    in.seekg(0);
    if (!in.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(expected * sizeof(float))))
        throw std::runtime_error("Failed reading float matrix: " + path);
    return data;
}

double elapsedMs(std::chrono::steady_clock::time_point start, std::chrono::steady_clock::time_point end)
{
    return std::chrono::duration<double, std::milli>(end - start).count();
}

void syncDevice(bool is_gpu)
{
#if INFERRT_BUILD_TENSORRT
    if (is_gpu)
        cudaDeviceSynchronize();
#else
    (void)is_gpu;
#endif
}

/**
 * @brief Build and populate a CPU or GPU Faiss index for the benchmarked method.
 */
BuiltIndex buildFaissIndex(const std::string &method, const std::vector<float> &db, int num_vectors, int dim)
{
    BuiltIndex out;
    const auto build_start = std::chrono::steady_clock::now();

    if (method == "flat-cpu")
    {
        auto flat = std::make_unique<faiss::IndexFlatIP>(dim);
        flat->add(num_vectors, db.data());
        out.index = std::move(flat);
    }
    else if (method == "flat-gpu")
    {
#if INFERRT_BUILD_TENSORRT
        cudaFree(nullptr);
        size_t free_before = 0;
        size_t total_mem   = 0;
        const bool got_before = (cudaMemGetInfo(&free_before, &total_mem) == cudaSuccess);

        out.is_gpu  = true;
        out.device  = "cuda:0";
        out.gpu_res = std::make_unique<faiss::gpu::StandardGpuResources>();
        faiss::IndexFlatIP cpu_flat(dim);
        out.index.reset(faiss::gpu::index_cpu_to_gpu(out.gpu_res.get(), 0, &cpu_flat));
        out.index->add(num_vectors, db.data());
        syncDevice(true);

        size_t free_after = 0;
        if (got_before && cudaMemGetInfo(&free_after, &total_mem) == cudaSuccess)
        {
            const double delta_bytes = free_before > free_after ? static_cast<double>(free_before - free_after) : 0.0;
            out.vram_delta_mb        = delta_bytes / (1024.0 * 1024.0);
        }
#else
        throw std::runtime_error("flat-gpu requires INFERRT_BUILD_TENSORRT=ON with GPU Faiss");
#endif
    }
    else if (method == "ivf-cpu")
    {
        const int nlist = std::max(1, std::min(64, num_vectors / 40));
        out.quantizer   = std::make_unique<faiss::IndexFlatIP>(dim);
        auto ivf = std::make_unique<faiss::IndexIVFFlat>(out.quantizer.get(), dim, nlist, faiss::METRIC_INNER_PRODUCT);
        ivf->train(num_vectors, db.data());
        ivf->add(num_vectors, db.data());
        ivf->nprobe = std::max(1, nlist / 4);
        out.index   = std::move(ivf);
    }
    else if (method == "ivf-pq-cpu")
    {
        const int nlist = std::max(1, std::min(64, num_vectors / 40));
        int       m     = 1;
        for (int cand : {8, 4, 2, 1})
        {
            if (dim % cand == 0)
            {
                m = cand;
                break;
            }
        }
        const int nbits = (num_vectors >= 256) ? 8 : 4;
        if (num_vectors < (1 << nbits))
            throw std::runtime_error("ivf-pq-cpu requires at least 16 training vectors");
        out.precision = (nbits == 8) ? "PQ8" : "PQ4";
        out.quantizer = std::make_unique<faiss::IndexFlatIP>(dim);
        auto ivfpq    = std::make_unique<faiss::IndexIVFPQ>(
            out.quantizer.get(), dim, nlist, m, nbits, faiss::METRIC_INNER_PRODUCT);
        ivfpq->train(num_vectors, db.data());
        ivfpq->add(num_vectors, db.data());
        ivfpq->nprobe = std::max(1, nlist / 4);
        out.index     = std::move(ivfpq);
    }
    else
    {
        throw std::invalid_argument("Unsupported method: " + method);
    }

    out.build_ms = elapsedMs(build_start, std::chrono::steady_clock::now());
    return out;
}

void printJsonReport(const std::string &method, const BuiltIndex &built, const std::vector<double> &times_ms,
                     const std::vector<faiss::idx_t> &ids, int num_queries, int top_k, std::uint64_t index_bytes,
                     double peak_rss_mb)
{
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "{\"method\":\"" << method << "\","
              << "\"device\":\"" << built.device << "\","
              << "\"precision\":\"" << built.precision << "\","
              << "\"build_ms\":" << built.build_ms << ","
              << "\"index_bytes\":" << index_bytes << ","
              << "\"peak_rss_mb\":";
    if (peak_rss_mb >= 0.0)
    {
        std::cout << peak_rss_mb;
    }
    else
    {
        std::cout << "null";
    }
    std::cout << ",\"peak_vram_mb\":";
    if (built.is_gpu && built.vram_delta_mb >= 0.0)
    {
        std::cout << built.vram_delta_mb;
    }
    else
    {
        std::cout << "null";
    }
    std::cout << ","
              << "\"times_ms\":[";
    for (size_t i = 0; i < times_ms.size(); ++i)
    {
        if (i)
            std::cout << ',';
        std::cout << times_ms[i];
    }
    std::cout << "],\"ranked_ids\":[";
    for (int q = 0; q < num_queries; ++q)
    {
        if (q)
            std::cout << ',';
        std::cout << '[';
        for (int k = 0; k < top_k; ++k)
        {
            if (k)
                std::cout << ',';
            std::cout << ids[static_cast<size_t>(q) * static_cast<size_t>(top_k) + static_cast<size_t>(k)];
        }
        std::cout << ']';
    }
    std::cout << "]}\n";
}

} // namespace

int main(int argc, char **argv)
try
{
    cxxopts::Options options("inferrt_benchmark_index", "Native C++ Faiss benchmark (Flat / IVF / IVFPQ)");
    options.add_options()
        ("method", "Method: flat-cpu|flat-gpu|ivf-cpu|ivf-pq-cpu", cxxopts::value<std::string>())
        ("db", "Path to float32 db matrix [N, D]", cxxopts::value<std::string>())
        ("queries", "Path to float32 queries matrix [Q, D]", cxxopts::value<std::string>())
        ("num-vectors", "Number of database vectors", cxxopts::value<int>())
        ("dim", "Vector dimension", cxxopts::value<int>())
        ("num-queries", "Number of query vectors", cxxopts::value<int>())
        ("top-k", "Top-K", cxxopts::value<int>())
        ("warmup", "Warmup iterations", cxxopts::value<int>()->default_value("3"))
        ("repeats", "Measured iterations", cxxopts::value<int>()->default_value("20"))
        ("query-mode", "batch|single", cxxopts::value<std::string>()->default_value("batch"));

    const auto args        = options.parse(argc, argv);
    const auto method      = args["method"].as<std::string>();
    const auto db_path     = args["db"].as<std::string>();
    const auto query_path  = args["queries"].as<std::string>();
    const int  num_vectors = args["num-vectors"].as<int>();
    const int  dim         = args["dim"].as<int>();
    const int  num_queries = args["num-queries"].as<int>();
    const int  top_k       = args["top-k"].as<int>();
    const int  warmup      = args["warmup"].as<int>();
    const int  repeats     = args["repeats"].as<int>();
    const auto query_mode  = args["query-mode"].as<std::string>();

    if (num_vectors < 2 || dim < 1 || num_queries < 1 || top_k < 1 || top_k >= num_vectors || repeats < 1 || warmup < 0)
        throw std::invalid_argument("Invalid benchmark dimensions or iteration counts");
    if (query_mode != "batch" && query_mode != "single")
        throw std::invalid_argument("query-mode must be batch or single");

    const auto db      = readFloatMatrix(db_path, static_cast<size_t>(num_vectors), static_cast<size_t>(dim));
    const auto queries = readFloatMatrix(query_path, static_cast<size_t>(num_queries), static_cast<size_t>(dim));
    const auto built   = buildFaissIndex(method, db, num_vectors, dim);

    std::vector<float>        dists(static_cast<size_t>(num_queries) * static_cast<size_t>(top_k));
    std::vector<faiss::idx_t> ids(static_cast<size_t>(num_queries) * static_cast<size_t>(top_k));
    std::vector<double>       times_ms;

    if (query_mode == "batch")
    {
        for (int w = 0; w < warmup; ++w)
        {
            built.index->search(num_queries, queries.data(), top_k, dists.data(), ids.data());
            syncDevice(built.is_gpu);
        }
        times_ms.reserve(static_cast<size_t>(repeats));
        for (int r = 0; r < repeats; ++r)
        {
            const auto t0 = std::chrono::steady_clock::now();
            built.index->search(num_queries, queries.data(), top_k, dists.data(), ids.data());
            syncDevice(built.is_gpu);
            times_ms.push_back(elapsedMs(t0, std::chrono::steady_clock::now()));
        }
    }
    else
    {
        for (int w = 0; w < warmup; ++w)
        {
            built.index->search(1, queries.data(), top_k, dists.data(), ids.data());
            syncDevice(built.is_gpu);
        }
        times_ms.reserve(static_cast<size_t>(repeats) * static_cast<size_t>(num_queries));
        for (int r = 0; r < repeats; ++r)
        {
            for (int q = 0; q < num_queries; ++q)
            {
                const float  *q_ptr  = queries.data() + static_cast<size_t>(q) * static_cast<size_t>(dim);
                float        *d_ptr  = dists.data() + static_cast<size_t>(q) * static_cast<size_t>(top_k);
                faiss::idx_t *id_ptr = ids.data() + static_cast<size_t>(q) * static_cast<size_t>(top_k);
                const auto    t0     = std::chrono::steady_clock::now();
                built.index->search(1, q_ptr, top_k, d_ptr, id_ptr);
                syncDevice(built.is_gpu);
                times_ms.push_back(elapsedMs(t0, std::chrono::steady_clock::now()));
            }
        }
    }

    const double        peak_rss_mb = currentPeakRssMb();
    const std::uint64_t index_bytes = measureIndexBytes(built, std::filesystem::path(db_path).parent_path());

    printJsonReport(method, built, times_ms, ids, num_queries, top_k, index_bytes, peak_rss_mb);
    return 0;
}
catch (const std::exception &ex)
{
    std::cerr << ex.what() << "\n";
    return 1;
}
