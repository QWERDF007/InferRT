/**
 * @file FaissSearchCommon.cpp
 * @brief 图像级检索与 ROI 检索共用工具实现。
 */

#include "FaissSearchCommon.hpp"

#include <faiss/impl/FaissException.h>

#pragma warning(push)
#pragma warning(disable : 4244)
#if INFERRT_BUILD_TENSORRT
#    include <faiss/gpu/GpuCloner.h>
#    include <inferrt/model/Utils.hpp>
#endif
#include <faiss/index_io.h>
#pragma warning(pop)
#include <inferrt/core/Exception.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <system_error>

namespace irt::search::priv {
namespace fs = std::filesystem;
std::filesystem::path featureStorePath(const std::filesystem::path &index_path)
{
    return index_path.string() + ".features.tmp";
}

FeatureStore::FeatureStore(std::filesystem::path path, size_t item_count, int feature_dim)
    : path_(std::move(path))
    , item_count_(item_count)
    , feature_dim_(feature_dim)
{
    if (path_.empty() || item_count_ == 0 || feature_dim_ <= 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Feature store configuration is invalid");
    }
    if (!path_.parent_path().empty())
    {
        fs::create_directories(path_.parent_path());
    }

    std::error_code ec;
    fs::remove(path_, ec);
    if (ec)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Failed to prepare feature store: %s",
                             path_.string().c_str());
    }

    output_.open(path_, std::ios::binary | std::ios::trunc);
    if (!output_)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Failed to create feature store: %s",
                             path_.string().c_str());
    }
    const auto element_count = irt::checkedSizeMul(item_count_, static_cast<size_t>(feature_dim_),
                                                   "Feature store elements");
    const auto byte_count = irt::checkedSizeMul(element_count, sizeof(float), "Feature store bytes");
    if (byte_count > 0)
    {
        output_.seekp(irt::checkedSizeToStreamoff(byte_count - 1, "Feature store size"), std::ios::beg);
        output_.put('\0');
        output_.seekp(0, std::ios::beg);
    }
    written_.assign(item_count_, 0);
}

FeatureStore::~FeatureStore()
{
    if (output_.is_open())
    {
        output_.close();
    }
    std::error_code ec;
    fs::remove(path_, ec);
}

void FeatureStore::validateRange(size_t begin, size_t count) const
{
    if (begin > item_count_ || count > item_count_ - begin)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Feature store range is invalid");
    }
}

void FeatureStore::writeBatch(size_t begin, size_t count, const std::vector<float> &features)
{
    if (writing_finished_ || !output_ || begin != next_write_index_)
    {
        throw irt::Exception(irt::Status::INVALID_OPERATION, "Feature store is not writable");
    }
    writeBatchAt(begin, count, features);
    next_write_index_ += count;
}

void FeatureStore::writeBatchAt(size_t begin, size_t count, std::span<const float> features)
{
    if (writing_finished_ || !output_)
    {
        throw irt::Exception(irt::Status::INVALID_OPERATION, "Feature store is not writable");
    }
    validateRange(begin, count);
    const auto expected_elements = irt::checkedSizeMul(count, static_cast<size_t>(feature_dim_),
                                                       "Feature store batch elements");
    if (features.size() != expected_elements)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Feature store batch size mismatch");
    }

    for (size_t index = begin; index < begin + count; ++index)
    {
        if (written_[index] != 0)
        {
            throw irt::Exception(irt::Status::INVALID_OPERATION, "Feature store range was already written");
        }
    }

    const auto offset_elements = irt::checkedSizeMul(begin, static_cast<size_t>(feature_dim_),
                                                     "Feature store write offset");
    const auto offset_bytes = irt::checkedSizeMul(offset_elements, sizeof(float), "Feature store write offset");
    output_.seekp(irt::checkedSizeToStreamoff(offset_bytes, "Feature store write offset"), std::ios::beg);
    const auto write_bytes = irt::checkedSizeMul(features.size(), sizeof(float), "Feature store write bytes");
    output_.write(reinterpret_cast<const char *>(features.data()),
                  irt::checkedSizeToStreamsize(write_bytes, "Feature store write bytes"));
    if (!output_)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Failed to write feature store: %s",
                             path_.string().c_str());
    }
    for (size_t index = begin; index < begin + count; ++index)
    {
        written_[index] = 1;
    }
    written_count_ += count;
}

void FeatureStore::finishWriting()
{
    if (writing_finished_ || written_count_ != item_count_)
    {
        throw irt::Exception(irt::Status::INVALID_OPERATION, "Feature store is incomplete");
    }
    output_.close();
    writing_finished_ = true;
}

std::vector<float> FeatureStore::read(size_t index) const
{
    return readBatch(index, 1);
}

std::vector<float> FeatureStore::readBatch(size_t begin, size_t count) const
{
    validateRange(begin, count);
    if (!writing_finished_)
    {
        throw irt::Exception(irt::Status::INVALID_OPERATION, "Feature store is not ready for reading");
    }

    std::ifstream input(path_, std::ios::binary);
    if (!input)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Failed to open feature store: %s",
                             path_.string().c_str());
    }

    const auto offset_elements = irt::checkedSizeMul(begin, static_cast<size_t>(feature_dim_),
                                                     "Feature store read offset");
    const auto offset_bytes = irt::checkedSizeMul(offset_elements, sizeof(float), "Feature store read offset");
    input.seekg(irt::checkedSizeToStreamoff(offset_bytes, "Feature store read offset"), std::ios::beg);
    const auto element_count = irt::checkedSizeMul(count, static_cast<size_t>(feature_dim_),
                                                   "Feature store read elements");
    std::vector<float> features(element_count);
    const auto read_bytes = irt::checkedSizeMul(features.size(), sizeof(float), "Feature store read bytes");
    input.read(reinterpret_cast<char *>(features.data()), irt::checkedSizeToStreamsize(read_bytes, "Feature store read bytes"));
    if (!input)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Failed to read feature store: %s",
                             path_.string().c_str());
    }
    return features;
}

std::vector<float> FeatureStore::readBatch(const std::vector<size_t> &indices) const
{
    if (!writing_finished_)
    {
        throw irt::Exception(irt::Status::INVALID_OPERATION, "Feature store is not ready for reading");
    }

    std::ifstream input(path_, std::ios::binary);
    if (!input)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Failed to open feature store: %s",
                             path_.string().c_str());
    }

    const auto feature_size = static_cast<size_t>(feature_dim_);
    std::vector<float> features;
    features.reserve(irt::checkedSizeMul(indices.size(), feature_size, "Feature store indexed read elements"));
    std::vector<float> batch(feature_size);
    for (const size_t index : indices)
    {
        validateRange(index, 1);
        const auto offset_elements = irt::checkedSizeMul(index, feature_size, "Feature store indexed read offset");
        const auto offset_bytes = irt::checkedSizeMul(offset_elements, sizeof(float),
                                                      "Feature store indexed read offset");
        input.seekg(irt::checkedSizeToStreamoff(offset_bytes, "Feature store indexed read offset"), std::ios::beg);
        const auto read_bytes = irt::checkedSizeMul(batch.size(), sizeof(float), "Feature store indexed read bytes");
        input.read(reinterpret_cast<char *>(batch.data()),
                   irt::checkedSizeToStreamsize(read_bytes, "Feature store indexed read bytes"));
        if (!input)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Failed to read feature store: %s",
                                 path_.string().c_str());
        }
        features.insert(features.end(), batch.begin(), batch.end());
    }
    return features;
}

bool useCpuDiskIndex(const FaissIndexOptions &config) noexcept
{
    return config.faiss_backend == FaissBackend::CPU
        && config.index_storage == IndexStorage::Disk;
}

void validateIndexOptions(const FaissIndexOptions &config, const char *owner)
{
    switch (config.faiss_backend)
    {
    case FaissBackend::CPU:
        break;
    case FaissBackend::GPU:
#if INFERRT_BUILD_TENSORRT
        break;
#else
        throw Exception(Status::ERROR_NOT_IMPLEMENTED, "%s requires CPU Faiss in this build", owner);
#endif
    default:
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unsupported %s Faiss backend", owner);
    }

    switch (config.index_storage)
    {
    case IndexStorage::RAM:
    case IndexStorage::Disk:
        break;
    default:
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unsupported %s index storage", owner);
    }
}

const char *faissBackendName(FaissBackend backend) noexcept
{
    switch (backend)
    {
    case FaissBackend::CPU:
        return "cpu";
    case FaissBackend::GPU:
        return "gpu";
    }
    return "unknown";
}

const char *indexStorageName(IndexStorage storage) noexcept
{
    switch (storage)
    {
    case IndexStorage::RAM:
        return "ram";
    case IndexStorage::Disk:
        return "disk";
    }
    return "unknown";
}

const char *indexKindName(const FaissIndexOptions &config) noexcept
{
    return useCpuDiskIndex(config) ? "ivf_flat_ondisk" : "ivf_pq_ram";
}

FaissIndexBundle cloneCpuIndexToGpu(const faiss::Index *cpu_index, int device_id,
                                    irt::model::ModelPrecision precision)
{
#if INFERRT_BUILD_TENSORRT
    if (!cpu_index)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Cannot clone empty Faiss index to GPU");
    }

    irt::model::setCudaDevice(device_id);
    FaissIndexBundle bundle;
    bundle.gpu_resources = std::make_shared<faiss::gpu::StandardGpuResources>();
    faiss::gpu::GpuClonerOptions options;
    options.useFloat16 = (precision == irt::model::ModelPrecision::FP16);
    bundle.index.reset(
        faiss::gpu::index_cpu_to_gpu(bundle.gpu_resources.get(), device_id, cpu_index, &options));
    if (!bundle.index)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Failed to clone Faiss index to GPU");
    }
    return bundle;
#else
    (void)cpu_index;
    (void)device_id;
    (void)precision;
    throw Exception(Status::ERROR_NOT_IMPLEMENTED, "GPU Faiss is not enabled");
#endif
}

FaissIndexBundle moveCpuIndexToConfiguredBackend(std::unique_ptr<faiss::Index> cpu_index,
                                                 FaissBackend       backend, int device_id,
                                                 irt::model::ModelPrecision    precision)
{
    if (!cpu_index)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Cannot move empty Faiss index");
    }

    FaissIndexBundle bundle;
    switch (backend)
    {
    case FaissBackend::CPU:
        bundle.index = std::move(cpu_index);
        break;
    case FaissBackend::GPU:
        bundle = cloneCpuIndexToGpu(cpu_index.get(), device_id, precision);
        break;
    default:
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unsupported Faiss backend");
    }

    return bundle;
}

util::ManifestEntries payloadIdentity(const std::filesystem::path &index, const FaissIndexOptions &config)
{
    util::ManifestEntries fields{{"index_fnv1a64", util::fileChecksum(index)}};
    if (useCpuDiskIndex(config))
        fields.emplace_back("ivf_data_fnv1a64", util::fileChecksum(cpuOnDiskIvfDataPath(index)));
    return fields;
}

std::unique_ptr<faiss::Index> writeConfiguredFaissIndex(size_t vector_count, int feature_dim,
                                           const std::filesystem::path &index_path, const FaissBuildSettings &config,
                                           const LoadFeatureCallback              &load_feature,
                                           const LoadFeatureBatchCallback         &load_feature_batch,
                                           const LoadFeatureIndexedBatchCallback  &load_feature_index_batch,
                                           const ImageSearchBuildProgressCallback &progress_callback)
{
    if (useCpuDiskIndex(config))
    {
        return buildCpuOnDiskIvfFlatIndex(vector_count, feature_dim, index_path, config.model_batch_size, load_feature,
                                         load_feature_batch, load_feature_index_batch, progress_callback);
    }

    // IVF-PQ is not meaningful for a tiny gallery and its training code requires
    // substantially more samples than are available here. Keep the exact flat
    // index in that case; it is also a safer default for sample-sized galleries.
    constexpr size_t kExactFlatIndexMaxVectors = 256;
    auto             cpu_index
        = vector_count <= kExactFlatIndexMaxVectors
              ? buildRamFlatIndex(vector_count, feature_dim, config.model_batch_size, load_feature,
                                  load_feature_batch, progress_callback)
              : buildRamIvfPqIndex(vector_count, feature_dim, config.model_batch_size, load_feature,
                                   load_feature_batch, load_feature_index_batch, progress_callback,
                                   config.faiss_backend == FaissBackend::GPU);

    faiss::write_index(cpu_index.get(), index_path.string().c_str());
    return cpu_index;
}

FaissIndexBundle loadConfiguredFaissIndex(const std::filesystem::path &index_path, const FaissBuildSettings &config)
{
    std::unique_ptr<faiss::Index> cpu_index;
    try
    {
        cpu_index = useCpuDiskIndex(config) ? loadCpuOnDiskIvfFlatIndex(index_path)
                                           : std::unique_ptr<faiss::Index>(faiss::read_index(index_path.string().c_str()));
    }
    catch (const faiss::FaissException &err)
    {
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Cannot read FAISS index %s: %s", index_path.string().c_str(), err.what());
    }
    if (!cpu_index)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Failed to load Faiss index: %s",
                             index_path.string().c_str());
    }

    if (useCpuDiskIndex(config))
    {
        FaissIndexBundle bundle;
        bundle.index = std::move(cpu_index);
        return bundle;
    }

    return moveCpuIndexToConfiguredBackend(std::move(cpu_index), config.faiss_backend,
                                           config.device_id, config.model_precision);
}

} // namespace irt::search::priv
