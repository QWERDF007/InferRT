#pragma once

/**
 * @file FaissSearchCommon.hpp
 * @brief 图像级检索与 ROI 检索共用的Faiss 索引构建与加载。
 */

#include "ImageSearchFaissIndex.hpp"
#include "Fnv1a.hpp"
#include "ArtifactStaging.hpp"

#include <inferrt/core/Tensor.hpp>
#include <inferrt/util/FileManifest.hpp>
#include <span>
#include <inferrt/search/ImageSearch.hpp>

#pragma warning(push)
#pragma warning(disable : 4244)
#include <faiss/Index.h>
#if INFERRT_BUILD_TENSORRT
#    include <faiss/gpu/StandardGpuResources.h>
#else
namespace faiss::gpu {
class StandardGpuResources;
}
#endif
#pragma warning(pop)

#include <array>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace irt::search::priv {

// A backend may reopen its input by name. Give it only the verified bytes,
// including on lazy initialization after the original path has been replaced.
template<class Encoder, class Config>
std::unique_ptr<Encoder> loadEncoder(const Config &config, const std::filesystem::path &weights,
                                     const std::string &checksum)
{
    internal::ArtifactStaging stage(std::filesystem::temp_directory_path());
    stage.data.replace_extension(weights.extension());
    // copy_file propagates the read-only attribute on Windows, preventing cleanup.
    internal::Fnv1a64 digest;
    stage.write([&](std::ostream &out)
    {
        std::ifstream input(weights, std::ios::binary);
        if (!input)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Cannot open search weights: %s", weights.string().c_str());
        std::array<char, 65536> buffer;
        while (input.read(buffer.data(), buffer.size()) || input.gcount())
        {
            digest.update({buffer.data(), static_cast<size_t>(input.gcount())});
            out.write(buffer.data(), input.gcount());
        }
        if (input.bad() || !input.eof())
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Cannot read search weights: %s", weights.string().c_str());
    });
    if (std::to_string(digest.value()) != checksum)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Cannot snapshot matching search weights: %s",
                        weights.string().c_str());
    return std::make_unique<Encoder>(config, stage.data);
}

// Both row formats use canonical decimal IDs and newline-free source identities.
inline void addRow(internal::Fnv1a64 &digest, std::string_view id, std::string_view source)
{
    digest.update(id);
    digest.update("\n");
    digest.update(source);
    digest.update("\n");
}

/**
 * @brief 返回构建阶段使用的临时特征文件路径。
 */
std::filesystem::path featureStorePath(const std::filesystem::path &index_path);

/**
 * @brief 构建阶段的临时特征存储。
 *
 * 特征先按模型 batch 写入临时文件，Faiss 建库阶段按需读取，避免图库特征在内存中完整驻留，
 * 同时让“特征提取”和“索引构建”成为两个独立的进度阶段。
 */
class FeatureStore
{
public:
    FeatureStore(std::filesystem::path path, size_t item_count, int feature_dim);
    ~FeatureStore();

    FeatureStore(const FeatureStore &)            = delete;
    FeatureStore &operator=(const FeatureStore &) = delete;

    void writeBatch(size_t begin, size_t count, const std::vector<float> &features);
    /**
     * @brief 将一批特征写入任意连续位置。
     *
     * ROI 搜索会按图像分组提取特征，但 Faiss ID 仍需保持调用方传入的 ROI 顺序，
     * 因此建库阶段允许分组结果回写到临时特征文件的原始位置。
     */
    void writeBatchAt(size_t begin, size_t count, std::span<const float> features);
    void finishWriting();

    int featureDim() const noexcept
    {
        return feature_dim_;
    }

    std::vector<float> read(size_t index) const;
    std::vector<float> readBatch(size_t begin, size_t count) const;
    std::vector<float> readBatch(const std::vector<size_t> &indices) const;

private:
    void validateRange(size_t begin, size_t count) const;

    std::filesystem::path path_;
    size_t                item_count_{0};
    int                   feature_dim_{0};
    size_t                next_write_index_{0};
    size_t                written_count_{0};
    bool                  writing_finished_{false};
    std::ofstream         output_;
    std::vector<unsigned char> written_;
};

/**
 * @brief Faiss 索引及其可选 GPU 资源的生命周期包。
 *
 * GPU Faiss 索引依赖 ``StandardGpuResources``，因此二者必须一起移动和销毁。
 */
struct FaissIndexBundle
{
    std::shared_ptr<faiss::gpu::StandardGpuResources> gpu_resources; ///< GPU Faiss 资源，可为空。
    std::unique_ptr<faiss::Index>                     index;         ///< 可搜索的 Faiss 索引。
};

/**
 * @brief 判断是否使用 CPU 磁盘 IVF 索引。
 * @param config 检索配置。
 * @return CPU Faiss 且索引存储为 Disk 时返回 true。
 */
bool useCpuDiskIndex(const FaissIndexOptions &config) noexcept;

/**
 * @brief 校验图像/ROI 检索共用配置。
 * @param config 待校验配置。
 * @param owner_name 错误消息中使用的模块名称。
 */
void validateIndexOptions(const FaissIndexOptions &config, const char *owner_name);

/** @brief 将 Faiss 后端枚举序列化为元数据字符串。 */
const char *faissBackendName(FaissBackend backend) noexcept;

/** @brief 将索引存储枚举序列化为元数据字符串。 */
const char *indexStorageName(IndexStorage storage) noexcept;

/** @brief 返回当前配置对应的索引实现标识。 */
const char *indexKindName(const FaissIndexOptions &config) noexcept;

/**
 * @brief 将 CPU Faiss 索引克隆到 GPU。
 * @param cpu_index 待克隆的 CPU 索引指针。
 * @param device_id GPU Faiss 使用的设备编号。
 * @param precision 模型精度 (FP16 时启用 Float16，FP32 时禁用 Float16)。
 * @return 克隆后的 GPU 索引包。
 */
FaissIndexBundle cloneCpuIndexToGpu(const faiss::Index *cpu_index, int device_id,
                                    irt::model::ModelPrecision precision = irt::model::ModelPrecision::FP32);

/**
 * @brief 将 CPU Faiss 索引按配置保留在 CPU 或迁移到 GPU。
 * @param cpu_index 已构建或已加载的 CPU 索引。
 * @param backend 目标 Faiss 后端。
 * @param device_id GPU Faiss 使用的设备编号。
 * @param precision 模型精度 (FP16 时启用 Float16，FP32 时禁用 Float16)。
 * @return 迁移后的索引包。
 */
FaissIndexBundle moveCpuIndexToConfiguredBackend(std::unique_ptr<faiss::Index> cpu_index,
                                                 FaissBackend       backend, int device_id,
                                                 irt::model::ModelPrecision    precision = irt::model::ModelPrecision::FP32);

struct FaissBuildSettings : FaissIndexOptions
{
    size_t model_batch_size;
    int device_id;
    model::ModelPrecision model_precision;
};

template<class Config>
FaissBuildSettings faissBuildSettings(const Config &config)
{
    return {static_cast<const FaissIndexOptions &>(config), config.model_batch_size, config.model_runtime.deviceId(), config.model_precision};
}

util::ManifestEntries payloadIdentity(const std::filesystem::path &index, const FaissIndexOptions &config);

// Writes the CPU artifact with target-compatible training settings, without allocating GPU resources.
std::unique_ptr<faiss::Index> writeConfiguredFaissIndex(size_t vector_count, int feature_dim,
                                           const std::filesystem::path &index_path, const FaissBuildSettings &config,
                                           const LoadFeatureCallback              &load_feature,
                                           const LoadFeatureBatchCallback         &load_feature_batch,
                                           const LoadFeatureIndexedBatchCallback  &load_feature_index_batch,
                                           const ImageSearchBuildProgressCallback &progress_callback);

/**
 * @brief 按配置从磁盘加载 Faiss 索引。
 * @param index_path Faiss 索引路径。
 * @param config 检索配置。
 * @return 可搜索的索引包。
 */
FaissIndexBundle loadConfiguredFaissIndex(const std::filesystem::path &index_path, const FaissBuildSettings &config);

} // namespace irt::search::priv
