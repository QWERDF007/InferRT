#pragma once

#include "IndexGeneration.hpp"

#include <inferrt/features/RoiFeatureEncoder.hpp>
#include <inferrt/util/FileManifest.hpp>

/**
 * @file RoiSearchImpl.hpp
 * @brief ``RoiSearch::Impl`` PIMPL 声明。
 */

#include <inferrt/search/RoiSearch.hpp>

#include <filesystem>
#include <memory>
#include <mutex>
#include <vector>

namespace faiss {
struct Index;
struct IndexFlat;

namespace gpu {
class StandardGpuResources;
} // namespace gpu
} // namespace faiss

namespace irt::search {


struct RoiSearch::Representation
{
    util::ManifestEntries fields;
    int                   dimension;
    bool                  operator==(const Representation &) const = default;
};

/**
 * @brief ``RoiSearch`` 的私有实现。
 */
class RoiSearch::Impl
{
public:
    explicit Impl(RoiSearchConfig config);
    ~Impl();

    Impl(const Impl &)            = delete;
    Impl &operator=(const Impl &) = delete;

    void buildOrLoad(const std::filesystem::path &weights_file, const std::vector<RoiSearchItem> &gallery_items,
                     const std::filesystem::path &index_file, bool rebuild_index,
                     RoiSearchBuildProgressCallback progress_callback);

    void load(const std::filesystem::path &weights_file, const std::filesystem::path &index_file);

    std::vector<float>           encode(const RoiSearchItem &query);
    std::vector<float>           encodeByRoiId(int64_t roi_id) const;
    std::vector<RoiSearchResult> searchVector(const float *query, int top_k) const;

    std::shared_ptr<const Representation> representation() const
    {
        return representation_;
    }

    bool                         isReady() const noexcept;
    const RoiSearchConfig       &config() const noexcept;
    const std::filesystem::path &indexPath() const noexcept;
    std::vector<int64_t>         galleryIds() const;
    ExactFeatures                copyExactFeatures() const;
    int                          featureDim() const noexcept;

    features::RoiFeatureWorkStats featureWorkStats() const noexcept;

private:
    mutable std::mutex      gpu_search_mutex_;
    mutable std::mutex      encoder_mutex_;
    void                    loadGeneration(const std::filesystem::path &weights, const std::filesystem::path &index,
                                           std::shared_ptr<internal::IndexGeneration> generation, const util::ManifestMap &manifest);
    void                    ensureExtractor();
    const faiss::IndexFlat *getHostFlatIndex() const noexcept;

    std::shared_ptr<internal::IndexGeneration> generation_;
    std::shared_ptr<const Representation>       representation_;
    std::string                                 checksum_;
    RoiSearchConfig                             config_{}; ///< ROI 检索配置。

    std::filesystem::path weights_file_; ///< 模型文件路径。
    std::filesystem::path index_path_;   ///< Faiss 索引路径。

    std::vector<int64_t> gallery_ids_; ///< 与 Faiss 向量 ID 对应的 ROI ID。

    std::unique_ptr<faiss::IndexFlat>                 host_flat_index_;     ///< GPU 检索时保留精确向量以供按 ID 编码。
    std::shared_ptr<faiss::gpu::StandardGpuResources> faiss_gpu_resources_; ///< GPU Faiss 资源。
    std::unique_ptr<faiss::Index>                     index_;               ///< Faiss 索引。
    std::unique_ptr<irt::features::RoiFeatureEncoder> extractor_;           ///< ROI 特征抽取器。

    int feature_dim_{0}; ///< ROI 特征向量维度。
};

INFERRT_SEARCH_API std::vector<RoiSearchResult> searchRows(const faiss::Index &index, const std::vector<int64_t> &ids,
                                                           const float *query, int top_k);

} // namespace irt::search
