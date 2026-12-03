#pragma once

/**
 * @file RoiFeatureEncoder.hpp
 * @brief 按输入顺序返回 ROI 特征矩阵，或按批次交付特征与对应的输入下标。
 */

#include <inferrt/features/RoiFeature.hpp>

#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <vector>

namespace irt::features {

class INFERRT_FEATURES_API RoiFeatureEncoder
{
public:
    RoiFeatureEncoder(const RoiFeatureConfig &config, const std::filesystem::path &weights_file);
    ~RoiFeatureEncoder();

    RoiFeatureEncoder(const RoiFeatureEncoder &) = delete;
    RoiFeatureEncoder &operator=(const RoiFeatureEncoder &) = delete;
    RoiFeatureEncoder(RoiFeatureEncoder &&) noexcept;
    RoiFeatureEncoder &operator=(RoiFeatureEncoder &&) noexcept;

    int featureDim() const;
    RoiFeatureWorkStats workStats() const noexcept;
    size_t maxBatchSize() const noexcept;
    std::vector<float> extract(const RoiFeatureItem &item);
    std::vector<float> extractBatch(const std::vector<RoiFeatureItem> &items, size_t begin, size_t count);
    std::vector<float> extract(const std::vector<RoiFeatureItem> &items);
    std::vector<float> extractAll(const std::vector<RoiFeatureItem> &items,
                                  const std::function<void(size_t, size_t, size_t, size_t)> &progress = {});

    // Completed ROI rows in arbitrary original-index order, at most one crop batch per callback.
    using BatchConsumer = std::function<void(const std::vector<size_t>&, const std::vector<float>&)>;
    void extractTo(const std::vector<RoiFeatureItem>& items, const BatchConsumer& consume,
                   const std::function<void(size_t,size_t,size_t,size_t)>& progress = {});

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace irt::features
