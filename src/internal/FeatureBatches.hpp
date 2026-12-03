#pragma once
#include <inferrt/features/RoiFeature.hpp>
#include <algorithm>
#include <cmath>
#include <functional>

namespace irt::internal {
/** Validate the finite, positively ordered coordinates shared by ROI modules. */
inline void validateRoi(const features::RoiFeatureBox &roi)
{
    if (!(std::isfinite(roi.x1) && std::isfinite(roi.y1) && std::isfinite(roi.x2) && std::isfinite(roi.y2)
          && roi.x2 > roi.x1 && roi.y2 > roi.y1))
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "ROI must be finite and satisfy x2 > x1, y2 > y1");
    }
}

/**
 * @brief 一次特征批处理完成后的进度信息。
 */
struct FeatureBatchProgress
{
    size_t batch_index{0};
    size_t batch_begin{0};
    size_t batch_count{0};
    size_t processed_count{0};
    size_t total_count{0};
};

using FeatureBatchLoader   = std::function<std::vector<float>(size_t, size_t)>;
using FeatureBatchConsumer = std::function<void(size_t, size_t, const std::vector<float> &)>;
using FeatureBatchProgressCallback = std::function<void(const FeatureBatchProgress &)>;

/**
 * @brief 按统一批量策略提取并消费一组特征。
 *
 * 该函数只负责批边界、结果尺寸校验和进度推进；图像、ROI 和聚类的特征后处理由 loader 负责。
 */
inline void processFeatureBatches(size_t item_count, size_t batch_size, int feature_dim,
                           const FeatureBatchLoader &loader, const FeatureBatchConsumer &consumer,
                           const FeatureBatchProgressCallback &progress_callback = {})
{
    if (batch_size == 0 || feature_dim <= 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Feature batch configuration is invalid");
    }

    size_t batch_index{0};
    for (size_t begin = 0; begin < item_count; begin += batch_size, ++batch_index)
    {
        const size_t count    = std::min(batch_size, item_count - begin);
        const auto   features = loader(begin, count);
        const auto expected_elements = irt::checkedSizeMul(count, static_cast<size_t>(feature_dim),
                                                           "Feature batch elements");
        if (features.size() != expected_elements)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Feature batch size mismatch");
        }

        if (consumer)
        {
            consumer(begin, count, features);
        }
        if (progress_callback)
        {
            progress_callback(FeatureBatchProgress{batch_index, begin, count, begin + count, item_count});
        }
    }
}


} // namespace irt::internal
