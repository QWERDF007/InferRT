#pragma once

/**
 * @file RoiFeatureEncoder.hpp
 * @brief 按输入顺序返回 ROI 特征矩阵，或按批次交付特征与对应的输入下标。
 */

#include <inferrt/core/ExecutionContract.hpp>
#include <inferrt/features/RoiFeature.hpp>
#include <opencv2/core/mat.hpp>

#include <cstddef>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace irt::features {

/// Half-open pixel bounds. A nonempty polygon takes precedence over the box.
struct RoiRegion
{
    RoiFeatureBox                box;
    std::vector<RoiFeaturePoint> polygon;
};

struct RoiFrame
{
    cv::Mat                image; ///< BGR CV_8UC3, borrowed until extractFrames returns.
    std::vector<RoiRegion> regions;
};

struct RoiFrameFeatures
{
    std::vector<float>            features; ///< Row-major, indices.size() by featureDim().
    std::vector<size_t>           indices;  ///< Original region index for each successful row, in input order.
    std::map<size_t, std::string> errors;   ///< Rejected region indices and reasons.
};

/// One input lane of an actual forward. All indices are zero-based; view 0 is the main crop.
struct RoiViewTrace
{
    size_t frame{}, region{}, view{};
    cv::Rect crop;      ///< Source image, in pixels.
    cv::Rect placement; ///< Resized crop on the model input canvas.
};

/// One synchronous call. Owns features and provenance, never pixels or a model session.
struct RoiEncodingTrace
{
    std::string                            plan;
    std::vector<RoiFrameFeatures>           frames;
    std::vector<std::vector<RoiViewTrace>> batches;
    std::vector<size_t>                    uploaded_frames; ///< Source uploads for CUDA preprocessing only.
};

class INFERRT_FEATURES_API RoiFeatureEncoder
{
public:
    RoiFeatureEncoder(const RoiFeatureConfig &config, const std::filesystem::path &weights_file);
    ~RoiFeatureEncoder();

    RoiFeatureEncoder(const RoiFeatureEncoder &)            = delete;
    RoiFeatureEncoder &operator=(const RoiFeatureEncoder &) = delete;
    RoiFeatureEncoder(RoiFeatureEncoder &&) noexcept;
    RoiFeatureEncoder &operator=(RoiFeatureEncoder &&) noexcept;

    int                           featureDim() const;
    RoiFeatureWorkStats           workStats() const noexcept;
    size_t                        maxBatchSize() const noexcept;
    [[nodiscard]] ExecutionSummary executionSummary() const;
    std::string                   explain() const;
    /// Same extraction as extractFrames, with ordered view-to-batch assignments for this call.
    RoiEncodingTrace              trace(std::span<const RoiFrame> frames);
    /// One result per frame, including empty region lists. Image and runtime failures throw.
    /// Serialize calls on the same encoder, including reads of its cumulative work statistics.
    std::vector<RoiFrameFeatures> extractFrames(std::span<const RoiFrame> frames);
    std::vector<float>            extract(const RoiFeatureItem &item);
    std::vector<float>            extractBatch(const std::vector<RoiFeatureItem> &items, size_t begin, size_t count);
    std::vector<float>            extract(const std::vector<RoiFeatureItem> &items);
    // Optional FNV-1a checksums in item order bind each decoded file to its expected bytes.
    std::vector<float>            extractAll(const std::vector<RoiFeatureItem>                         &items,
                                             const std::function<void(size_t, size_t, size_t, size_t)> &progress = {},
                   std::span<const std::string> image_checksums = {});

    // Completed ROI rows in arbitrary original-index order, at most one crop batch per callback.
    using BatchConsumer = std::function<void(const std::vector<size_t> &, const std::vector<float> &)>;
    void extractTo(const std::vector<RoiFeatureItem> &items, const BatchConsumer &consume,
                   const std::function<void(size_t, size_t, size_t, size_t)> &progress = {},
                   std::span<const std::string> image_checksums = {});

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace irt::features
