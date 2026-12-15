#pragma once

#include <inferrt/model/Detector.hpp>

namespace irt {
namespace model::internal {
struct ImageTaskSource;
}

struct Instance : Detection
{
    cv::Mat mask; // Owned CV_8UC1 in input image coordinates, 0 or 255.
};

using Instances = std::vector<Instance>;

struct InstanceSegmenterConfig
{
    std::string      runtime{irt::model::defaultImageRuntime().toString()};
    std::string      model;
    int              max_batch{1};
    DetectionOptions options{.35f, .5f, 20};
    float            mask_threshold{};
    std::optional<model::ModelPrecision> precision{};
    bool strict_precision{false};
};

// Threshold on interpolated mask logits. The default zero corresponds to probability 0.5.
INFERRT_MODEL_API std::vector<Instances> decodeInstances(std::span<const DetectionTensor> outputs,
                                                         std::span<const cv::Size>        image_sizes,
                                                         const DetectionOptions          &options
                                                         = InstanceSegmenterConfig{}.options,
                                                         float mask_threshold = 0);

class INFERRT_MODEL_API InstanceSegmenter
{
public:
    static InstanceSegmenter load(const std::string &path, InstanceSegmenterConfig config = {});
    ~InstanceSegmenter();
    InstanceSegmenter(InstanceSegmenter &&) noexcept;
    InstanceSegmenter     &operator=(InstanceSegmenter &&) noexcept;
    Instances              segment(const cv::Mat &image, std::optional<float> min_score = {});
    std::vector<Instances> segmentBatch(std::span<const cv::Mat> images, std::optional<float> min_score = {});
    cv::Size               inputSize() const;
    [[nodiscard]] ExecutionSummary executionSummary() const;
    [[nodiscard]] std::string      explain() const;

private:
    friend struct model::internal::ImageTaskSource;
    struct Impl;
    explicit InstanceSegmenter(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};
} // namespace irt
