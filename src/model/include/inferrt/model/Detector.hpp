#pragma once

#include <inferrt/core/ExecutionContract.hpp>
#include <inferrt/core/PreprocessSpec.hpp>
#include <inferrt/model/Export.h>
#include <inferrt/model/IModelConfig.hpp>
#include <optional>
#include <opencv2/core.hpp>

#include <array>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace irt {
namespace model::internal {
struct ImageTaskSource;
}

struct Detection
{
    cv::Rect2f  box; // Half-open original-image bounds: x, y, width, height.
    float       score{};
    int         class_id{};
    std::string label;
};

struct DetectionTensor
{
    std::string            name;
    Shape                  shape;
    std::span<const float> values; // Host storage, borrowed for this call.
};

struct DetectionOptions
{
    float                    min_score{.25f};
    float                    nms_threshold{.45f};
    int                      max_detections{300};
    std::vector<std::string> labels;
    cv::Size                 input_size{}; // Network width and height for YOLO.
    int                      classes{};    // Zero infers native heads. Flat YOLO defaults to the label count or 80.
    std::array<std::array<float, 6>, 3> anchors{
        {{10, 13, 16, 30, 33, 23}, {30, 61, 62, 45, 59, 119}, {116, 90, 156, 198, 373, 326}}
    };
};

using Detections = std::vector<Detection>;

INFERRT_MODEL_API PreprocessSpec detectionPreprocess(cv::Size input_size, bool rf_detr);
INFERRT_MODEL_API std::vector<std::string> detectionLabels(std::vector<std::string> names, bool uses_coco_ids);

INFERRT_MODEL_API std::vector<Detections> decodeDetections(std::span<const DetectionTensor> outputs,
                                                           std::span<const cv::Size>        image_sizes,
                                                           const DetectionOptions          &options = {});

struct DetectorConfig
{
    std::string      runtime{irt::model::defaultImageRuntime().toString()};
    std::string      model;        // Required for native weights. Graphs and engines carry their output contracts.
    int              max_batch{1}; // Native TensorRT build only. Existing engines retain their own profile.
    DetectionOptions options;
    std::optional<model::ModelPrecision> precision{};
    bool strict_precision{false};
};

// Synchronous detector. Concurrent calls on one instance serialize access to its reusable buffers.
class INFERRT_MODEL_API Detector
{
public:
    static Detector load(const std::string &path, DetectorConfig config = {});
    ~Detector();
    Detector(Detector &&) noexcept;
    Detector               &operator=(Detector &&) noexcept;
    Detections              detect(const cv::Mat &image, std::optional<float> min_score = {});
    std::vector<Detections> detectBatch(std::span<const cv::Mat> images, std::optional<float> min_score = {});
    cv::Size                inputSize() const;
    [[nodiscard]] ExecutionSummary executionSummary() const;
    [[nodiscard]] std::string      explain() const;

private:
    friend struct model::internal::ImageTaskSource;
    struct Impl;
    explicit Detector(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};
} // namespace irt
