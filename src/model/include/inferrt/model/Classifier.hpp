#pragma once

#include <inferrt/core/ExecutionContract.hpp>
#include <inferrt/core/Tensor.hpp>
#include <inferrt/model/Export.h>
#include <inferrt/model/IModelConfig.hpp>
#include <optional>
#include <opencv2/core.hpp>

#include <memory>
#include <span>
#include <string>
#include <vector>

namespace irt {
namespace model::internal {
struct ImageTaskSource;
}

struct Classification
{
    int         class_id{};
    std::string label;
    float       logit{};
    float       score{}; // Softmax over all classes in this image.
};

using Classifications = std::vector<Classification>;

// Single-label classification. Each row of [batch, classes] contains raw logits.
INFERRT_MODEL_API std::vector<Classifications> decodeClassifications(std::span<const float> logits, const Shape &shape,
                                                                     int                          top_k  = 1,
                                                                     std::span<const std::string> labels = {});

struct ClassifierConfig
{
    std::string              runtime{irt::model::defaultImageRuntime().toString()};
    std::string              model;
    int                      max_batch{1};
    cv::Size                 input_size{};
    int                      classes{}; // Zero uses the label count, or 1000 for ImageNet.
    std::vector<std::string> labels;
    std::optional<model::ModelPrecision> precision{};
    bool strict_precision{false};
};

class INFERRT_MODEL_API Classifier
{
public:
    static Classifier load(const std::string &path, ClassifierConfig config = {});
    ~Classifier();
    Classifier(Classifier &&) noexcept;
    Classifier                  &operator=(Classifier &&) noexcept;
    Classifications              classify(const cv::Mat &image, int top_k = 1);
    std::vector<Classifications> classifyBatch(std::span<const cv::Mat> images, int top_k = 1);
    cv::Size                     inputSize() const;
    [[nodiscard]] ExecutionSummary executionSummary() const;
    [[nodiscard]] std::string      explain() const;

private:
    friend struct model::internal::ImageTaskSource;
    struct Impl;
    explicit Classifier(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};
} // namespace irt
