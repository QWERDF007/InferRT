#pragma once
#include <inferrt/core/ExecutionContract.hpp>
#include <inferrt/features/FeatureConfig.hpp>
#include <opencv2/core/mat.hpp>

#include <memory>
#include <span>

namespace irt::features {

/** Extract one feature row per image. Calls on the same encoder are serialized. */
class INFERRT_FEATURES_API ImageFeatureEncoder
{
public:
    /// Select a registered global feature without opening weights. Pass a layer name to override.
    static FeatureExtractionConfig configFor(const std::string &model, const std::string &feature = {});

    ImageFeatureEncoder(FeatureExtractionConfig config, const std::filesystem::path &weights_file,
                        bool use_preprocess_input_shape = false);
    ~ImageFeatureEncoder();
    ImageFeatureEncoder(const ImageFeatureEncoder &)            = delete;
    ImageFeatureEncoder &operator=(const ImageFeatureEncoder &) = delete;

    /// Stable identity for reusable image embeddings from single-file models.
    std::string           representation() const;
    int                   featureDim() const noexcept;
    const std::string    &modelName() const noexcept;
    const std::string    &featureName() const noexcept;
    /// Per-image tensor dimensions, excluding the batch axis.
    Shape                 featureShape() const;
    /// Frozen ports and shared weights. Create a separate session for each concurrent execution.
    struct Execution
    {
        std::shared_ptr<IExecutionPlan> plan;
        model::ModelRuntime             runtime;
        PreprocessSpec                  preprocess;
        FeatureNorm                     norm;
    };
    [[nodiscard]] Execution execution() const;
    [[nodiscard]] ExecutionSummary executionSummary() const;
    [[nodiscard]] std::string      explain() const;
    const PreprocessSpec &preprocessSpec() const noexcept;
    int                   inputWidth() const noexcept;
    int                   inputHeight() const noexcept;
    size_t                maxBatchSize() const noexcept;
    /// Borrow U8 views in preprocessSpec().src_color until return. Results own their storage.
    std::vector<float>    extract(const cv::Mat &image);
    /// Split at maxBatchSize(), preserving order. Apply the configured norm to each flattened row.
    std::vector<float>    extractBatch(std::span<const cv::Mat> images);
    /// Row-major [images.size(), *featureShape()] with no additional normalization.
    std::vector<float>    extractTensorBatch(std::span<const cv::Mat> images);
    std::vector<float>    extract(const std::filesystem::path &image);
    std::vector<float>    extractBatch(const std::vector<std::filesystem::path> &images, size_t begin, size_t count);
    std::vector<float>    extractBatch(const std::vector<std::filesystem::path> &images,
                                       const std::vector<size_t>                &indices);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace irt::features
