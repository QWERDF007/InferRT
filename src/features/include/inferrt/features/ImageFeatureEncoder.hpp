#pragma once
#include <inferrt/features/FeatureConfig.hpp>
#include <memory>

namespace irt::features {

/** Extract one normalized feature row per image, without building an index. */
class INFERRT_FEATURES_API ImageFeatureEncoder
{
public:
    ImageFeatureEncoder(FeatureExtractionConfig config, const std::filesystem::path &weights_file,
                        bool use_preprocess_input_shape = false);
    ~ImageFeatureEncoder();
    ImageFeatureEncoder(const ImageFeatureEncoder &) = delete;
    ImageFeatureEncoder &operator=(const ImageFeatureEncoder &) = delete;

    int featureDim() const noexcept;
    const PreprocessSpec &preprocessSpec() const noexcept;
    int inputWidth() const noexcept;
    int inputHeight() const noexcept;
    size_t maxBatchSize() const noexcept;
    std::vector<float> extract(const std::filesystem::path &image);
    std::vector<float> extractBatch(const std::vector<std::filesystem::path> &images, size_t begin, size_t count);
    std::vector<float> extractBatch(const std::vector<std::filesystem::path> &images, const std::vector<size_t> &indices);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace irt::features
