#include <inferrt/features/ImageFeatureEncoder.hpp>
#include "priv/ImageFeatureExtractor.hpp"

namespace irt::features {

class ImageFeatureEncoder::Impl : public priv::ImageFeatureExtractor
{
public:
    using ImageFeatureExtractor::ImageFeatureExtractor;
};

ImageFeatureEncoder::ImageFeatureEncoder(FeatureExtractionConfig config, const std::filesystem::path &weights_file,
                                         bool use_preprocess_input_shape)
    : impl_(std::make_unique<Impl>(std::move(config), weights_file, use_preprocess_input_shape)) {}
ImageFeatureEncoder::~ImageFeatureEncoder() = default;
int ImageFeatureEncoder::featureDim() const noexcept { return impl_->featureDim(); }
const PreprocessSpec &ImageFeatureEncoder::preprocessSpec() const noexcept { return impl_->preprocessSpec(); }
int ImageFeatureEncoder::inputWidth() const noexcept { return impl_->inputWidth(); }
int ImageFeatureEncoder::inputHeight() const noexcept { return impl_->inputHeight(); }
size_t ImageFeatureEncoder::maxBatchSize() const noexcept { return impl_->maxBatchSize(); }
std::vector<float> ImageFeatureEncoder::extract(const std::filesystem::path &image) { return impl_->extract(image); }
std::vector<float> ImageFeatureEncoder::extractBatch(const std::vector<std::filesystem::path> &images, size_t begin, size_t count)
{
    return impl_->extractBatch(images, begin, count);
}
std::vector<float> ImageFeatureEncoder::extractBatch(const std::vector<std::filesystem::path> &images, const std::vector<size_t> &indices)
{
    return impl_->extractBatch(images, indices);
}

} // namespace irt::features
