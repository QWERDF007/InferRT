#include "priv/ImageFeatureExtractor.hpp"

#include <CudaDeviceScope.hpp>
#include <inferrt/util/FileManifest.hpp>
#include <inferrt/features/ImageFeatureEncoder.hpp>
#if INFERRT_BUILD_TENSORRT
#    include <inferrt/model/ModelFactory.hpp>
#endif

#include <algorithm>
#include <mutex>
#include <optional>

namespace irt::features {
using irt::model::internal::CudaDeviceScope;

FeatureExtractionConfig ImageFeatureEncoder::configFor(const std::string &model, const std::string &feature)
{
    FeatureExtractionConfig config;
#if INFERRT_BUILD_TENSORRT
    const auto info = model::describeModel(model);
    config.model_name   = info.key;
    config.feature_name = feature;
    if (!feature.empty())
        return config;

    for (const auto *name : {"x_norm_clstoken", "avgpool", "cls"})
    {
        if (std::find(info.features.begin(), info.features.end(), name) != info.features.end())
        {
            config.feature_name = name;
            return config;
        }
    }
    throw Exception(Status::ERROR_INVALID_ARGUMENT, "Specify a feature for model '%s' (no default embedding)",
                    info.key.c_str());
#else
    if (model.empty() || feature.empty())
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "External graphs require a model identity and an output name");
    config.model_name   = model;
    config.feature_name = feature;
    return config;
#endif
}

class ImageFeatureEncoder::Impl
{
public:
    Impl(FeatureExtractionConfig config, const std::filesystem::path &weights, bool use_input_shape)
        : device(config.model_runtime.isGpu() || config.preprocess_backend == PreprocessBackend::CUDA
                     ? config.model_runtime.deviceId()
                     : -1)
        , norm(config.norm)
    {
        CudaDeviceScope scope(device);
        const auto digest             = util::fileChecksum(weights);
        const auto precision          = config.model_precision;
        const auto preprocess_backend = config.preprocess_backend;
        extractor.emplace(std::move(config), weights, use_input_shape);
        if (digest != util::fileChecksum(weights))
            throw Exception(Status::INVALID_OPERATION, "Weights changed during encoder construction");
        auto append = [&](std::string_view part) {
            signature += std::to_string(part.size()) + ":";
            signature.append(part);
        };
        append(digest);
        append(extractor->modelName());
        append(extractor->featureName());
        append(model::modelPrecisionName(precision));
        append(extractor->runtime().toString());
        append(preprocessSemanticFingerprint(extractor->preprocessSpec()));
        append(featureNormName(norm));

#if INFERRT_BUILD_TENSORRT
        const bool is_native_weights = model::isModelWeightsFile(weights);
#else
        const bool is_native_weights = false;
#endif
        const auto plan        = extractor->executionPlan();
        const auto input_ports = plan->inputs();
        summary.model_name     = extractor->modelName();
        summary.runtime        = extractor->runtime().toString();
        summary.device         = model::modelRuntimeDeviceString(extractor->runtime());
        summary.requested_precision = model::modelPrecisionName(precision);
        summary.verified_precision =
            model::resolveVerifiedComputePrecision(extractor->runtime().backend(), is_native_weights, precision);
        summary.preprocess_backend = preprocessBackendName(preprocess_backend);
        summary.input_memory =
            (!input_ports.empty() && input_ports.front().desc.memory_kind == MemoryKind::DEVICE) ? "device" : "host";
        summary.input_width     = extractor->inputWidth();
        summary.input_height    = extractor->inputHeight();
        summary.max_batch       = checkedSizeToInt(extractor->maxBatchSize(), "Feature encoder max batch");
        summary.cache_identity  = digest.substr(0, 12);
        summary.workspace_bytes = plan->capabilities().session_device_memory_bytes;
    }

    ~Impl()
    {
        CudaDeviceScope scope(device, CudaDeviceScope::Cleanup{});
        extractor.reset();
    }

    std::vector<float> batch(auto &&...args)
    {
        std::lock_guard lock(mutex);
        CudaDeviceScope scope(device);
        return extractor->extractBatch(std::forward<decltype(args)>(args)...);
    }

    std::string                                signature;
    ExecutionSummary                           summary;
    const int                                  device;
    const FeatureNorm                          norm;
    std::mutex                                 mutex;
    std::optional<priv::ImageFeatureExtractor> extractor;
};

ImageFeatureEncoder::ImageFeatureEncoder(FeatureExtractionConfig config, const std::filesystem::path &weights_file,
                                         bool use_preprocess_input_shape)
    : impl_(std::make_unique<Impl>(std::move(config), weights_file, use_preprocess_input_shape))
{
}

ImageFeatureEncoder::~ImageFeatureEncoder() = default;

std::string ImageFeatureEncoder::representation() const
{
    return impl_->signature;
}

ImageFeatureEncoder::Execution ImageFeatureEncoder::execution() const
{
    const auto &extractor = *impl_->extractor;
    return {extractor.executionPlan(), extractor.runtime(), extractor.preprocessSpec(), impl_->norm};
}

ExecutionSummary ImageFeatureEncoder::executionSummary() const
{
    return impl_->summary;
}

std::string ImageFeatureEncoder::explain() const
{
    return formatExecutionSummary(impl_->summary, featureName(), {}, "repr");
}

int ImageFeatureEncoder::featureDim() const noexcept
{
    return impl_->extractor->featureDim();
}

const std::string &ImageFeatureEncoder::modelName() const noexcept
{
    return impl_->extractor->modelName();
}

const std::string &ImageFeatureEncoder::featureName() const noexcept
{
    return impl_->extractor->featureName();
}

Shape ImageFeatureEncoder::featureShape() const
{
    auto shape = impl_->extractor->featureTensorShape();
    shape.dims.erase(shape.dims.begin());
    return shape;
}

std::vector<float> ImageFeatureEncoder::extract(const cv::Mat &image)
{
    return extractBatch(std::span(&image, 1));
}

std::vector<float> ImageFeatureEncoder::extractBatch(std::span<const cv::Mat> images)
{
    return impl_->batch(images, impl_->norm);
}

std::vector<float> ImageFeatureEncoder::extractTensorBatch(std::span<const cv::Mat> images)
{
    return impl_->batch(images, FeatureNorm::None);
}

const PreprocessSpec &ImageFeatureEncoder::preprocessSpec() const noexcept
{
    return impl_->extractor->preprocessSpec();
}

int ImageFeatureEncoder::inputWidth() const noexcept
{
    return impl_->extractor->inputWidth();
}

int ImageFeatureEncoder::inputHeight() const noexcept
{
    return impl_->extractor->inputHeight();
}

size_t ImageFeatureEncoder::maxBatchSize() const noexcept
{
    return impl_->extractor->maxBatchSize();
}

std::vector<float> ImageFeatureEncoder::extract(const std::filesystem::path &image)
{
    return impl_->batch(std::vector<std::filesystem::path>{image}, 0, 1);
}

std::vector<float> ImageFeatureEncoder::extractBatch(const std::vector<std::filesystem::path> &images, size_t begin,
                                                     size_t count)
{
    return impl_->batch(images, begin, count);
}

std::vector<float> ImageFeatureEncoder::extractBatch(const std::vector<std::filesystem::path> &images,
                                                     const std::vector<size_t>                &indices)
{
    return impl_->batch(images, indices);
}

} // namespace irt::features
