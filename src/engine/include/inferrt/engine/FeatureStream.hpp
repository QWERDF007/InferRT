#pragma once

#include <inferrt/core/HostTensor.hpp>
#include <inferrt/engine/ImageStream.hpp>
#include <inferrt/features/ImageFeatureEncoder.hpp>

namespace irt::engine {

enum class FeatureOutput { Vector, Raw };

/// Include this adapter and link both engine and features. CUDA needs a bound in source pixels.
inline ImageStream<HostTensor> openStream(const features::ImageFeatureEncoder &encoder, ImageStreamOptions options = {},
                                          FeatureOutput output = FeatureOutput::Vector, cv::Size max_source_size = {})
{
    auto  src  = encoder.execution();
    auto &spec = src.preprocess;
    if (spec.src_color != ColorFormat::BGR)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Feature streams expect BGR input");
    if (options.batch_size <= 0 || static_cast<size_t>(options.batch_size) > encoder.maxBatchSize())
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Stream batch_size exceeds the encoder batch range");
    if (max_source_size != cv::Size{})
    {
        const bool exceeds = spec.max_source_width && (max_source_size.width > spec.max_source_width
                                                      || max_source_size.height > spec.max_source_height);
        if (max_source_size.empty() || exceeds)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid max_source_size for feature stream");
        spec.max_source_width  = max_source_size.width;
        spec.max_source_height = max_source_size.height;
    }
    if (spec.backend == PreprocessBackend::CUDA && !spec.source_width && !spec.max_source_width)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "CUDA feature streams require max_source_size (width, height)");

    const auto shape        = encoder.featureShape();
    const auto result_shape = output == FeatureOutput::Raw ? shape : Shape{encoder.featureDim()};
    const auto norm         = output == FeatureOutput::Raw ? features::FeatureNorm::None : src.norm;
    return detail::ImageStreamFactory::start<HostTensor>(
        std::move(src), options,
        [name = encoder.featureName(), shape, result_shape, norm](const InferenceResult &raw, cv::Size)
        {
            const auto data = raw.outputs.find(name);
            const auto desc = raw.float_descriptors.find(name);
            if (data == raw.outputs.end() || desc == raw.float_descriptors.end() || desc->second.shape != shape)
                throw Exception(Status::INVALID_OPERATION, "Unexpected feature tensor for %s", name.c_str());
            auto result = HostTensor::fromVector(result_shape, data->second);
            auto values = result.asMutableSpan<float>();
            features::normalizeFeature(values.data(), values.size(), norm);
            return result;
        });
}

} // namespace irt::engine
