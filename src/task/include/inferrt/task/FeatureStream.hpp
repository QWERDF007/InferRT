#pragma once

#include <inferrt/core/HostTensor.hpp>
#include <inferrt/engine/ImageStream.hpp>
#include <inferrt/features/ImageFeatureEncoder.hpp>
#include <inferrt/task/Export.h>

namespace irt {

enum class FeatureOutput { Vector, Raw };

/// Include this header and link InferRT::task. CUDA preprocessing requires max_source_size in pixels.
INFERRT_TASK_API engine::ImageStream<HostTensor> openStream(const features::ImageFeatureEncoder &encoder,
                                                            engine::ImageStreamOptions options = {},
                                                            FeatureOutput output = FeatureOutput::Vector,
                                                            cv::Size max_source_size = {});

namespace engine {
using irt::FeatureOutput;
using irt::openStream;
} // namespace engine

} // namespace irt
