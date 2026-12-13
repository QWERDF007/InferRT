#pragma once

#include <inferrt/model/ModelFactory.hpp>
#include <NvInferVersion.h>

namespace irt::model::priv {

inline const char *policyName(PrecisionPolicy policy) noexcept
{
    switch (policy)
    {
    case PrecisionPolicy::Float32NoTF32: return "FLOAT32_NO_TF32";
    case PrecisionPolicy::AllowFloat16: return "ALLOW_FLOAT16";
    case PrecisionPolicy::GraphTypes: return "GRAPH_TYPES";
    case PrecisionPolicy::InferenceHint: return "INFERENCE_HINT";
    }
    return "unknown";
}

inline PrecisionPolicy buildPrecisionPolicy(const IModelConfig &config, bool external_graph)
{
    switch (config.runtime().backend())
    {
    case ModelRuntime::Backend::TensorRT:
#if NV_TENSORRT_MAJOR < 11
        if (config.precision() == ModelPrecision::FP16)
            return PrecisionPolicy::AllowFloat16;
#endif
        return external_graph ? PrecisionPolicy::GraphTypes : PrecisionPolicy::Float32NoTF32;
    case ModelRuntime::Backend::ONNXRuntime:
        return PrecisionPolicy::GraphTypes;
    case ModelRuntime::Backend::OpenVINO:
        return PrecisionPolicy::InferenceHint;
    }
    throw Exception(Status::ERROR_INVALID_ARGUMENT, "Unknown model backend");
}

} // namespace irt::model::priv
