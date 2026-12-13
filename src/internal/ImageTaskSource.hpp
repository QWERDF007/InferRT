#pragma once

#include <inferrt/core/ExecutionContract.hpp>
#include <inferrt/model/Classifier.hpp>
#include <inferrt/model/InstanceSegmenter.hpp>
#include <inferrt/model/ModelRuntime.hpp>

namespace irt::model::internal {
// Only the immutable model contract crosses the model/engine boundary.
struct ImageTaskSource
{
    std::shared_ptr<IExecutionPlan> plan;
    ModelRuntime                    runtime;
    PreprocessSpec                  preprocess;

    static INFERRT_MODEL_API ImageTaskSource from(const Classifier &, std::vector<std::string> &labels);
    static INFERRT_MODEL_API ImageTaskSource from(const Detector &, DetectionOptions &options);
    static INFERRT_MODEL_API ImageTaskSource from(const InstanceSegmenter &, DetectionOptions &options,
                                                  float &threshold);
};
} // namespace irt::model::internal
