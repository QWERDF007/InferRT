#pragma once

#include "EngineTypes.hpp"
#include "EngineRuntimePlan.hpp"

#include <cuda_runtime_api.h>
#include <inferrt/engine/BuiltinOperators.hpp>
#include <inferrt/engine/InferenceEngine.hpp>

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace irt::engine::priv {

void executePipelineStage(const std::vector<std::unique_ptr<IOperator>> &operators,
                          const std::vector<PipelinePlan::Node>         &nodes,
                          PipelineStage stage, BatchState &batch, int device_id,
                          cudaStream_t stream, TensorViewMap &tensors, ResultMap &results);

void executeCpuPreprocessRequest(const std::vector<std::unique_ptr<IOperator>> &operators,
                                 const std::vector<PipelinePlan::Node>         &nodes,
                                 BatchState &batch, int request_index, int device_id,
                                 TensorViewMap &tensors);

void dispatchGpuBatch(Slot &slot, const BatchPtr &batch, const PipelinePlan &pipeline);

void executeHostBatch(Slot &slot, const BatchPtr &batch, const PipelinePlan &pipeline);

[[nodiscard]] TensorViewMap buildPostprocessTensorViews(const BatchPtr &batch, const PipelinePlan &pipeline);

void processPostprocessRequest(
    const std::vector<std::unique_ptr<IOperator>>                                 &operators,
    const BatchPtr                                                                &batch,
    const PipelinePlan                                                            &pipeline,
    TensorViewMap                                                                 &tensors,
    int                                                                            batch_index,
    const std::function<void(const RequestPtr &, InferenceResult)>                &on_success,
    const std::function<void(const RequestPtr &, std::exception_ptr, FailureKind)> &on_failure);

void processPostprocessBatch(const std::vector<std::unique_ptr<IOperator>>                                 &operators,
                             const BatchPtr                                                                &batch,
                             const PipelinePlan                                                            &pipeline,
                             const std::function<void(const RequestPtr &, InferenceResult)>                &on_success,
                             const std::function<void(const RequestPtr &, std::exception_ptr, FailureKind)> &on_failure);

} // namespace irt::engine::priv
