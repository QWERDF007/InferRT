#include "ModelRuntimePlan.hpp"

#include <inferrt/core/Exception.hpp>
#include <inferrt/engine/Pipeline.hpp>
#include <inferrt/model/BackendRuntime.hpp>
#include <inferrt/model/IModelConfig.hpp>
#if INFERRT_BUILD_TENSORRT
#    include <inferrt/model/IModel.h>
#endif
#include <inferrt/model/ModelRuntime.hpp>

#include <algorithm>
#include <filesystem>

#include <atomic>

namespace irt::engine::priv {
namespace {

std::atomic<EngineRuntimePlanFactory> g_factory_override{nullptr};

irt::Shape pipelineInputShape(const EngineConfig &config, const irt::TensorDesc &desc)
{
    if (desc.shape.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Pipeline model input descriptor shape must not be empty");
    }
    if ((desc.layout == irt::TensorLayout::NCHW || desc.layout == irt::TensorLayout::NHWC) && desc.shape.rank() == 4)
    {
        auto shape = desc.shape;
        shape[0]   = config.max_batch_size;
        return shape;
    }
    std::vector<int64_t> dims;
    dims.reserve(desc.shape.rank() + 1U);
    dims.push_back(config.max_batch_size);
    dims.insert(dims.end(), desc.shape.dims.begin(), desc.shape.dims.end());
    return irt::Shape{std::move(dims)};
}

irt::model::IModelConfig makeBackendConfig(const EngineConfig &config, const int device_id,
                                           const PipelinePlan *pipeline)
{
    irt::model::IModelConfig backend_config;
    if (pipeline != nullptr && !pipeline->modelInputs().empty())
    {
        std::vector<irt::Shape>       input_shapes;
        std::vector<std::string>      input_names;
        input_shapes.reserve(pipeline->modelInputs().size());
        input_names.reserve(pipeline->modelInputs().size());
        for (const auto &binding : pipeline->modelInputs())
        {
            const auto tensor_it = pipeline->tensors().find(binding.tensor_name);
            if (tensor_it == pipeline->tensors().end())
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                     "Pipeline model input tensor is not declared: %s", binding.tensor_name.c_str());
            }
            input_shapes.push_back(pipelineInputShape(config, tensor_it->second));
            input_names.push_back(binding.engine_tensor_name.empty() ? "input" : binding.engine_tensor_name);
        }
        backend_config.setInputTensorNames(std::move(input_names));
        backend_config.setInputShapes(std::move(input_shapes));
    }
    else
    {
        const auto &preprocess = config.preprocessSpec();
        backend_config.setInputShape(
            irt::Shape{config.max_batch_size, preprocess.input_channels, preprocess.input_height,
                       preprocess.input_width});
    }
    const auto effective_runtime = config.runtime.isCpu()
        ? config.runtime
        : irt::model::ModelRuntime{config.runtime.backend(), irt::model::ModelRuntime::Device::GPU, device_id};
    backend_config.setRuntime(effective_runtime);
    if (config.min_batch_size != config.max_batch_size)
    {
        backend_config.setDynamicBatchRange(config.min_batch_size, config.opt_batch_size, config.max_batch_size);
    }
    backend_config.setFeatureOnly(config.feature_only);
    if (!config.output_tensor_names.empty())
    {
        backend_config.setOutputTensorNames(config.output_tensor_names);
    }
    if (!config.feature_tensor_names.empty())
    {
        backend_config.setFeatureTensorNames(config.feature_tensor_names);
    }
    return backend_config;
}

const char *backendDisplayName(const irt::model::ModelRuntime::Backend backend) noexcept
{
    switch (backend)
    {
    case irt::model::ModelRuntime::Backend::TensorRT:
        return "TensorRT";
    case irt::model::ModelRuntime::Backend::ONNXRuntime:
        return "ONNX Runtime";
    case irt::model::ModelRuntime::Backend::OpenVINO:
        return "OpenVINO";
    }
    return "unknown";
}

void validateSupportedDataTypes(const std::vector<irt::TensorInfo> &infos, const char *kind)
{
    for (const auto &info : infos)
    {
        if (irt::dataTypeSize(info.desc.data_type) == 0)
        {
            throw irt::Exception(irt::Status::ERROR_NOT_IMPLEMENTED,
                                 "Engine %s tensor %s has unsupported data type", kind, info.name.c_str());
        }
    }
}

} // namespace

void validateRuntimePlanContract(const irt::IExecutionPlan &plan, const EngineConfig &config, const PlanSource source)
{
    const char *backend_label = source == PlanSource::Injected ? "injected" : backendDisplayName(config.runtime.backend());
    const auto inputs = plan.inputs();
    const auto outputs = plan.outputs();
    if (inputs.empty() || outputs.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "%s runtime must expose at least one input and one output", backend_label);
    }
    validateSupportedDataTypes(inputs, "input");
    validateSupportedDataTypes(outputs, "output");

    const int fixed_batch = plan.capabilities().fixed_batch_size;
    if (source == PlanSource::Loaded && fixed_batch > 0
        && (config.max_batch_size != fixed_batch
            || (config.static_batch_policy == StaticBatchPolicy::Reject && config.min_batch_size != fixed_batch)))
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Configured batch range [%d, %d] does not match static %s engine batch %d",
                             config.min_batch_size, config.max_batch_size, backend_label, fixed_batch);
    }
    for (const auto &name : config.output_tensor_names)
    {
        if (std::none_of(outputs.begin(), outputs.end(), [&name](const irt::TensorInfo &info)
                         { return info.name == name; }))
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Configured output tensor does not exist in %s runtime: %s", backend_label,
                                 name.c_str());
        }
    }
}

std::shared_ptr<irt::IExecutionPlan> CreateEngineRuntimePlan(const EngineConfig &config, const int device_id,
                                                             const PipelinePlan *pipeline)
{
    if (const auto factory = g_factory_override.load(std::memory_order_acquire))
    {
        auto plan = factory(config, device_id, pipeline);
        if (!plan)
        {
            throw irt::Exception(irt::Status::ERROR_INTERNAL, "Engine runtime-plan factory returned nullptr");
        }
        return plan;
    }
    std::shared_ptr<irt::IExecutionPlan> plan;
#if INFERRT_BUILD_TENSORRT
    if (irt::model::isModelWeightsFile(config.engine_file))
    {
        auto model = irt::model::CreateModel(config.model_name,
            std::make_unique<irt::model::IModelConfig>(makeBackendConfig(config, device_id, pipeline)));
        if (!model) throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unknown model: %s", config.model_name.c_str());
        model->buildOrLoad(config.engine_file.string());
        plan = std::move(model);
    }
    else
#endif
    {
        plan = std::make_shared<ModelRuntimePlan>(config, device_id, pipeline);
    }
    validateRuntimePlanContract(*plan, config, PlanSource::Loaded);
    return plan;
}

void SetEngineRuntimePlanFactoryOverride(const EngineRuntimePlanFactory factory) noexcept
{
    g_factory_override.store(factory, std::memory_order_release);
}

ModelRuntimePlan::ModelRuntimePlan(const EngineConfig &config, const int device_id,
                                   const PipelinePlan *pipeline)
{
    const auto  backend_kind  = config.runtime.backend();
    const char *backend_label = backendDisplayName(backend_kind);
    auto        backend       = irt::model::CreateBackendRuntime(backend_kind);
    if (!backend)
    {
        throw irt::Exception(irt::Status::ERROR_INTERNAL, "Failed to create %s backend runtime", backend_label);
    }

    const auto backend_config = makeBackendConfig(config, device_id, pipeline);
    backend->load(config.engine_file.string(), backend_config, config.model_name);
    inputs_  = backend->inputs();
    outputs_ = backend->outputs();
    capabilities_ = backend->capabilities();
    capabilities_.supports_feature_outputs = config.feature_only || !config.feature_tensor_names.empty();
    backend_ = std::move(backend);
}

ModelRuntimePlan::~ModelRuntimePlan() = default;

std::unique_ptr<irt::ITensorRuntimeSession> ModelRuntimePlan::createSession() const
{
    return backend_->createSession();
}

void ModelRuntimePlan::executeSession(irt::ITensorRuntimeSession &session,
                                      const std::span<const irt::BufferView> buffers,
                                      const irt::ExecuteOptions options) const
{
    backend_->executeSession(session, buffers, options);
}

std::vector<irt::TensorInfo> ModelRuntimePlan::inputs() const
{
    return inputs_;
}

std::vector<irt::TensorInfo> ModelRuntimePlan::outputs() const
{
    return outputs_;
}

irt::ExecutionCapabilities ModelRuntimePlan::capabilities() const noexcept
{
    return capabilities_;
}

} // namespace irt::engine::priv
