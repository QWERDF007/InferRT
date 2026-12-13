#pragma once

#include <CudaDeviceScope.hpp>
#if INFERRT_BUILD_TENSORRT
#    include <inferrt/model/IModel.hpp>
#else
#    include <inferrt/model/BackendRuntime.hpp>
#endif

#include <memory>
#include <utility>

namespace irt::model::internal {

// The direct path mutates its context shape. Stream startup must never inspect that context.
struct ImagePlan final : IExecutionPlan
{
#if INFERRT_BUILD_TENSORRT
    using Program = IModel;
#else
    using Program = IBackendRuntime;
#endif
    ImagePlan(std::unique_ptr<Program> instance, int device)
        : model(std::move(instance))
        , device_id(device)
        , input_ports(model->inputs())
        , output_ports(model->outputs())
        , caps(model->capabilities())
    {
    }

    ~ImagePlan() override
    {
        CudaDeviceScope scope(device_id, CudaDeviceScope::Cleanup{});
        model.reset();
    }

    std::vector<TensorInfo> inputs() const override
    {
        return input_ports;
    }

    std::vector<TensorInfo> outputs() const override
    {
        return output_ports;
    }

    ExecutionCapabilities capabilities() const override
    {
        return caps;
    }

    std::unique_ptr<ITensorRuntimeSession> createSession() const override
    {
        return model->createSession();
    }

    void executeSession(ITensorRuntimeSession &session, std::span<const BufferView> buffers,
                        ExecuteOptions options) const override
    {
        model->executeSession(session, buffers, options);
    }

    std::unique_ptr<Program>      model;
    int                           device_id;
    const std::vector<TensorInfo> input_ports, output_ports;
    const ExecutionCapabilities   caps;
};
} // namespace irt::model::internal
