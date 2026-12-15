#include "EngineExecution.hpp"

#include <inferrt/core/Exception.hpp>

#include <algorithm>
#include <chrono>
#include <cstring>

namespace irt::engine::priv {

void executePipelineStage(const Slot &slot, const std::vector<PipelinePlan::Node> &nodes, const PipelineStage stage,
                          BatchState &batch, const int device_id, const StreamHandle stream, TensorViewMap &tensors,
                          ResultMap &results)
{
    for (size_t node_index = 0; node_index < nodes.size(); ++node_index)
    {
        if (nodes[node_index].contract.stage != stage)
        {
            continue;
        }
        for (int request_index = 0; request_index < batch.actual_batch; ++request_index)
        {
            const auto &request = batch.requests[static_cast<size_t>(request_index)];
            if (request->has_external_inputs && stage < PipelineStage::CUDA_POSTPROCESS)
                continue;
            auto           &operator_instance = slot.operators[node_index];
            auto           *runtime_shapes    = static_cast<size_t>(request_index) < batch.request_tensor_shapes.size()
                                                  ? &batch.request_tensor_shapes[static_cast<size_t>(request_index)]
                                                  : nullptr;
            OperatorContext context{device_id,
                                    batch.actual_batch,
                                    request_index,
                                    stream,
                                    request->has_external_inputs ? nullptr : &request->image,
                                    tensors,
                                    results,
                                    &request->extra_inputs,
                                    operator_instance->scratchData(),
                                    operator_instance->scratchBytes(),
                                    runtime_shapes,
                                    &request->typed_inputs,
                                    nullptr};
            context.device_scratch       = slot.node_scratch[node_index];
            context.device_scratch_bytes = nodes[node_index].config.device_scratch_bytes;
            operator_instance->executeWithContract(context, nodes[node_index].contract);
        }
    }
}

void executeCpuPreprocessRequest(const std::vector<std::unique_ptr<IOperator>> &operators,
                                 const std::vector<PipelinePlan::Node>         &nodes,
                                 BatchState &batch, const int request_index, const int device_id,
                                 TensorViewMap &tensors)
{
    const auto &request        = batch.requests[static_cast<size_t>(request_index)];
    if (request->has_external_inputs) return;
    auto       *runtime_shapes = static_cast<size_t>(request_index) < batch.request_tensor_shapes.size()
                                   ? &batch.request_tensor_shapes[static_cast<size_t>(request_index)]
                                   : nullptr;
    ResultMap   ignored;
    for (size_t node_index = 0; node_index < nodes.size(); ++node_index)
    {
        if (nodes[node_index].contract.stage != PipelineStage::CPU_PREPROCESS)
        {
            continue;
        }
        auto           &operator_instance = operators[node_index];
        OperatorContext context{device_id,
                                batch.actual_batch,
                                request_index,
                                nullptr,
                                &request->image,
                                tensors,
                                ignored,
                                &request->extra_inputs,
                                operator_instance->scratchData(),
                                operator_instance->scratchBytes(),
                                runtime_shapes,
                                &request->typed_inputs,
                                nullptr};
        operator_instance->executeWithContract(context, nodes[node_index].contract);
    }
}

void dispatchGpuBatch(Slot &slot, const BatchPtr &batch, const PipelinePlan &pipeline)
{
#if !INFERRT_ENABLE_CUDA
    (void)slot;
    (void)batch;
    (void)pipeline;
    throw irt::Exception(irt::Status::ERROR_NOT_IMPLEMENTED, "GPU batch execution is unavailable in a CPU-only build");
#else
    if (batch->actual_batch > 0 && batch->request_tensor_shapes.size() < static_cast<size_t>(batch->actual_batch))
    {
        batch->request_tensor_shapes.resize(static_cast<size_t>(batch->actual_batch));
    }
    TensorViewMap tensors = slot.device_tensors;
    for (const auto &[name, view] : batch->input_ticket->tensors)
    {
        tensors.emplace(name, view);
    }
    ResultMap ignored;
    setEngineCudaDevice(slot.device_id);
    executePipelineStage(slot, pipeline.nodes(), PipelineStage::H2D, *batch, slot.device_id, slot.h2d_stream,
                         tensors, ignored);

    const bool all_external = std::all_of(batch->requests.begin(), batch->requests.end(),
        [](const RequestPtr &request) { return request->has_external_inputs; });
    // Mixed batches may reuse the uploaded image's arena block for model input after preprocessing.
    const auto gather = [&](const std::string &pipeline_name, TensorView &destination, cudaStream_t stream, bool early) {
        for (int i = 0; i < batch->actual_batch; ++i)
        {
            const auto &request = batch->requests[i];
            if (!request->has_external_inputs) continue;
            const auto &input = request->external_inputs.at(pipeline_name);
            const bool early_copy = all_external && input.view.desc.memory_kind == MemoryKind::PINNED_HOST;
            if (early_copy != early) continue;
            if (input.ready)
                checkEngineCuda(cudaStreamWaitEvent(stream, input.ready, 0), "wait external input");
            const auto &view = input.view;
            if (batch->execution_batch == 1 && view.desc.memory_kind == MemoryKind::DEVICE &&
                reinterpret_cast<std::uintptr_t>(view.data) % kDeviceAlignment == 0)
            {
                destination = view;
            }
            else
            {
                const auto kind = view.desc.memory_kind == MemoryKind::DEVICE ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
                auto *dst = destination.dataForRequest(i);
                if (!dst) throw irt::Exception(irt::Status::ERROR_INTERNAL, "External input exceeds slot capacity: %s", pipeline_name.c_str());
                checkEngineCuda(cudaMemcpyAsync(dst, view.data,
                    view.bytes_per_request, kind, stream), "gather external model input");
            }
        }
    };
    if (all_external)
        for (const auto &binding : slot.model_inputs)
            gather(binding.tensor_name, tensors.at(binding.tensor_name), slot.h2d_stream, true);
    checkEngineCuda(cudaEventRecord(slot.h2d_done, slot.h2d_stream), "cudaEventRecord(H2D)");
    checkEngineCuda(cudaStreamWaitEvent(slot.compute_stream, slot.h2d_done, 0), "cudaStreamWaitEvent(H2D)");
    executePipelineStage(slot, pipeline.nodes(), PipelineStage::CUDA_PREPROCESS, *batch, slot.device_id,
                         slot.compute_stream, tensors, ignored);

    std::vector<irt::BufferView> runtime_buffers;
    runtime_buffers.reserve(slot.model_inputs.size() + slot.device_outputs.size());
    for (const auto &[pipeline_name, runtime_name, declared_shape] : slot.model_inputs)
    {
        const auto model_input = tensors.find(pipeline_name);
        if (model_input == tensors.end())
        {
            throw irt::Exception(irt::Status::ERROR_INTERNAL, "Pipeline model input is unavailable on the device: %s",
                                 pipeline_name.c_str());
        }
        gather(pipeline_name, model_input->second, slot.compute_stream, false);
        if (batch->execution_batch > batch->actual_batch)
        {
            auto *tail = model_input->second.dataForRequest(batch->actual_batch);
            const size_t bytes = irt::checkedSizeMul(
                static_cast<size_t>(batch->execution_batch - batch->actual_batch),
                model_input->second.bytes_per_request, "Static batch padding bytes");
            if (tail == nullptr)
            {
                throw irt::Exception(irt::Status::ERROR_INTERNAL,
                                     "Model input padding exceeds device tensor capacity: %s", pipeline_name.c_str());
            }
            checkEngineCuda(cudaMemsetAsync(tail, 0, bytes, slot.compute_stream),
                            "cudaMemsetAsync(static batch padding)");
        }
        auto runtime_input = model_input->second;
        runtime_input.tensor_name = runtime_name;
        slot.context->setTensorShape(runtime_name, resolveBatchedInputShape(runtime_input.desc, declared_shape,
                                                                            batch->execution_batch, runtime_name));
        runtime_buffers.push_back(normalizeRuntimeInputView(std::move(runtime_input), declared_shape, runtime_name));
    }
    for (const auto &output : slot.device_outputs)
    {
        runtime_buffers.push_back(output);
    }
    slot.runtime_plan->executeSession(*slot.context, runtime_buffers,
                                      irt::ExecuteOptions{reinterpret_cast<std::uintptr_t>(slot.compute_stream), true});

    batch->output_elements_per_request.clear();
    batch->output_shapes_per_request.clear();
    batch->output_dtypes.clear();
    batch->output_elements_per_request.reserve(slot.output_infos.size());
    batch->output_shapes_per_request.reserve(slot.output_infos.size());
    batch->output_dtypes.reserve(slot.output_infos.size());
    for (size_t index = 0; index < slot.output_infos.size(); ++index)
    {
        const auto  &output_name   = slot.output_infos[index].name;
        const auto   dtype         = slot.output_infos[index].desc.data_type;
        const size_t elem_size     = irt::dataTypeSize(dtype);
        const auto   runtime_shape = slot.context->tensorShape(output_name);
        const auto   per_shape     = resolvePerRequestOutputShape(runtime_shape, batch->execution_batch, output_name);
        const size_t per_request   = per_shape.elementCount();
        const size_t bytes         = irt::checkedSizeMul(per_request, elem_size, "Model output bytes per request");
        if (irt::checkedSizeMul(static_cast<size_t>(batch->execution_batch), bytes, "Model output capacity")
            > slot.output_capacity_bytes[index])
        {
            throw irt::Exception(irt::Status::ERROR_INTERNAL, "Output exceeds DeviceArena capacity: %s",
                                 output_name.c_str());
        }
        tensors.insert_or_assign(
            "model." + output_name,
            TensorView{slot.device_outputs[index].data,
                       {dtype, TensorLayout::Opaque, MemoryKind::DEVICE, per_shape},
                       bytes,
                       batch->execution_batch,
                       slot.output_capacity_bytes[index],
                       output_name});
        batch->output_elements_per_request.push_back(per_request);
        batch->output_shapes_per_request.push_back(per_shape);
        batch->output_dtypes.push_back(dtype);
    }
    executePipelineStage(slot, pipeline.nodes(), PipelineStage::CUDA_POSTPROCESS, *batch, slot.device_id,
                         slot.compute_stream, tensors, ignored);
    checkEngineCuda(cudaEventRecord(slot.compute_done, slot.compute_stream), "cudaEventRecord(compute)");
    checkEngineCuda(cudaStreamWaitEvent(slot.d2h_stream, slot.compute_done, 0), "cudaStreamWaitEvent(compute)");

    if (!slot.output_plans || slot.output_plans->size() != slot.output_infos.size())
    {
        throw irt::Exception(irt::Status::ERROR_INTERNAL, "ExecutionSlot output plan is not initialized");
    }
    for (size_t index = 0; index < slot.output_infos.size(); ++index)
    {
        if (!(*slot.output_plans)[index].transfer_d2h)
        {
            continue;
        }
        const size_t elem_size = irt::dataTypeSize(batch->output_dtypes[index]);
        const size_t bytes     = irt::checkedSizeMul(
            irt::checkedSizeMul(static_cast<size_t>(batch->actual_batch),
                                batch->output_elements_per_request[index], "Model output batch elements"),
            elem_size, "Model output host bytes");
        auto &destination = batch->output_ticket->model_outputs[index];
        if (bytes > destination.capacity())
        {
            throw irt::Exception(irt::Status::ERROR_INTERNAL, "Pinned output ticket is too small: %s",
                                 slot.output_infos[index].name.c_str());
        }
        destination.resize(bytes, irt::TensorDataType::U8);
        checkEngineCuda(cudaMemcpyAsync(destination.data(), slot.device_outputs[index].data, bytes,
                                        cudaMemcpyDeviceToHost, slot.d2h_stream),
                        "cudaMemcpyAsync(model D2H)");
        batch->d2h_bytes += bytes;
    }
    for (const auto &binding : pipeline.results())
    {
        const auto  &source      = tensors.at(binding.tensor_name);
        const size_t bytes = irt::checkedSizeMul(static_cast<size_t>(batch->actual_batch), source.bytes_per_request,
                                                 "Pipeline result host bytes");
        auto        &destination = batch->output_ticket->result_outputs.at(binding.result_name);
        if (bytes > destination.capacity())
        {
            throw irt::Exception(irt::Status::ERROR_INTERNAL, "Pinned result ticket is too small: %s",
                                 binding.result_name.c_str());
        }
        destination.resize(bytes, irt::TensorDataType::U8);
        checkEngineCuda(
            cudaMemcpyAsync(destination.data(), source.data, bytes, cudaMemcpyDeviceToHost, slot.d2h_stream),
            "cudaMemcpyAsync(pipeline result D2H)");
        batch->d2h_bytes += bytes;
    }
    checkEngineCuda(cudaEventRecord(slot.d2h_done, slot.d2h_stream), "cudaEventRecord(D2H)");

    batch->gpu_submitted = std::chrono::steady_clock::now();
    batch->device_id     = slot.device_id;
    batch->output_plans  = slot.output_plans;
#endif // INFERRT_ENABLE_CUDA
}

void executeHostBatch(Slot &slot, const BatchPtr &batch, const PipelinePlan &pipeline)
{
    if (!slot.output_plans || slot.output_plans->size() != slot.output_infos.size())
    {
        throw irt::Exception(irt::Status::ERROR_INTERNAL, "ExecutionSlot output plan is not initialized");
    }
    if (batch->actual_batch > 0 && batch->request_tensor_shapes.size() < static_cast<size_t>(batch->actual_batch))
    {
        batch->request_tensor_shapes.resize(static_cast<size_t>(batch->actual_batch));
    }

    std::vector<irt::BufferView> runtime_buffers;
    runtime_buffers.reserve(slot.model_inputs.size() + slot.output_infos.size());

    for (const auto &[pipeline_name, runtime_name, declared_shape] : slot.model_inputs)
    {
        const auto input_it = batch->input_ticket->tensors.find(pipeline_name);
        if (input_it == batch->input_ticket->tensors.end())
        {
            throw irt::Exception(irt::Status::ERROR_INTERNAL, "Pipeline model input is unavailable on host: %s",
                                 pipeline_name.c_str());
        }
        const auto &desc = pipeline.tensors().at(pipeline_name);
        if (batch->execution_batch > batch->actual_batch)
        {
            auto        *tail  = input_it->second.dataForRequest(batch->actual_batch);
            const size_t bytes = irt::checkedSizeMul(
                static_cast<size_t>(batch->execution_batch - batch->actual_batch), input_it->second.bytes_per_request,
                "Static batch padding bytes");
            if (tail == nullptr)
            {
                throw irt::Exception(irt::Status::ERROR_INTERNAL,
                                     "Model input padding exceeds host tensor capacity: %s", pipeline_name.c_str());
            }
            std::memset(tail, 0, bytes);
        }
        slot.context->setTensorShape(
            runtime_name,
            resolveBatchedInputShape(desc, declared_shape, batch->execution_batch, runtime_name));

        runtime_buffers.push_back(
            normalizeRuntimeInputView(input_it->second, declared_shape, runtime_name));
    }

    batch->output_elements_per_request.clear();
    batch->output_shapes_per_request.clear();
    batch->output_dtypes.clear();
    batch->output_elements_per_request.reserve(slot.output_infos.size());
    batch->output_shapes_per_request.reserve(slot.output_infos.size());
    batch->output_dtypes.reserve(slot.output_infos.size());
    for (size_t index = 0; index < slot.output_infos.size(); ++index)
    {
        const auto  &output_name   = slot.output_infos[index].name;
        const auto   dtype         = slot.output_infos[index].desc.data_type;
        const size_t elem_size     = irt::dataTypeSize(dtype);
        const auto   runtime_shape = slot.context->tensorShape(output_name);
        const auto   per_shape     = resolvePerRequestOutputShape(runtime_shape, batch->execution_batch, output_name);
        const size_t per_request   = per_shape.elementCount();
        const size_t per_bytes     = irt::checkedSizeMul(per_request, elem_size, "Model output bytes per request");
        const size_t total_bytes
            = irt::checkedSizeMul(static_cast<size_t>(batch->execution_batch), per_bytes, "Model output host bytes");
        auto &destination = batch->output_ticket->model_outputs[index];
        if (total_bytes > destination.capacity())
        {
            throw irt::Exception(irt::Status::ERROR_INTERNAL, "Host output ticket is too small: %s",
                                 output_name.c_str());
        }
        destination.resize(total_bytes, irt::TensorDataType::U8);
        runtime_buffers.push_back(
            irt::BufferView{destination.data(),
                            {dtype, TensorLayout::Opaque, MemoryKind::HOST, per_shape},
                            per_bytes,
                            batch->execution_batch,
                            destination.capacity(),
                            output_name});
        batch->output_elements_per_request.push_back(per_request);
        batch->output_shapes_per_request.push_back(per_shape);
        batch->output_dtypes.push_back(dtype);
    }

    batch->gpu_submitted = std::chrono::steady_clock::now();
    batch->device_id     = slot.device_id;
    batch->output_plans  = slot.output_plans;
    slot.runtime_plan->executeSession(*slot.context, runtime_buffers, irt::ExecuteOptions{0, false});
    batch->gpu_finished  = std::chrono::steady_clock::now();
}

TensorViewMap buildPostprocessTensorViews(const BatchPtr &batch, const PipelinePlan &pipeline)
{
    TensorViewMap tensors;
    if (batch->output_plans)
    {
        for (size_t index = 0; index < batch->output_plans->size(); ++index)
        {
            const auto &plan = (*batch->output_plans)[index];
            if (!plan.transfer_d2h || !plan.expose_to_cpu)
            {
                continue;
            }
            const auto   dtype     = batch->output_dtypes.at(index);
            const size_t elem_size = irt::dataTypeSize(dtype);
            const auto   shape     = index < batch->output_shapes_per_request.size()
                                       ? batch->output_shapes_per_request[index]
                                       : irt::Shape{static_cast<int64_t>(batch->output_elements_per_request[index])};
            const size_t bytes     = irt::checkedSizeMul(batch->output_elements_per_request[index], elem_size,
                                                         "Postprocess model output bytes");
            tensors.emplace("model." + plan.engine_name,
                            TensorView{
                                batch->output_ticket->model_outputs[index].data(),
                                {dtype, TensorLayout::Opaque, MemoryKind::HOST, shape},
                                bytes,
                                batch->actual_batch,
                                batch->output_ticket->model_outputs[index].capacity()
            });
        }
    }
    for (const auto &binding : pipeline.results())
    {
        auto desc        = pipeline.tensors().at(binding.tensor_name);
        desc.memory_kind = MemoryKind::HOST;
        tensors.emplace("result." + binding.result_name,
                        TensorView{batch->output_ticket->result_outputs.at(binding.result_name).data(), desc,
                                   desc.bytesPerRequest(), batch->actual_batch,
                                   batch->output_ticket->result_outputs.at(binding.result_name).capacity()});
    }
    for (const auto &name : pipeline.postprocessTensors())
    {
        const auto &desc   = pipeline.tensors().at(name);
        auto       &buffer = batch->output_ticket->postprocess_tensors.at(name);
        tensors.emplace(name, TensorView{buffer.data(), desc, desc.bytesPerRequest(), batch->actual_batch,
                                         buffer.capacity()});
    }
    return tensors;
}

void processPostprocessRequest(
    const std::vector<std::unique_ptr<IOperator>>                                 &operators,
    const BatchPtr                                                                &batch,
    const PipelinePlan                                                            &pipeline,
    TensorViewMap                                                                 &tensors,
    const int                                                                      batch_index,
    const std::function<void(const RequestPtr &, InferenceResult)>                &on_success,
    const std::function<void(const RequestPtr &, std::exception_ptr, FailureKind)> &on_failure)
{
    const auto &request = batch->requests[static_cast<size_t>(batch_index)];
    if (request->cancelled.load())
    {
        on_failure(request, cancelledError(), FailureKind::Cancelled);
        return;
    }
    if (request->deadline <= std::chrono::steady_clock::now())
    {
        on_failure(request, timeoutError(), FailureKind::TimedOut);
        return;
    }

    InferenceResult result;
    result.request_id      = request->id;
    result.source_id       = request->source_id;
    result.source_sequence = request->source_sequence;
    if (batch->output_plans)
    {
        for (size_t output_index = 0; output_index < batch->output_plans->size(); ++output_index)
        {
            const auto &plan = (*batch->output_plans)[output_index];
            if (!plan.materialize)
            {
                continue;
            }
            const auto   dtype     = batch->output_dtypes.at(output_index);
            const size_t elements  = batch->output_elements_per_request[output_index];
            const size_t elem_size = irt::dataTypeSize(dtype);
            const size_t per_bytes = irt::checkedSizeMul(elements, elem_size, "Postprocess model output bytes");
            batch->materialized_bytes.fetch_add(per_bytes, std::memory_order_relaxed);
            const size_t offset_bytes
                = irt::checkedSizeMul(static_cast<size_t>(batch_index), per_bytes, "Postprocess model output offset");
            const auto *base
                = static_cast<const std::byte *>(batch->output_ticket->model_outputs[output_index].data());
            if (dtype == TensorDataType::F32)
            {
                if (output_index < batch->output_shapes_per_request.size())
                    result.float_descriptors.emplace(plan.result_name, TensorDesc{dtype, TensorLayout::Opaque, MemoryKind::HOST,
                                                                                 batch->output_shapes_per_request[output_index]});
                const auto *source = reinterpret_cast<const float *>(base + offset_bytes);
                if (result.tensors.contains(plan.result_name)
                    || !result.outputs.emplace(plan.result_name, std::vector<float>(source, source + elements)).second)
                {
                    throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                         "Duplicate model output tensor name: %s", plan.result_name.c_str());
                }
            }
            else
            {
                const auto shape = output_index < batch->output_shapes_per_request.size()
                                     ? batch->output_shapes_per_request[output_index]
                                     : irt::Shape{static_cast<int64_t>(elements)};
                auto tensor      = irt::HostTensor::fromBytes(
                    TensorDesc{dtype, TensorLayout::Opaque, MemoryKind::HOST, shape}, base + offset_bytes, per_bytes);
                if (result.outputs.contains(plan.result_name)
                    || !result.tensors.emplace(plan.result_name, std::move(tensor)).second)
                {
                    throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                         "Duplicate model output tensor name: %s", plan.result_name.c_str());
                }
            }
        }
    }
    for (const auto &binding : pipeline.results())
    {
        if (binding.delivery != ResultDelivery::OutputAndPostprocess)
        {
            continue;
        }
        const auto &view   = tensors.at("result." + binding.result_name);
        const auto *source = view.dataForRequest(batch_index);
        if (source == nullptr && view.bytes_per_request > 0)
        {
            throw irt::Exception(irt::Status::ERROR_INTERNAL, "Failed to obtain tensor data for result: %s",
                                 binding.result_name.c_str());
        }
        batch->materialized_bytes.fetch_add(view.bytes_per_request, std::memory_order_relaxed);
        if (view.desc.data_type == TensorDataType::F32)
        {
            result.float_descriptors.emplace(binding.result_name, view.desc);
            const size_t elements = view.bytes_per_request / sizeof(float);
            const auto  *floats   = static_cast<const float *>(source);
            if (result.tensors.contains(binding.result_name)
                || !result.outputs.emplace(binding.result_name, std::vector<float>(floats, floats + elements)).second)
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                     "Pipeline result name '%s' conflicts with model output tensor name",
                                     binding.result_name.c_str());
            }
        }
        else
        {
            auto tensor = irt::HostTensor::fromBytes(view.desc, source, view.bytes_per_request);
            if (result.outputs.contains(binding.result_name)
                || !result.tensors.emplace(binding.result_name, std::move(tensor)).second)
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                     "Pipeline result name '%s' conflicts with model output tensor name",
                                     binding.result_name.c_str());
            }
        }
    }

    auto *runtime_shapes = static_cast<size_t>(batch_index) < batch->request_tensor_shapes.size()
                             ? &batch->request_tensor_shapes[static_cast<size_t>(batch_index)]
                             : nullptr;
    for (size_t node_index = 0; node_index < pipeline.nodes().size(); ++node_index)
    {
        if (pipeline.nodes()[node_index].contract.stage != PipelineStage::CPU_POSTPROCESS)
        {
            continue;
        }
        auto           &operator_instance = operators[node_index];
        OperatorContext context{batch->device_id,
                                batch->actual_batch,
                                batch_index,
                                nullptr,
                                request->has_external_inputs ? nullptr : &request->image,
                                tensors,
                                result.outputs,
                                &request->extra_inputs,
                                operator_instance->scratchData(),
                                operator_instance->scratchBytes(),
                                runtime_shapes,
                                &request->typed_inputs,
                                &result.tensors};
        operator_instance->executeWithContract(context, pipeline.nodes()[node_index].contract);
    }
    on_success(request, std::move(result));
}

void processPostprocessBatch(const std::vector<std::unique_ptr<IOperator>>                                 &operators,
                             const BatchPtr                                                                &batch,
                             const PipelinePlan                                                            &pipeline,
                             const std::function<void(const RequestPtr &, InferenceResult)>                &on_success,
                             const std::function<void(const RequestPtr &, std::exception_ptr, FailureKind)> &on_failure)
{
    TensorViewMap tensors = buildPostprocessTensorViews(batch, pipeline);
    for (int batch_index = 0; batch_index < batch->actual_batch; ++batch_index)
    {
        processPostprocessRequest(operators, batch, pipeline, tensors, batch_index, on_success, on_failure);
    }
}

} // namespace irt::engine::priv
