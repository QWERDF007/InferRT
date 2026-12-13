#include "EngineSlot.hpp"

#include <CudaDeviceScope.hpp>
#include <cuda_runtime_api.h>
#include <inferrt/core/Exception.hpp>
#include <inferrt/model/Utils.hpp>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <optional>
#include <utility>

namespace irt::engine::priv {

using irt::model::internal::CudaDeviceScope;

void initializeEngineSlot(Slot &slot, const EngineConfig &config,
                          const std::shared_ptr<const PipelinePlan> &pipeline,
                          const int fixed_batch_size,
                          size_t &device_arena_bytes,
                          std::unordered_map<int, size_t> &device_arena_bytes_by_device, size_t reserved_activation_bytes)
{
    const auto &preprocess = config.preprocessSpec();
    if (!slot.runtime_plan)
    {
        throw irt::Exception(irt::Status::ERROR_INTERNAL, "ExecutionSlot has no runtime plan");
    }

    const auto runtime_inputs = slot.runtime_plan->inputs();
    if (runtime_inputs.empty() || slot.output_infos.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Execution plan must expose at least one input and one output");
    }

    const auto is_host_memory = [](const MemoryKind kind) noexcept
    {
        return kind == MemoryKind::HOST;
    };
    const bool host_domain = is_host_memory(runtime_inputs.front().desc.memory_kind);
    const auto validate_plan_io = [&](const std::vector<irt::TensorInfo> &infos, const char *kind)
    {
        for (const auto &info : infos)
        {
            if (irt::dataTypeSize(info.desc.data_type) == 0)
            {
                throw irt::Exception(irt::Status::ERROR_NOT_IMPLEMENTED,
                                     "Engine %s tensor %s has unsupported data type", kind, info.name.c_str());
            }
            const bool info_is_host = is_host_memory(info.desc.memory_kind);
            if (info_is_host != host_domain || (!host_domain && info.desc.memory_kind != MemoryKind::DEVICE))
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                     "Execution plan mixes incompatible memory kinds across I/O tensors: %s",
                                     info.name.c_str());
            }
        }
    };
    validate_plan_io(runtime_inputs, "input");
    validate_plan_io(slot.output_infos, "output");

    slot.execution_domain = host_domain ? ExecutionDomain::Host : ExecutionDomain::Device;
    const bool input_download = std::any_of(pipeline->nodes().begin(), pipeline->nodes().end(), [](const auto &node)
                                            { return node.contract.stage == PipelineStage::MODEL_INPUT_D2H; });
    slot.uses_cuda            = !host_domain || input_download;
    if (!host_domain && input_download)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Input download requires a host model");
    if (host_domain)
    {
        for (const auto &node : pipeline->nodes())
        {
            if ((!slot.uses_cuda && node.contract.kind == ExecutionKind::CUDA)
                || node.contract.stage == PipelineStage::CUDA_POSTPROCESS)
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                     "Host execution plan cannot be paired with CUDA pipeline stage node: %s",
                                     node.type.c_str());
            }
        }
        if (!pipeline->results().empty())
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Host execution plan does not support CUDA device result bindings");
        }
    }
    CudaDeviceScope scope(slot.uses_cuda ? slot.device_id : -1);
    if (slot.uses_cuda)
    {
        irt::model::checkCuda(cudaStreamCreateWithFlags(&slot.compute_stream, cudaStreamNonBlocking),
                              "cudaStreamCreate(compute)");
        if (!host_domain)
        {
            irt::model::checkCuda(cudaStreamCreateWithFlags(&slot.h2d_stream, cudaStreamNonBlocking),
                                  "cudaStreamCreate(h2d)");
            irt::model::checkCuda(cudaStreamCreateWithFlags(&slot.d2h_stream, cudaStreamNonBlocking),
                                  "cudaStreamCreate(d2h)");
            irt::model::checkCuda(
                cudaEventCreateWithFlags(&slot.h2d_done, cudaEventDisableTiming | cudaEventBlockingSync),
                "cudaEventCreate(h2d)");
            irt::model::checkCuda(cudaEventCreateWithFlags(&slot.compute_done, cudaEventDisableTiming),
                                  "cudaEventCreate(compute)");
        }
        irt::model::checkCuda(cudaEventCreateWithFlags(&slot.d2h_done, cudaEventDisableTiming | cudaEventBlockingSync),
                              "cudaEventCreate(d2h)");
    }

    slot.context        = slot.runtime_plan->createSession();
    slot.capacity_batch = fixed_batch_size > 0 ? fixed_batch_size : config.max_batch_size;

    const auto has_model_output = [&](const std::string &engine_name)
    {
        return std::any_of(slot.output_infos.begin(), slot.output_infos.end(),
                           [&engine_name](const irt::TensorInfo &info) { return info.name == engine_name; });
    };
    std::unordered_map<std::string, std::string> explicit_model_outputs;
    explicit_model_outputs.reserve(pipeline->modelOutputs().size());
    for (const auto &binding : pipeline->modelOutputs())
    {
        if (!has_model_output(binding.engine_tensor_name))
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Pipeline model output tensor does not exist in runtime plan: %s",
                                 binding.engine_tensor_name.c_str());
        }
        explicit_model_outputs.emplace(binding.engine_tensor_name, binding.result_name);
    }
    for (const auto &consumed : pipeline->cpuConsumedModelOutputs())
    {
        if (!has_model_output(consumed))
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "CPU postprocess consumes unknown model output tensor: %s", consumed.c_str());
        }
    }

    auto output_plans = std::make_shared<std::vector<ModelOutputPlan>>();
    output_plans->reserve(slot.output_infos.size());
    for (const auto &info : slot.output_infos)
    {
        if (pipeline->modelOutputMode() == ModelOutputMode::All)
        {
            output_plans->push_back({info.name, info.name, true, true, true});
            continue;
        }
        const auto explicit_it  = explicit_model_outputs.find(info.name);
        const bool in_explicit  = explicit_it != explicit_model_outputs.end();
        const bool in_cpu       = pipeline->cpuConsumedModelOutputs().contains(info.name);
        const bool transfer_d2h = in_explicit || in_cpu;
        output_plans->push_back({info.name, in_explicit ? explicit_it->second : std::string{}, transfer_d2h, in_cpu,
                                 in_explicit});
    }
    slot.output_plans = std::move(output_plans);

    for (const auto &binding : pipeline->results())
    {
        if (binding.delivery != ResultDelivery::OutputAndPostprocess)
        {
            continue;
        }
        if (std::any_of(slot.output_plans->begin(), slot.output_plans->end(),
                        [&binding](const ModelOutputPlan &plan)
                        { return plan.materialize && plan.result_name == binding.result_name; }))
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Pipeline result name '%s' conflicts with TensorRT output tensor name",
                                 binding.result_name.c_str());
        }
    }

    const auto &pipeline_inputs = pipeline->modelInputs();
    if (pipeline_inputs.size() != runtime_inputs.size())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Pipeline binds %zu model inputs but runtime plan has %zu", pipeline_inputs.size(),
                             runtime_inputs.size());
    }
    const MemoryKind expected_input_memory = host_domain ? MemoryKind::HOST : MemoryKind::DEVICE;
    std::unordered_map<std::string, bool> bound_runtime_inputs;
    for (const auto &binding : pipeline_inputs)
    {
        const auto pipeline_input = pipeline->tensors().find(binding.tensor_name);
        if (pipeline_input == pipeline->tensors().end())
        {
            throw irt::Exception(irt::Status::ERROR_INTERNAL, "Pipeline model input is not allocated: %s",
                                 binding.tensor_name.c_str());
        }
        const auto &input_desc = pipeline_input->second;
        if (irt::dataTypeSize(input_desc.data_type) == 0 || input_desc.memory_kind != expected_input_memory)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Pipeline model input does not match runtime plan memory/type contract: %s",
                                 binding.tensor_name.c_str());
        }
        std::string engine_name = binding.engine_tensor_name;
        if (engine_name.empty())
        {
            if (runtime_inputs.size() != 1)
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                     "Multi-input runtime plans require explicit PipelineBuilder::bindModelInput()");
            }
            engine_name = runtime_inputs.front().name;
        }
        const auto runtime_input = std::find_if(
            runtime_inputs.begin(), runtime_inputs.end(), [&engine_name](const irt::TensorInfo &info)
            { return info.name == engine_name; });
        if (runtime_input == runtime_inputs.end() || !bound_runtime_inputs.emplace(engine_name, true).second)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Invalid or duplicate runtime input binding: %s",
                                 engine_name.c_str());
        }
        const bool runtime_memory_matches = host_domain ? is_host_memory(runtime_input->desc.memory_kind)
                                                        : runtime_input->desc.memory_kind == MemoryKind::DEVICE;
        if (runtime_input->desc.data_type != input_desc.data_type || !runtime_memory_matches)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Pipeline model input descriptor does not match runtime input: %s",
                                 binding.tensor_name.c_str());
        }
        if (binding.tensor_name == pipeline->modelInput() && input_desc.hasGeometry()
            && (input_desc.width() != preprocess.input_width || input_desc.height() != preprocess.input_height
                || input_desc.channels() != preprocess.input_channels))
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Primary pipeline model input does not match EngineConfig image input");
        }
        slot.context->setTensorShape(
            engine_name,
            resolveBatchedInputShape(input_desc, runtime_input->desc.shape, slot.capacity_batch, engine_name));
        slot.model_inputs.push_back({binding.tensor_name, std::move(engine_name), runtime_input->desc.shape});
    }

    if (!slot.uses_cuda)
    {
        slot.output_capacity_bytes.reserve(slot.output_infos.size());
        slot.output_host_capacity_bytes.reserve(slot.output_infos.size());
        for (const auto &output_info : slot.output_infos)
        {
            const auto  &name      = output_info.name;
            const auto   dtype     = output_info.desc.data_type;
            const size_t elem_size = irt::dataTypeSize(dtype);
            const auto   shape     = slot.context->tensorShape(name);
            const auto   per_shape = resolvePerRequestOutputShape(shape, slot.capacity_batch, name);
            const size_t per_bytes = irt::checkedSizeMul(per_shape.elementCount(), elem_size,
                                                         "Host model output bytes per request");
            const size_t bytes     = irt::checkedSizeMul(per_bytes, static_cast<size_t>(slot.capacity_batch),
                                                         "Host model output bytes");
            slot.output_capacity_bytes.push_back(bytes);
            slot.output_host_capacity_bytes.push_back(bytes);
        }
        slot.device_arena_bytes = 0;
        slot.operators          = pipeline->createOperators();
        return;
    }

    struct ArenaEntry
    {
        std::string name;
        TensorDesc  desc;
        size_t      bytes{0};
        size_t      first_use{0};
        size_t      last_use{0};
        size_t      offset{0};
        std::optional<size_t> scratch_node{};
    };

    struct ArenaBlock
    {
        size_t offset{0};
        size_t bytes{0};
        size_t last_use{0};
    };

    const size_t node_count = pipeline->nodes().size();
    size_t       model_step = node_count;
    for (size_t node_index = 0; node_index < node_count; ++node_index)
    {
        if (pipeline->nodes()[node_index].contract.stage >= PipelineStage::CUDA_POSTPROCESS)
        {
            model_step = node_index;
            break;
        }
    }
    const size_t d2h_step   = node_count + 2;
    const size_t unset_step = d2h_step + 1;

    std::unordered_map<std::string, std::pair<size_t, size_t>> lifetimes;
    for (const auto &[name, desc] : pipeline->tensors())
    {
        if (desc.memory_kind == MemoryKind::DEVICE)
        {
            lifetimes.emplace(name, std::make_pair(unset_step, size_t{0}));
        }
    }

    std::unordered_map<std::string, size_t> cuda_post_model_output_last_use;
    for (size_t node_index = 0; node_index < node_count; ++node_index)
    {
        const auto &node  = pipeline->nodes()[node_index];
        const auto  stage = node.contract.stage;
        if (stage == PipelineStage::CPU_PREPROCESS || stage == PipelineStage::CPU_POSTPROCESS)
        {
            continue;
        }
        const size_t step = stage == PipelineStage::CUDA_POSTPROCESS ? node_index + 1 : node_index;
        const auto   note_use = [&](const std::string &name)
        {
            const auto found = lifetimes.find(name);
            if (found == lifetimes.end())
            {
                return;
            }
            found->second.first  = std::min(found->second.first, step);
            found->second.second = std::max(found->second.second, step);
        };
        for (const auto &name : node.config.inputs)
        {
            note_use(name);
            if (stage == PipelineStage::CUDA_POSTPROCESS && name.starts_with("model."))
            {
                const std::string engine_name = name.substr(std::string("model.").size());
                auto             &last        = cuda_post_model_output_last_use[engine_name];
                last                          = std::max(last, step);
            }
        }
        for (const auto &name : node.config.outputs)
        {
            note_use(name);
        }
    }
    for (const auto &binding : slot.model_inputs)
    {
        const auto &tensor_name = binding.tensor_name;
        if (!lifetimes.contains(tensor_name))
            continue;
        auto &lifetime  = lifetimes.at(tensor_name);
        lifetime.first  = std::min(lifetime.first, model_step);
        lifetime.second = std::max(lifetime.second, model_step);
    }
    for (const auto &binding : pipeline->results())
    {
        lifetimes.at(binding.tensor_name).second = d2h_step;
    }

    std::vector<ArenaEntry> entries;
    slot.node_scratch.resize(node_count);
    for (size_t i = 0; i < node_count; ++i)
    {
        const auto &node = pipeline->nodes()[i];
        if (node.config.device_scratch_bytes)
        {
            const size_t step = node.contract.stage == PipelineStage::CUDA_POSTPROCESS ? i + 1 : i;
            entries.push_back({{}, {}, node.config.device_scratch_bytes, step, step, 0, i});
        }
    }
    for (const auto &[name, desc] : pipeline->tensors())
    {
        if (desc.memory_kind != MemoryKind::DEVICE)
        {
            continue;
        }
        const auto   lifetime  = lifetimes.at(name);
        const size_t first_use = lifetime.first == unset_step ? size_t{0} : lifetime.first;
        const size_t last_use  = std::max(first_use, lifetime.second);
        entries.push_back({name, desc,
                           irt::checkedSizeMul(static_cast<size_t>(slot.capacity_batch), desc.bytesPerRequest(),
                                               "Device tensor arena entry"),
                           first_use, last_use, 0});
    }

    slot.output_capacity_bytes.reserve(slot.output_infos.size());
    slot.output_host_capacity_bytes.reserve(slot.output_infos.size());
    for (size_t output_index = 0; output_index < slot.output_infos.size(); ++output_index)
    {
        const auto  &output_info = slot.output_infos[output_index];
        const auto  &name        = output_info.name;
        const auto   dtype       = output_info.desc.data_type;
        const size_t elem_size   = irt::dataTypeSize(dtype);
        const auto   shape       = slot.context->tensorShape(name);
        const auto   per_shape   = resolvePerRequestOutputShape(shape, slot.capacity_batch, name);
        const size_t per_request = irt::checkedSizeMul(per_shape.elementCount(), elem_size,
                                                       "Device model output bytes per request");
        const size_t bytes       = irt::checkedSizeMul(per_request, static_cast<size_t>(slot.capacity_batch),
                                                       "Device model output bytes");
        if (host_domain)
        {
            slot.output_capacity_bytes.push_back(bytes);
            slot.output_host_capacity_bytes.push_back(bytes);
            continue;
        }
        const bool   needs_d2h   = (*slot.output_plans)[output_index].transfer_d2h;
        size_t       last_use    = model_step;
        if (const auto consumed_it = cuda_post_model_output_last_use.find(name);
            consumed_it != cuda_post_model_output_last_use.end())
        {
            last_use = std::max(last_use, consumed_it->second);
        }
        if (needs_d2h)
        {
            last_use = d2h_step;
        }
        slot.output_capacity_bytes.push_back(bytes);
        slot.output_host_capacity_bytes.push_back(needs_d2h ? bytes : size_t{0});
        slot.device_outputs.push_back(
            irt::BufferView{nullptr,
                            {dtype, TensorLayout::Opaque, MemoryKind::DEVICE, per_shape},
                            per_request,
                            slot.capacity_batch,
                            bytes,
                            name});
        entries.push_back({
            "model." + name,
            {dtype, TensorLayout::Opaque, MemoryKind::DEVICE, per_shape},
            bytes,
            model_step,
            last_use,
            0
        });
    }

    std::sort(entries.begin(), entries.end(),
              [](const ArenaEntry &lhs, const ArenaEntry &rhs)
              { return lhs.first_use == rhs.first_use ? lhs.name < rhs.name : lhs.first_use < rhs.first_use; });

    size_t                  arena_bytes = 0;
    std::vector<ArenaBlock> blocks;
    for (auto &entry : entries)
    {
        auto selected = blocks.end();
        for (auto block = blocks.begin(); block != blocks.end(); ++block)
        {
            if (block->last_use < entry.first_use && block->bytes >= entry.bytes
                && (selected == blocks.end() || block->bytes < selected->bytes))
            {
                selected = block;
            }
        }
        if (selected == blocks.end())
        {
            arena_bytes  = alignDeviceOffset(arena_bytes);
            entry.offset = arena_bytes;
            blocks.push_back({entry.offset, entry.bytes, entry.last_use});
            arena_bytes = irt::checkedSizeAdd(arena_bytes, entry.bytes, "Device tensor arena size");
        }
        else
        {
            entry.offset       = selected->offset;
            selected->last_use = entry.last_use;
        }
    }
    if (arena_bytes == 0)
    {
        throw irt::Exception(irt::Status::ERROR_INTERNAL, "ExecutionSlot has no device buffers");
    }

    const size_t existing_device_bytes = device_arena_bytes_by_device[slot.device_id];
    const auto total_device_bytes = irt::checkedSizeAdd(existing_device_bytes, arena_bytes,
                                                        "Device memory pool capacity");
    validateDeviceMemoryBudget(config.device_memory_limit_bytes, reserved_activation_bytes, total_device_bytes);
    slot.device_arena.allocate(arena_bytes, slot.device_id, slot.compute_stream);
    slot.device_arena_bytes = arena_bytes;
    device_arena_bytes = irt::checkedSizeAdd(device_arena_bytes, arena_bytes,
                                              "Device arena aggregate size");
    device_arena_bytes_by_device[slot.device_id] =
        irt::checkedSizeAdd(device_arena_bytes_by_device[slot.device_id], arena_bytes,
                            "Device arena device aggregate size");
    auto *base = static_cast<std::byte *>(slot.device_arena.data());
    for (const auto &entry : entries)
    {
        void *pointer = base + entry.offset;
        if (entry.scratch_node) slot.node_scratch[*entry.scratch_node] = pointer;
        else if (entry.name.starts_with("model."))
        {
            const auto output_index = static_cast<size_t>(
                std::distance(slot.output_infos.begin(),
                              std::find_if(slot.output_infos.begin(), slot.output_infos.end(), [&entry](
                                               const irt::TensorInfo &info)
                                           { return info.name == entry.name.substr(std::string("model.").size()); })));
            slot.device_outputs[output_index].data = pointer;
        }
        else
        {
            slot.device_tensors.emplace(entry.name,
                                        TensorView{pointer, entry.desc, entry.desc.bytesPerRequest(), slot.capacity_batch,
                                                   irt::checkedSizeMul(entry.desc.bytesPerRequest(),
                                                                       static_cast<size_t>(slot.capacity_batch),
                                                                       "Device tensor backing capacity"),
                                                   entry.name});
        }
    }
    slot.operators = pipeline->createOperators();
}

} // namespace irt::engine::priv
