#include <inferrt/core/Exception.hpp>
#include <inferrt/engine/Pipeline.hpp>

#include <algorithm>
#include <utility>

namespace irt::engine {
namespace {

int stageOrder(const PipelineStage stage)
{
    return static_cast<int>(stage);
}

bool sameContract(const OperatorContract &lhs, const OperatorContract &rhs) noexcept
{
    return lhs.kind == rhs.kind && lhs.stage == rhs.stage && lhs.input_count == rhs.input_count
        && lhs.output_count == rhs.output_count && lhs.in_place == rhs.in_place
        && lhs.thread_safe == rhs.thread_safe && lhs.scratch_bytes == rhs.scratch_bytes;
}

bool isModelTensor(const std::string &name)
{
    return name.starts_with("model.");
}

bool isResultTensor(const std::string &name)
{
    return name.starts_with("result.");
}

void validateStageMemory(const PipelinePlan::Node &node, const std::unordered_map<std::string, TensorDesc> &tensors,
                         const std::unordered_map<std::string, bool> &result_names)
{
    const auto validateDeclared = [&](const std::string &name, const bool input)
    {
        if (isModelTensor(name))
        {
            if (input && node.contract.stage != PipelineStage::CUDA_POSTPROCESS
                && node.contract.stage != PipelineStage::CPU_POSTPROCESS)
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                     "TensorRT output %s is only available to postprocess nodes", name.c_str());
            }
            return;
        }
        if (isResultTensor(name))
        {
            const std::string result_name = name.substr(std::string("result.").size());
            if (!input || node.contract.stage != PipelineStage::CPU_POSTPROCESS || !result_names.contains(result_name))
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                     "Pipeline result tensor %s is only available to CPU postprocess nodes",
                                     name.c_str());
            }
            return;
        }

        const auto found = tensors.find(name);
        if (found == tensors.end())
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Pipeline tensor is not declared: %s",
                                 name.c_str());
        }
        const auto memory = found->second.memory_kind;
        switch (node.contract.stage)
        {
        case PipelineStage::CPU_PREPROCESS:
            if (memory != MemoryKind::HOST)
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                     "CPU preprocess tensor must be host memory: %s", name.c_str());
            }
            break;
        case PipelineStage::H2D:
            if ((input && memory != MemoryKind::HOST) || (!input && memory != MemoryKind::DEVICE))
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                     "H2D operator must transfer host inputs to device outputs: %s", name.c_str());
            }
            break;
        case PipelineStage::MODEL_INPUT_D2H:
            if (memory != (input ? MemoryKind::DEVICE : MemoryKind::HOST))
                throw Exception(Status::ERROR_INVALID_ARGUMENT, "Model input download requires DEVICE to HOST");
            break;
        case PipelineStage::CUDA_PREPROCESS:
        case PipelineStage::CUDA_POSTPROCESS:
            if (memory != MemoryKind::DEVICE)
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                     "CUDA pipeline tensor must be device memory: %s", name.c_str());
            }
            break;
        case PipelineStage::CPU_POSTPROCESS:
            if (memory != MemoryKind::HOST)
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                     "CPU postprocess tensor must be host memory: %s", name.c_str());
            }
            break;
        }
    };

    for (const auto &name : node.config.inputs)
    {
        validateDeclared(name, true);
    }
    for (const auto &name : node.config.outputs)
    {
        validateDeclared(name, false);
    }
}

} // namespace

bool OperatorRegistry::registerCreator(std::string type, OperatorContract contract, OperatorCreator creator,
                                        OperatorValidator validator)
{
    if (frozen_ || type.empty() || !creator || creators_.contains(type))
    {
        return false;
    }
    creators_.emplace(std::move(type), Entry{contract, std::move(creator), std::move(validator)});
    return true;
}

void OperatorRegistry::validate(const std::string_view type, const NodeConfig &config) const
{
    const auto found = creators_.find(std::string(type));
    if (found == creators_.end())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unknown operator type: %s", std::string(type).c_str());
    }
    const auto &contract = found->second.contract;
    if (config.device_scratch_bytes && contract.stage != PipelineStage::CUDA_PREPROCESS && contract.stage != PipelineStage::CUDA_POSTPROCESS)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Device scratch requires a CUDA compute stage");
    if (contract.input_count != config.inputs.size() || contract.output_count != config.outputs.size())
    {
        throw irt::Exception(
            irt::Status::ERROR_INVALID_ARGUMENT,
            "Operator '%s' has incompatible input/output count: expected (%zu in, %zu out), got (%zu in, %zu out)",
            std::string(type).c_str(), contract.input_count, contract.output_count,
            config.inputs.size(), config.outputs.size());
    }
    if (contract.kind == ExecutionKind::CPU && contract.stage != PipelineStage::CPU_PREPROCESS
        && contract.stage != PipelineStage::CPU_POSTPROCESS)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "CPU pipeline operator has an invalid execution stage");
    }
    if (contract.kind == ExecutionKind::CUDA && contract.stage != PipelineStage::H2D
        && contract.stage != PipelineStage::CUDA_PREPROCESS && contract.stage != PipelineStage::MODEL_INPUT_D2H
        && contract.stage != PipelineStage::CUDA_POSTPROCESS)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "CUDA pipeline operator has an invalid execution stage");
    }
    if (found->second.validator)
    {
        found->second.validator(config);
    }
}

void OperatorRegistry::freeze()
{
    frozen_ = true;
}

bool OperatorRegistry::contains(const std::string_view type) const
{
    return creators_.find(std::string(type)) != creators_.end();
}

std::optional<OperatorContract> OperatorRegistry::contract(const std::string_view type) const
{
    const auto found = creators_.find(std::string(type));
    if (found == creators_.end())
    {
        return std::nullopt;
    }
    return found->second.contract;
}

std::unique_ptr<IOperator> OperatorRegistry::create(const std::string_view type, const NodeConfig &config) const
{
    const auto found = creators_.find(std::string(type));
    if (found == creators_.end())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unknown pipeline operator: %.*s",
                             static_cast<int>(type.size()), type.data());
    }
    auto op = found->second.creator(config);
    if (!op)
    {
        throw irt::Exception(irt::Status::ERROR_INTERNAL, "Pipeline operator creator returned null: %.*s",
                             static_cast<int>(type.size()), type.data());
    }
    return op;
}

std::vector<std::string> OperatorRegistry::types() const
{
    std::vector<std::string> result;
    result.reserve(creators_.size());
    for (const auto &[type, _] : creators_)
    {
        result.push_back(type);
    }
    std::sort(result.begin(), result.end());
    return result;
}

bool OperatorRegistry::frozen() const noexcept
{
    return frozen_;
}

PipelineBuilder &PipelineBuilder::addTensor(std::string name, TensorDesc desc)
{
    if (name.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Pipeline tensor name must not be empty");
    }
    desc.validate(name);
    if (!tensors_.emplace(std::move(name), desc).second)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Pipeline tensor is already declared");
    }
    return *this;
}

PipelineBuilder &PipelineBuilder::addNode(std::string type, NodeConfig config)
{
    if (type.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Pipeline operator type must not be empty");
    }
    nodes_.push_back({std::move(type), std::move(config)});
    return *this;
}

PipelineBuilder &PipelineBuilder::addResult(std::string tensor_name, std::string result_name,
                                            const ResultDelivery delivery)
{
    if (tensor_name.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Pipeline result tensor name must not be empty");
    }
    if (delivery != ResultDelivery::OutputAndPostprocess && delivery != ResultDelivery::PostprocessOnly)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unsupported pipeline result delivery mode");
    }
    if (result_name.empty())
    {
        result_name = tensor_name;
    }
    for (const auto &existing : results_)
    {
        if (existing.result_name == result_name)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Duplicate pipeline result name: %s",
                                 result_name.c_str());
        }
    }
    results_.push_back({std::move(tensor_name), std::move(result_name), delivery});
    return *this;
}

PipelineBuilder &PipelineBuilder::setModelOutputMode(const ModelOutputMode mode)
{
    if (mode != ModelOutputMode::All && mode != ModelOutputMode::ExplicitOnly)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unsupported pipeline model output mode");
    }
    if (mode == ModelOutputMode::All && !model_outputs_.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "ModelOutputMode::All conflicts with explicit addModelOutput() bindings");
    }
    model_output_mode_          = mode;
    model_output_mode_explicit_ = true;
    return *this;
}

PipelineBuilder &PipelineBuilder::addModelOutput(std::string engine_tensor_name, std::string result_name)
{
    if (engine_tensor_name.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Pipeline model output tensor name must not be empty");
    }
    if (isModelTensor(engine_tensor_name) || isResultTensor(engine_tensor_name))
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Pipeline model output must use bare engine tensor name: %s", engine_tensor_name.c_str());
    }
    if (model_output_mode_explicit_ && model_output_mode_ == ModelOutputMode::All)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "addModelOutput() conflicts with explicit ModelOutputMode::All");
    }
    if (result_name.empty())
    {
        result_name = engine_tensor_name;
    }
    for (const auto &existing : model_outputs_)
    {
        if (existing.engine_tensor_name == engine_tensor_name)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Duplicate pipeline model output tensor: %s",
                                 engine_tensor_name.c_str());
        }
        if (existing.result_name == result_name)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Duplicate pipeline model output result name: %s",
                                 result_name.c_str());
        }
    }
    model_output_mode_ = ModelOutputMode::ExplicitOnly;
    model_outputs_.push_back({std::move(engine_tensor_name), std::move(result_name)});
    return *this;
}

PipelineBuilder &PipelineBuilder::setModelInput(std::string tensor_name)
{
    if (tensor_name.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Pipeline model input tensor name must not be empty");
    }
    model_input_ = tensor_name;
    model_inputs_.clear();
    model_inputs_.emplace_back(std::move(tensor_name), std::string{});
    return *this;
}

PipelineBuilder &PipelineBuilder::bindModelInput(std::string tensor_name, std::string engine_tensor_name)
{
    if (tensor_name.empty() || engine_tensor_name.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Pipeline and TensorRT input names must not be empty");
    }
    if (model_input_.empty())
    {
        model_input_ = tensor_name;
    }
    model_inputs_.emplace_back(std::move(tensor_name), std::move(engine_tensor_name));
    return *this;
}

std::shared_ptr<const PipelinePlan> PipelineBuilder::build(std::shared_ptr<OperatorRegistry> registry) const
{
    if (!registry)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Pipeline requires an OperatorRegistry");
    }
    std::vector<PipelinePlan::ModelInputBinding> model_inputs;
    if (model_inputs_.empty())
    {
        model_inputs.push_back({model_input_, {}});
    }
    else
    {
        model_inputs.reserve(model_inputs_.size());
        for (const auto &[tensor_name, engine_tensor_name] : model_inputs_)
        {
            model_inputs.push_back({tensor_name, engine_tensor_name});
        }
    }
    if (model_input_.empty() || model_inputs.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Pipeline model input tensor is not declared");
    }
    std::unordered_map<std::string, bool> bound_pipeline_tensors;
    std::unordered_map<std::string, bool> bound_engine_tensors;
    std::optional<MemoryKind>             model_input_memory_kind;
    for (const auto &binding : model_inputs)
    {
        const auto model_input = tensors_.find(binding.tensor_name);
        if (model_input == tensors_.end())
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Pipeline model input tensor is not declared: %s",
                                 binding.tensor_name.c_str());
        }
        if (model_input->second.memory_kind != MemoryKind::DEVICE
            && model_input->second.memory_kind != MemoryKind::HOST)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Pipeline model input must use host or device memory: %s",
                                 binding.tensor_name.c_str());
        }
        if (irt::dataTypeSize(model_input->second.data_type) == 0)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Pipeline model input has unsupported data type: %s",
                                 binding.tensor_name.c_str());
        }
        if (model_input_memory_kind.has_value() && *model_input_memory_kind != model_input->second.memory_kind)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "All pipeline model inputs must share the same memory kind");
        }
        model_input_memory_kind = model_input->second.memory_kind;
        if (!bound_pipeline_tensors.emplace(binding.tensor_name, true).second)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Pipeline model input is bound more than once: %s", binding.tensor_name.c_str());
        }
        if (!binding.engine_tensor_name.empty()
            && !bound_engine_tensors.emplace(binding.engine_tensor_name, true).second)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "TensorRT model input is bound more than once: %s",
                                 binding.engine_tensor_name.c_str());
        }
    }

    std::unordered_map<std::string, size_t> producer;
    for (size_t index = 0; index < nodes_.size(); ++index)
    {
        const auto &config = nodes_[index].config;
        for (const auto &input : config.inputs)
        {
            if (!isModelTensor(input) && !isResultTensor(input) && !tensors_.contains(input))
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Pipeline input tensor is not declared: %s",
                                     input.c_str());
            }
        }
        for (const auto &output : config.outputs)
        {
            if (isModelTensor(output) || isResultTensor(output) || !tensors_.contains(output))
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Pipeline output tensor is not declared: %s",
                                     output.c_str());
            }
            if (!producer.emplace(output, index).second)
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Pipeline tensor has multiple producers: %s",
                                     output.c_str());
            }
        }
    }

    std::vector<PipelinePlan::ResultBinding> results;
    results.reserve(results_.size());
    std::unordered_map<std::string, bool> result_names;
    std::unordered_set<std::string>       materialized_result_names;
    for (const auto &entry : results_)
    {
        const auto tensor = tensors_.find(entry.tensor_name);
        if (tensor == tensors_.end())
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Pipeline result tensor is not declared: %s",
                                 entry.tensor_name.c_str());
        }
        if (tensor->second.memory_kind != MemoryKind::DEVICE)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Pipeline result tensor must be a device tensor: %s", entry.tensor_name.c_str());
        }
        if (!producer.contains(entry.tensor_name))
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Pipeline result tensor must be produced by a pipeline node: %s",
                                 entry.tensor_name.c_str());
        }
        if (!result_names.emplace(entry.result_name, true).second)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Pipeline result name is duplicated: %s",
                                 entry.result_name.c_str());
        }
        if (entry.delivery == ResultDelivery::OutputAndPostprocess)
        {
            materialized_result_names.insert(entry.result_name);
        }
        results.push_back({entry.tensor_name, entry.result_name, entry.delivery});
    }

    std::vector<PipelinePlan::ModelOutputBinding> model_outputs;
    model_outputs.reserve(model_outputs_.size());
    std::unordered_set<std::string> model_output_engines;
    std::unordered_set<std::string> model_output_result_names;
    for (const auto &entry : model_outputs_)
    {
        if (!model_output_engines.insert(entry.engine_tensor_name).second)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Duplicate pipeline model output tensor: %s",
                                 entry.engine_tensor_name.c_str());
        }
        if (!model_output_result_names.insert(entry.result_name).second)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Duplicate pipeline model output result name: %s", entry.result_name.c_str());
        }
        if (materialized_result_names.contains(entry.result_name))
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Pipeline model output name '%s' conflicts with materialized pipeline result",
                                 entry.result_name.c_str());
        }
        model_outputs.push_back({entry.engine_tensor_name, entry.result_name});
    }

    std::vector<std::vector<size_t>> edges(nodes_.size());
    std::vector<size_t>              indegree(nodes_.size(), 0);
    for (size_t index = 0; index < nodes_.size(); ++index)
    {
        for (const auto &input : nodes_[index].config.inputs)
        {
            const auto found = producer.find(input);
            if (found != producer.end() && found->second != index)
            {
                edges[found->second].push_back(index);
                ++indegree[index];
            }
        }
    }

    std::vector<OperatorContract> contracts;
    contracts.reserve(nodes_.size());

    for (size_t index = 0; index < nodes_.size(); ++index)
    {
        const auto &node = nodes_[index];
        registry->validate(node.type, node.config);
        const auto sc = registry->contract(node.type);
        if (!sc.has_value())
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Pipeline operator %s has no registered static contract", node.type.c_str());
        }
        contracts.push_back(*sc);

        // An input/output name overlap is an explicit in-place operation. A
        // non-in-place contract must be rejected before any creator runs so
        // the graph cannot accidentally overwrite a live tensor.
        if (!sc->in_place)
        {
            for (const auto &input : node.config.inputs)
            {
                if (std::find(node.config.outputs.begin(), node.config.outputs.end(), input)
                    != node.config.outputs.end())
                {
                    throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                         "Operator '%s' aliases input/output tensor '%s' but is not in-place",
                                         node.type.c_str(), input.c_str());
                }
            }
        }
    }

    std::unordered_map<std::string, bool> result_name_map;
    for (const auto &binding : results)
    {
        result_name_map.emplace(binding.result_name, true);
    }
    for (size_t index = 0; index < nodes_.size(); ++index)
    {
        PipelinePlan::Node temp_node{nodes_[index].type, nodes_[index].config, contracts[index]};
        validateStageMemory(temp_node, tensors_, result_name_map);
    }

    // 前置检查 DAG 是否存在环，确保在实例化任何算子前拦截环结构
    {
        std::vector<size_t> indegree_check = indegree;
        std::vector<size_t> ready_check;
        for (size_t index = 0; index < indegree_check.size(); ++index)
        {
            if (indegree_check[index] == 0)
            {
                ready_check.push_back(index);
            }
        }
        size_t visited_nodes = 0;
        while (!ready_check.empty())
        {
            const size_t curr = ready_check.back();
            ready_check.pop_back();
            ++visited_nodes;
            for (const size_t next : edges[curr])
            {
                if (--indegree_check[next] == 0)
                {
                    ready_check.push_back(next);
                }
            }
        }
        if (visited_nodes != nodes_.size())
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Pipeline DAG contains cycles");
        }
    }

    std::vector<size_t> ready;
    for (size_t index = 0; index < indegree.size(); ++index)
    {
        if (indegree[index] == 0)
        {
            ready.push_back(index);
        }
    }

    std::vector<size_t> sorted_indices;
    sorted_indices.reserve(nodes_.size());
    int previous_stage = -1;
    while (!ready.empty())
    {
        const auto found = std::min_element(ready.begin(), ready.end(),
                                            [&contracts](const size_t lhs, const size_t rhs)
                                            {
                                                const int lhs_stage = stageOrder(contracts[lhs].stage);
                                                const int rhs_stage = stageOrder(contracts[rhs].stage);
                                                return lhs_stage == rhs_stage ? lhs < rhs : lhs_stage < rhs_stage;
                                            });
        const size_t index = *found;
        ready.erase(found);

        const auto &contract = contracts[index];
        if (stageOrder(contract.stage) < previous_stage)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Pipeline DAG crosses execution stages backwards; declare transfers explicitly");
        }
        previous_stage = stageOrder(contract.stage);
        sorted_indices.push_back(index);

        for (const size_t next : edges[index])
        {
            if (--indegree[next] == 0)
            {
                ready.push_back(next);
            }
        }
    }
    if (sorted_indices.size() != nodes_.size())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Pipeline graph contains a cycle");
    }

    std::vector<PipelinePlan::Node> sorted;
    sorted.reserve(sorted_indices.size());
    std::unordered_set<std::string> cpu_consumed_model_outputs;
    std::unordered_set<std::string> cpu_consumed_results;
    std::unordered_set<std::string> postprocess_tensors;
    bool                            has_cpu_postprocess = false;
    for (const size_t index : sorted_indices)
    {
        const auto &node = nodes_[index];
        sorted.push_back({node.type, node.config, contracts[index]});
        if (contracts[index].stage == PipelineStage::CPU_POSTPROCESS)
        {
            has_cpu_postprocess = true;
            for (const auto &input : node.config.inputs)
            {
                if (isModelTensor(input))
                {
                    const std::string name = input.substr(std::string("model.").size());
                    if (name.empty())
                    {
                        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                             "Pipeline model output tensor name must not be empty");
                    }
                    cpu_consumed_model_outputs.insert(name);
                }
                else if (isResultTensor(input))
                {
                    cpu_consumed_results.insert(input.substr(std::string("result.").size()));
                }
                else
                {
                    const auto prod = producer.find(input);
                    if (prod == producer.end() || contracts[prod->second].stage != PipelineStage::CPU_POSTPROCESS)
                    {
                        throw irt::Exception(
                            irt::Status::ERROR_INVALID_ARGUMENT,
                            "CPU postprocess input '%s' must be produced by a CPU_POSTPROCESS node, model.*, or result.*",
                            input.c_str());
                    }
                    postprocess_tensors.insert(input);
                }
            }
            for (const auto &output : node.config.outputs)
            {
                postprocess_tensors.insert(output);
            }
        }
    }

    for (const auto &binding : results)
    {
        if (binding.delivery == ResultDelivery::PostprocessOnly && !cpu_consumed_results.contains(binding.result_name))
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "PostprocessOnly pipeline result '%s' is not consumed by any CPU_POSTPROCESS node",
                                 binding.result_name.c_str());
        }
    }
    const bool consumes_model = std::any_of(sorted.begin(), sorted.end(), [](const auto &node) {
        return std::any_of(node.config.inputs.begin(), node.config.inputs.end(), isModelTensor);
    });
    const auto output_mode = !model_output_mode_explicit_ && !results.empty() && consumes_model
                                 ? ModelOutputMode::ExplicitOnly : model_output_mode_;
    if (output_mode == ModelOutputMode::ExplicitOnly && model_outputs.empty()
        && materialized_result_names.empty() && !has_cpu_postprocess)
    {
        throw irt::Exception(
            irt::Status::ERROR_INVALID_ARGUMENT,
            "ExplicitOnly pipeline must declare at least one model output, materialized result, or CPU_POSTPROCESS node");
    }

    registry->freeze();
    return std::shared_ptr<const PipelinePlan>(new PipelinePlan(
        std::move(registry), tensors_, std::move(sorted), std::move(results), output_mode,
        std::move(model_outputs), std::move(cpu_consumed_model_outputs), std::move(postprocess_tensors),
        model_input_, std::move(model_inputs)));
}

PipelinePlan::PipelinePlan(std::shared_ptr<const OperatorRegistry>     registry,
                           std::unordered_map<std::string, TensorDesc> tensors, std::vector<Node> nodes,
                           std::vector<ResultBinding> results, const ModelOutputMode model_output_mode,
                           std::vector<ModelOutputBinding> model_outputs,
                           std::unordered_set<std::string> cpu_consumed_model_outputs,
                           std::unordered_set<std::string> postprocess_tensors, std::string model_input,
                           std::vector<ModelInputBinding> model_inputs)
    : registry_(std::move(registry))
    , tensors_(std::move(tensors))
    , nodes_(std::move(nodes))
    , results_(std::move(results))
    , model_output_mode_(model_output_mode)
    , model_outputs_(std::move(model_outputs))
    , cpu_consumed_model_outputs_(std::move(cpu_consumed_model_outputs))
    , postprocess_tensors_(std::move(postprocess_tensors))
    , model_input_(std::move(model_input))
    , model_inputs_(std::move(model_inputs))
{
    std::unordered_set<std::string> prepared;
    for (const auto &node : nodes_)
    {
        if (node.contract.stage < PipelineStage::CUDA_POSTPROCESS)
            prepared.insert(node.config.outputs.begin(), node.config.outputs.end());
        else
            for (const auto &name : node.config.inputs)
                if (prepared.contains(name)) accepts_prepared_inputs_ = false;
    }
    for (const auto &result : results_)
        if (prepared.contains(result.tensor_name)) accepts_prepared_inputs_ = false;
}

const std::unordered_map<std::string, TensorDesc> &PipelinePlan::tensors() const noexcept
{
    return tensors_;
}

const std::vector<PipelinePlan::Node> &PipelinePlan::nodes() const noexcept
{
    return nodes_;
}

const std::vector<PipelinePlan::ResultBinding> &PipelinePlan::results() const noexcept
{
    return results_;
}

ModelOutputMode PipelinePlan::modelOutputMode() const noexcept
{
    return model_output_mode_;
}

const std::vector<PipelinePlan::ModelOutputBinding> &PipelinePlan::modelOutputs() const noexcept
{
    return model_outputs_;
}

const std::unordered_set<std::string> &PipelinePlan::cpuConsumedModelOutputs() const noexcept
{
    return cpu_consumed_model_outputs_;
}

const std::unordered_set<std::string> &PipelinePlan::postprocessTensors() const noexcept
{
    return postprocess_tensors_;
}

const std::string &PipelinePlan::modelInput() const noexcept
{
    return model_input_;
}

const std::vector<PipelinePlan::ModelInputBinding> &PipelinePlan::modelInputs() const noexcept
{
    return model_inputs_;
}

std::vector<std::unique_ptr<IOperator>> PipelinePlan::createOperators() const
{
    std::vector<std::unique_ptr<IOperator>> operators;
    operators.reserve(nodes_.size());
    for (const auto &node : nodes_)
    {
        auto op = registry_->create(node.type, node.config);
        if (!sameContract(op->contract(), node.contract))
        {
            throw irt::Exception(irt::Status::INVALID_OPERATION,
                                 "Pipeline operator '%s' returned a contract different from its registry declaration",
                                 node.type.c_str());
        }
        op->prepareScratch(node.contract.scratch_bytes);
        op->prepare();
        operators.push_back(std::move(op));
    }
    return operators;
}

} // namespace irt::engine
