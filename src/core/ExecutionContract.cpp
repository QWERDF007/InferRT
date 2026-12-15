#include <inferrt/core/ExecutionContract.hpp>

#include <unordered_map>
#include <unordered_set>

namespace irt {

namespace {

bool matchesExecutionShape(const BufferView &view, const Shape &declared_shape)
{
    const auto &buffer_shape = view.desc.shape;
    if (buffer_shape.empty() || declared_shape.empty())
    {
        return false;
    }

    const auto matches_dimensions = [](const Shape &buffer, const Shape &declared, const size_t buffer_offset)
    {
        for (size_t index = 0; index < buffer.rank(); ++index)
        {
            const auto buffer_dimension   = buffer[index];
            const auto declared_dimension = declared[index + buffer_offset];
            if (buffer_dimension <= 0
                || (declared_dimension >= 0 && declared_dimension != buffer_dimension))
            {
                return false;
            }
        }
        return true;
    };

    if (buffer_shape.rank() == declared_shape.rank())
    {
        return matches_dimensions(buffer_shape, declared_shape, 0);
    }

    // BufferView may describe one request while TensorInfo describes the
    // complete runtime batch.  The batch dimension is therefore omitted from
    // the view, but all remaining dimensions still follow the declaration.
    if (declared_shape.rank() == buffer_shape.rank() + 1)
    {
        const bool batch_ok = declared_shape[0] < 0
                           || (declared_shape[0] > 0 && declared_shape[0] <= view.capacity_batch);
        return batch_ok && matches_dimensions(buffer_shape, declared_shape, 1);
    }

    return false;
}

} // namespace

std::vector<BufferView> normalizeExecutionBuffers(const std::span<const BufferView> buffers,
                                                  const std::span<const TensorInfo> inputs,
                                                  const std::span<const TensorInfo> outputs)
{
    const size_t expected_count = checkedSizeAdd(inputs.size(), outputs.size(), "Execution binding count");
    if (buffers.size() != expected_count)
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                             "Expected %zu execution buffers (%zu inputs and %zu outputs), got %zu", expected_count,
                             inputs.size(), outputs.size(), buffers.size());
    }

    std::unordered_map<std::string, size_t> expected_indices;
    expected_indices.reserve(expected_count);
    std::vector<const TensorInfo *> expected_infos;
    expected_infos.reserve(expected_count);

    const auto append_expected = [&](const std::span<const TensorInfo> infos, const TensorIOMode mode)
    {
        for (const auto &info : infos)
        {
            if (info.name.empty() || info.mode != mode)
            {
                throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                                     "Execution descriptor has an invalid tensor name or I/O mode");
            }
            if (!expected_indices.emplace(info.name, expected_infos.size()).second)
            {
                throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                                     "Duplicate execution tensor descriptor: %s", info.name.c_str());
            }
            expected_infos.push_back(&info);
        }
    };
    append_expected(inputs, TensorIOMode::Input);
    append_expected(outputs, TensorIOMode::Output);

    std::vector<BufferView> normalized(expected_count);
    std::unordered_set<std::string> seen_names;
    seen_names.reserve(buffers.size());
    for (const auto &buffer : buffers)
    {
        if (buffer.tensor_name.empty())
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                                 "Execution buffer must carry a tensor name");
        }
        const auto expected_it = expected_indices.find(buffer.tensor_name);
        if (expected_it == expected_indices.end())
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                                 "Unexpected execution tensor buffer: %s", buffer.tensor_name.c_str());
        }
        if (!seen_names.emplace(buffer.tensor_name).second)
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                                 "Duplicate execution tensor buffer: %s", buffer.tensor_name.c_str());
        }

        const auto &expected = *expected_infos[expected_it->second];
        if (buffer.data == nullptr || buffer.bytes_per_request == 0 || buffer.capacity_batch <= 0)
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                                 "Execution buffer is incomplete: %s", buffer.tensor_name.c_str());
        }
        if (buffer.desc.memory_kind != expected.desc.memory_kind)
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                                 "Execution buffer memory kind mismatch: %s", buffer.tensor_name.c_str());
        }
        if (buffer.desc.layout == TensorLayout::RawBytes)
        {
            if (buffer.desc.data_type != TensorDataType::U8 || buffer.desc.shape.rank() != 1
                || buffer.capacity_batch != 1 || buffer.desc.shape[0] <= 0
                || buffer.desc.byteSize() != buffer.bytes_per_request)
                throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid raw allocation: %s", buffer.tensor_name.c_str());
        }
        else
        {
            if (buffer.desc.data_type != expected.desc.data_type)
            {
                throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                                     "Execution buffer data type mismatch: %s", buffer.tensor_name.c_str());
            }
            // Engine represents a scalar per request as [1] plus a separate batch capacity.
            const bool scalar_batch = expected.desc.shape.rank() == 1 && buffer.desc.shape.rank() == 1
                                   && buffer.desc.shape[0] == 1 && expected.desc.shape[0] > 0
                                   && buffer.capacity_batch >= expected.desc.shape[0];
            if (!scalar_batch && !matchesExecutionShape(buffer, expected.desc.shape))
            {
                throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                                     "Execution buffer shape mismatch: %s", buffer.tensor_name.c_str());
            }
        }

        const size_t available_bytes = buffer.byteSize();
        if (!expected.desc.shape.isDynamic())
        {
            const size_t required_bytes = expected.desc.byteSize();
            if (available_bytes < required_bytes)
            {
                throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                                     "Execution buffer is too small: %s, required=%zu, available=%zu",
                                     buffer.tensor_name.c_str(), required_bytes, available_bytes);
            }
        }
        normalized[expected_it->second] = buffer;
    }

    if (seen_names.size() != expected_count)
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                             "Execution buffer set does not cover every declared tensor");
    }
    return normalized;
}

std::string formatExecutionSummary(const ExecutionSummary &summary, std::string_view feature,
                                   std::string_view transfer, std::string_view cache_key)
{
    const auto field = [](std::string_view v) -> std::string_view { return v.empty() ? "unknown" : v; };
    std::string out = "model=";
    out.append(field(summary.model_name));
    if (!feature.empty())
    {
        out += " feature=";
        out.append(feature);
    }
    out += " runtime=";
    out.append(field(summary.runtime));
    out += " device=";
    out.append(field(summary.device));
    out += " precision=";
    out.append(field(summary.requested_precision));
    out.push_back('/');
    out.append(field(summary.verified_precision));
    out += " input=" + std::to_string(summary.input_width) + "x" + std::to_string(summary.input_height);
    out += " max_batch=" + std::to_string(summary.max_batch);
    out += " preprocess=";
    out.append(field(summary.preprocess_backend));
    if (!transfer.empty())
    {
        out += " transfer=";
        out.append(transfer);
    }
    out.push_back(' ');
    out.append(cache_key.empty() ? std::string_view("cache") : cache_key);
    out.push_back('=');
    out.append(field(summary.cache_identity));
    out += " workspace=";
    out += summary.workspace_bytes ? std::to_string(*summary.workspace_bytes) : std::string("unknown");
    return out;
}

IExecutionDescriptor::~IExecutionDescriptor() = default;
IExecutionPlan::~IExecutionPlan() = default;
IExecutableModel::~IExecutableModel() = default;
ITensorRuntimeSession::~ITensorRuntimeSession() = default;

} // namespace irt
