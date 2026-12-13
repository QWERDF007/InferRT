#include "TRTUtils.hpp"
#include "TRTLogging.hpp"
#include "TensorRTLogScope.hpp"

#include <inferrt/core/Exception.hpp>
#include <inferrt/core/Tensor.hpp>

#include <cstdint>
#include <fstream>
#include <limits>
#include <memory>

namespace irt::model {

namespace internal {

namespace {
thread_local TensorRTLogScope *current_log = nullptr;
}

class TensorRTLogScope::Router final : public nvinfer1::ILogger
{
public:
    void log(Severity severity, const char *message) noexcept override
    {
        const char *text = message ? message : "";
        if (current_log && current_log->sink_)
            return current_log->sink_->log(severity, text);
        if (current_log && severity <= Severity::kERROR)
        {
            try
            {
                current_log->error_ = text;
            }
            catch (...)
            {
                // No exceptions may cross the TensorRT callback boundary.
            }
        }
        else
            fallback_.log(severity, text);
    }

private:
    TRTLogger fallback_{"TensorRT"};
};

TensorRTLogScope::TensorRTLogScope(nvinfer1::ILogger *sink) noexcept
    : previous_(current_log), sink_(sink)
{
    current_log = this;
}

TensorRTLogScope::~TensorRTLogScope()
{
    current_log = previous_;
}

nvinfer1::ILogger &TensorRTLogScope::logger()
{
    static Router router;
    return router;
}

} // namespace internal

namespace priv {

std::vector<char> readBinaryFile(const std::string &file)
{
    std::ifstream input(file, std::ios::binary);
    if (!input.is_open())
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "Failed to open binary file: %s", file.c_str());
    }

    input.seekg(0, std::ios::end);
    const auto file_size = input.tellg();
    if (file_size <= 0
        || static_cast<std::uintmax_t>(file_size) > static_cast<std::uintmax_t>((std::numeric_limits<size_t>::max)())
        || static_cast<std::uintmax_t>(file_size)
               > static_cast<std::uintmax_t>((std::numeric_limits<std::streamsize>::max)()))
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "Binary file is empty or too large: %s", file.c_str());
    }
    input.seekg(0, std::ios::beg);
    if (!input)
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "Failed to seek binary file: %s", file.c_str());
    }

    const auto byte_count = static_cast<size_t>(file_size);
    std::vector<char> data(byte_count);
    input.read(data.data(), static_cast<std::streamsize>(byte_count));
    if (input.gcount() != static_cast<std::streamsize>(byte_count))
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "Failed to read binary file: %s", file.c_str());
    }
    return data;
}

std::shared_ptr<nvinfer1::ICudaEngine> deserializeCudaEngine(const void *data, const size_t byte_count,
                                                             nvinfer1::ILogger &logger)
{
    if (data == nullptr || byte_count == 0)
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "Serialized TensorRT engine is empty");
    }

    internal::TensorRTLogScope log(&logger);
    auto runtime = std::unique_ptr<nvinfer1::IRuntime>(nvinfer1::createInferRuntime(log.logger()));
    if (!runtime)
    {
        throw irt::Exception(Status::ERROR_INTERNAL, "Failed to create InferRuntime");
    }

    auto engine = runtime->deserializeCudaEngine(data, byte_count);
    if (!engine)
    {
        throw irt::Exception(Status::ERROR_INTERNAL, "Failed to deserialize CUDA engine");
    }
    // Sessions can outlive the model. Destroy the engine before its originating runtime.
    return std::shared_ptr<nvinfer1::ICudaEngine>(
        engine, [owner = std::move(runtime)](nvinfer1::ICudaEngine *value) mutable {
            delete value;
            owner.reset();
        });
}

std::unique_ptr<nvinfer1::IExecutionContext>
createTensorRTExecutionContext(const std::shared_ptr<nvinfer1::ICudaEngine> &engine, bool allocate_workspace)
{
    if (!engine)
    {
        throw irt::Exception(Status::INVALID_OPERATION, "TensorRT engine is not initialized");
    }

#if NV_TENSORRT_MAJOR >= 10
    auto context = std::unique_ptr<nvinfer1::IExecutionContext>(engine->createExecutionContext(
        allocate_workspace ? nvinfer1::ExecutionContextAllocationStrategy::kSTATIC
                           : nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED));
#else
    auto context = std::unique_ptr<nvinfer1::IExecutionContext>(allocate_workspace ? engine->createExecutionContext()
                                                            : engine->createExecutionContextWithoutDeviceMemory());
#endif
    if (!context)
    {
        throw irt::Exception(Status::ERROR_INTERNAL, "Failed to create execution context");
    }
    return context;
}

} // namespace priv

size_t elementCount(const nvinfer1::Dims &dims)
{
    if (dims.nbDims < 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Tensor shape has negative rank: %d", dims.nbDims);
    }
    size_t count = 1;
    for (int i = 0; i < dims.nbDims; ++i)
    {
        if (dims.d[i] <= 0)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Tensor shape contains non-positive dimension: %d", dims.d[i]);
        }
        const size_t dim = static_cast<size_t>(dims.d[i]);
        if (dim > 0 && count > std::numeric_limits<size_t>::max() / dim)
        {
            throw irt::Exception(irt::Status::ERROR_OUT_OF_MEMORY, "Tensor element count calculation overflows size_t");
        }
        count *= dim;
    }
    return count;
}

size_t elementSize(nvinfer1::DataType data_type)
{
    switch (data_type)
    {
    case nvinfer1::DataType::kFLOAT:
    case nvinfer1::DataType::kINT32:
        return 4;
    case nvinfer1::DataType::kHALF:
        return 2;
    case nvinfer1::DataType::kINT8:
    case nvinfer1::DataType::kBOOL:
    case nvinfer1::DataType::kUINT8:
        return 1;
    case nvinfer1::DataType::kINT64:
        return 8;
    default:
        throw irt::Exception(irt::Status::ERROR_NOT_IMPLEMENTED, "Unsupported TensorRT data type");
    }
}

size_t dataTypeSize(nvinfer1::DataType data_type)
{
    return elementSize(data_type);
}

std::string dataTypeToString(nvinfer1::DataType data_type)
{
    switch (data_type)
    {
    case nvinfer1::DataType::kFLOAT:
        return "float32";
    case nvinfer1::DataType::kHALF:
        return "float16";
    case nvinfer1::DataType::kINT8:
        return "int8";
    case nvinfer1::DataType::kUINT8:
        return "uint8";
    case nvinfer1::DataType::kINT32:
        return "int32";
    case nvinfer1::DataType::kINT64:
        return "int64";
    case nvinfer1::DataType::kBOOL:
        return "bool";
    default:
        return "unknown";
    }
}

std::string dimsToCsv(const nvinfer1::Dims &dims)
{
    std::string result;
    for (int i = 0; i < dims.nbDims; ++i)
    {
        if (i > 0)
        {
            result += ",";
        }
        result += std::to_string(dims.d[i]);
    }
    return result;
}

std::string dimsToString(const nvinfer1::Dims &dims)
{
    std::string result = "[";
    for (int i = 0; i < dims.nbDims; ++i)
    {
        if (i > 0)
        {
            result += ", ";
        }
        result += std::to_string(dims.d[i]);
    }
    result += "]";
    return result;
}

void checkCuda(cudaError_t status, const char *op)
{
    if (status != cudaSuccess)
    {
        const auto error_status = status == cudaErrorMemoryAllocation ? irt::Status::ERROR_OUT_OF_MEMORY
                                                                       : irt::Status::ERROR_INTERNAL;
        throw irt::Exception(error_status, "%s failed: %s", op, cudaGetErrorString(status));
    }
}

void setCudaDevice(int device_id)
{
    if (device_id < 0)
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "CUDA device id must be non-negative, got %d", device_id);
    }
    checkCuda(cudaSetDevice(device_id), "cudaSetDevice");
}

} // namespace irt::model
