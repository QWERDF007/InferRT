#pragma once

#include "EngineRuntimePlan.hpp"
#include "../../internal/CudaDeviceScope.hpp"

#include <cuda_runtime_api.h>
#include <inferrt/core/Exception.hpp>
#include <inferrt/engine/InferenceEngine.hpp>
#include <inferrt/engine/Pipeline.hpp>
#include <inferrt/model/Buffers.hpp>
#include <inferrt/model/Utils.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace irt::engine::priv {

inline std::exception_ptr cancelledError()
{
    return std::make_exception_ptr(
        irt::Exception(irt::Status::INVALID_OPERATION, "Inference request was cancelled"));
}

inline std::exception_ptr timeoutError()
{
    return std::make_exception_ptr(irt::Exception(irt::Status::NOT_READY, "Inference request deadline expired"));
}

inline std::exception_ptr droppedError()
{
    return std::make_exception_ptr(irt::Exception(irt::Status::NOT_READY, "Inference request was dropped"));
}

inline constexpr size_t kDeviceAlignment = 256;

inline size_t alignDeviceOffset(const size_t value)
{
    const auto aligned = irt::checkedSizeAdd(value, kDeviceAlignment - 1, "Device arena alignment");
    return aligned & ~(kDeviceAlignment - 1);
}

inline uint64_t elapsedMicroseconds(const std::chrono::steady_clock::time_point begin,
                                    const std::chrono::steady_clock::time_point end)
{
    if (begin == std::chrono::steady_clock::time_point{} || end < begin)
    {
        return 0;
    }
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(end - begin).count());
}

inline void recordLatency(StageLatencySnapshot &snapshot, const uint64_t microseconds)
{
    ++snapshot.samples;
    snapshot.total_microseconds += microseconds;
    snapshot.max_microseconds = std::max(snapshot.max_microseconds, microseconds);

    size_t   bucket = 0;
    uint64_t limit  = 1;
    while (bucket + 1 < snapshot.histogram.size() && microseconds > limit)
    {
        limit *= 10;
        ++bucket;
    }
    ++snapshot.histogram[bucket];
}

inline bool isFatalCudaError(const cudaError_t error)
{
    return error == cudaErrorContextIsDestroyed || error == cudaErrorIllegalAddress || error == cudaErrorLaunchFailure;
}

/**
 * @brief 将流水线中声明的单请求或含 batch 维度的输入形状解析为指定 batch 大小的运行时形状。
 *
 * 支持任意秩张量（1D/2D/3D/4D 及更高维）：
 * - 若 ``pipeline_desc.shape.rank() == declared_shape.rank()``，替换第 0 维为 ``batch``；
 * - 若 ``pipeline_desc.shape.rank() + 1 == declared_shape.rank()``，在第 0 维前置 ``batch``。
 */
inline irt::Shape resolveBatchedInputShape(const irt::TensorDesc &pipeline_desc, const irt::Shape &declared_shape,
                                           const int batch, const std::string &tensor_name)
{
    if (batch <= 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Execution batch must be positive for input tensor: %s", tensor_name.c_str());
    }
    if (pipeline_desc.shape.empty() || declared_shape.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Input tensor shape must not be empty: %s", tensor_name.c_str());
    }

    irt::Shape resolved;
    if (pipeline_desc.shape.rank() == declared_shape.rank())
    {
        if (pipeline_desc.shape[0] == 1)
        {
            if (declared_shape[0] >= 0 && declared_shape[0] != static_cast<int64_t>(batch))
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                     "Pipeline input '%s' batch %d does not match runtime declared batch %lld",
                                     tensor_name.c_str(), batch, static_cast<long long>(declared_shape[0]));
            }
            resolved    = pipeline_desc.shape;
            resolved[0] = static_cast<int64_t>(batch);
        }
        else if (batch == 1 && (declared_shape[0] < 0 || declared_shape[0] == pipeline_desc.shape[0]))
        {
            resolved = pipeline_desc.shape;
        }
        else
        {
            throw irt::Exception(
                irt::Status::ERROR_INVALID_ARGUMENT,
                "Pipeline input '%s' with matching rank must have leading dim 1 for batched execution (got %lld)",
                tensor_name.c_str(), static_cast<long long>(pipeline_desc.shape[0]));
        }
    }
    else if (pipeline_desc.shape.rank() + 1U == declared_shape.rank())
    {
        if (declared_shape[0] >= 0 && declared_shape[0] != static_cast<int64_t>(batch))
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Pipeline input '%s' batch %d does not match runtime declared batch %lld",
                                 tensor_name.c_str(), batch, static_cast<long long>(declared_shape[0]));
        }
        resolved.dims.reserve(declared_shape.rank());
        resolved.dims.push_back(static_cast<int64_t>(batch));
        resolved.dims.insert(resolved.dims.end(), pipeline_desc.shape.dims.begin(), pipeline_desc.shape.dims.end());
    }
    else
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Pipeline input '%s' rank %zu is incompatible with runtime declared rank %zu",
                             tensor_name.c_str(), pipeline_desc.shape.rank(), declared_shape.rank());
    }

    for (size_t dim = 1; dim < resolved.rank(); ++dim)
    {
        if (resolved[dim] <= 0
            || (declared_shape[dim] >= 0 && declared_shape[dim] != resolved[dim]))
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Pipeline input '%s' dim[%zu]=%lld does not match runtime declared dim=%lld",
                                 tensor_name.c_str(), dim, static_cast<long long>(resolved[dim]),
                                 static_cast<long long>(declared_shape[dim]));
        }
    }
    (void)resolved.elementCount();
    return resolved;
}

/**
 * @brief 规范化单请求输入缓冲视图，确保含显式前导 1 维的描述符在任意 batch 下通过后端形状校验。
 */
inline irt::BufferView normalizeRuntimeInputView(irt::BufferView view, const irt::Shape &declared_shape,
                                                 const std::string &runtime_name)
{
    view.tensor_name = runtime_name;
    if (view.desc.shape.rank() == declared_shape.rank() && view.desc.shape.rank() > 1U && view.desc.shape[0] == 1)
    {
        view.desc.shape = irt::Shape{
            std::vector<int64_t>(view.desc.shape.dims.begin() + 1, view.desc.shape.dims.end())};
        if (view.desc.layout == irt::TensorLayout::NHWC)
        {
            view.desc.layout = irt::TensorLayout::HWC;
        }
        else if (view.desc.layout != irt::TensorLayout::NCHW && view.desc.layout != irt::TensorLayout::Opaque)
        {
            view.desc.layout = irt::TensorLayout::Opaque;
        }
    }
    return view;
}

/**
 * @brief 将后端输出张量的批运行时形状拆解为单请求真实形状。
 *
 * - 当 ``runtime_shape[0] == execution_batch`` 时剥离第 0 维（1D ``[B]`` 映射为 ``{1}``）；
 * - 当 ``execution_batch == 1`` 且第 0 维非 1（静态非批维输出）时完整保留 ``runtime_shape``；
 * - 当 ``execution_batch > 1`` 且第 0 维不等于 ``execution_batch`` 时报错拦截，避免静默错位切片。
 */
inline irt::Shape resolvePerRequestOutputShape(const irt::Shape &runtime_shape, const int execution_batch,
                                               const std::string &tensor_name)
{
    if (execution_batch <= 0 || runtime_shape.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Output tensor shape or execution batch is invalid: %s", tensor_name.c_str());
    }
    (void)runtime_shape.elementCount();

    if (runtime_shape[0] == static_cast<int64_t>(execution_batch))
    {
        if (runtime_shape.rank() == 1U)
        {
            return irt::Shape{1};
        }
        return irt::Shape{std::vector<int64_t>(runtime_shape.dims.begin() + 1, runtime_shape.dims.end())};
    }

    if (execution_batch == 1)
    {
        return runtime_shape;
    }

    throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                         "Output tensor '%s' leading dimension (%lld) does not match execution batch (%d)",
                         tensor_name.c_str(), static_cast<long long>(runtime_shape[0]), execution_batch);
}

/**
 * Owns one device arena and the stream used to retire it.
 *
 * The arena is deliberately a small private module: callers receive only a
 * stable byte pointer while allocation, device affinity and asynchronous
 * destruction stay in one RAII owner.  This keeps startup rollback and Slot
 * destruction identical and prevents a raw CUDA allocation from escaping.
 */
class DeviceArena final
{
public:
    DeviceArena() = default;
    ~DeviceArena() noexcept { reset(); }

    DeviceArena(const DeviceArena &)            = delete;
    DeviceArena &operator=(const DeviceArena &) = delete;

    DeviceArena(DeviceArena &&other) noexcept
        : data_(other.data_)
        , bytes_(other.bytes_)
        , device_id_(other.device_id_)
        , stream_(other.stream_)
    {
        other.data_      = nullptr;
        other.bytes_     = 0;
        other.device_id_ = -1;
        other.stream_    = nullptr;
    }

    DeviceArena &operator=(DeviceArena &&other) noexcept
    {
        if (this != &other)
        {
            reset();
            data_      = other.data_;
            bytes_     = other.bytes_;
            device_id_ = other.device_id_;
            stream_    = other.stream_;
            other.data_      = nullptr;
            other.bytes_     = 0;
            other.device_id_ = -1;
            other.stream_    = nullptr;
        }
        return *this;
    }

    void allocate(const size_t bytes, const int device_id, cudaStream_t stream)
    {
        if (bytes == 0 || device_id < 0 || stream == nullptr)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "DeviceArena requires positive bytes, a non-negative device and a stream");
        }
        reset();

        int previous_device = -1;
        irt::model::checkCuda(cudaGetDevice(&previous_device), "cudaGetDevice(DeviceArena)");
        irt::model::checkCuda(cudaSetDevice(device_id), "cudaSetDevice(DeviceArena)");

        void *candidate = nullptr;
        const auto allocation_status = cudaMallocAsync(&candidate, bytes, stream);
        if (allocation_status != cudaSuccess)
        {
            (void)cudaSetDevice(previous_device);
            throw irt::Exception(irt::Status::ERROR_OUT_OF_MEMORY,
                                 "cudaMallocAsync(DeviceArena) failed for %zu bytes: %s", bytes,
                                 cudaGetErrorString(allocation_status));
        }
        const auto sync_status = cudaStreamSynchronize(stream);
        if (sync_status != cudaSuccess)
        {
            (void)cudaFreeAsync(candidate, stream);
            (void)cudaStreamSynchronize(stream);
            (void)cudaSetDevice(previous_device);
            throw irt::Exception(irt::Status::ERROR_INTERNAL,
                                 "cudaStreamSynchronize(DeviceArena) failed: %s", cudaGetErrorString(sync_status));
        }

        data_      = candidate;
        bytes_     = bytes;
        device_id_ = device_id;
        stream_    = stream;
        (void)cudaSetDevice(previous_device);
    }

    void reset() noexcept
    {
        if (data_ == nullptr)
        {
            return;
        }
        int previous_device = -1;
        if (cudaGetDevice(&previous_device) == cudaSuccess && device_id_ >= 0)
        {
            (void)cudaSetDevice(device_id_);
        }
        if (stream_ != nullptr)
        {
            (void)cudaFreeAsync(data_, stream_);
            (void)cudaStreamSynchronize(stream_);
        }
        else
        {
            (void)cudaFree(data_);
        }
        if (previous_device >= 0)
        {
            (void)cudaSetDevice(previous_device);
        }
        data_      = nullptr;
        bytes_     = 0;
        device_id_ = -1;
        stream_    = nullptr;
    }

    [[nodiscard]] void *data() const noexcept { return data_; }
    [[nodiscard]] size_t size() const noexcept { return bytes_; }
    [[nodiscard]] int deviceId() const noexcept { return device_id_; }
    [[nodiscard]] cudaStream_t stream() const noexcept { return stream_; }

private:
    void          *data_{nullptr};
    size_t         bytes_{0};
    int            device_id_{-1};
    cudaStream_t   stream_{nullptr};
};

enum class FailureKind
{
    Failed,
    Cancelled,
    TimedOut,
    Dropped,
};

inline std::exception_ptr failedError()
{
    return std::make_exception_ptr(irt::Exception(irt::Status::INVALID_OPERATION, "Inference engine failed"));
}

struct Request
{
    uint64_t                              id{0};
    cv::Mat                               image;
    std::chrono::steady_clock::time_point submitted;
    std::chrono::steady_clock::time_point deadline{std::chrono::steady_clock::time_point::max()};
    std::promise<InferenceResult>         promise;
    std::atomic_bool                      cancelled{false};
    int                                   priority{0};
    std::string                           compatibility_key{"default"};
    bool                                  has_external_inputs{false};
    ExternalInputs                        external_inputs;
    TensorInputMap                        extra_inputs;
    TypedTensorInputMap                   typed_inputs;
    std::string                           source_id{"default"};
    uint64_t                              source_sequence{0};
    bool                                  preserve_source_order{true};

    // Only the queue owner may discard inputs that have never been dispatched.
    void releaseQueuedInputs()
    {
        image.release();
        extra_inputs.clear();
        typed_inputs.clear();
        external_inputs.clear();
    }
};

using RequestPtr = std::shared_ptr<Request>;

enum class ExecutionDomain : uint8_t
{
    Device, ///< GPU 异步执行域（TensorRT 等）：CUDA Streams + DeviceArena + Pinned Host Tickets
    Host,   ///< Host 同步并发执行域（ONNX Runtime / OpenVINO 等）：普通主机内存 + 多线程并发 Session
};

/** Host-side ticket buffer supporting both CUDA pinned memory and ordinary host memory. */
class HostStorageBuffer final
{
public:
    explicit HostStorageBuffer(const bool pinned = true,
                               const irt::TensorDataType type = irt::TensorDataType::U8) noexcept
        : pinned_(pinned)
        , pinned_buf_(type)
        , host_buf_(type)
    {
    }

    void resize(const size_t elements, const irt::TensorDataType type)
    {
        if (pinned_)
        {
            pinned_buf_.resize(elements, type);
        }
        else
        {
            host_buf_.resize(elements, type);
        }
    }

    [[nodiscard]] void       *data() noexcept { return pinned_ ? pinned_buf_.data() : host_buf_.data(); }
    [[nodiscard]] const void *data() const noexcept { return pinned_ ? pinned_buf_.data() : host_buf_.data(); }
    [[nodiscard]] size_t      size() const noexcept { return pinned_ ? pinned_buf_.size() : host_buf_.size(); }
    [[nodiscard]] size_t      capacity() const noexcept { return pinned_ ? pinned_buf_.capacity() : host_buf_.capacity(); }
    [[nodiscard]] bool        isPinned() const noexcept { return pinned_; }

private:
    bool                         pinned_{true};
    irt::model::PinnedHostBuffer pinned_buf_;
    irt::model::HostBuffer       host_buf_;
};

struct InputTicket
{
    std::unordered_map<std::string, HostStorageBuffer> buffers;
    TensorViewMap                                      tensors;
};

struct OutputTicket
{
    std::vector<HostStorageBuffer>                     model_outputs;
    std::unordered_map<std::string, HostStorageBuffer> result_outputs;
};

struct ModelOutputPlan
{
    std::string engine_name;
    std::string result_name;
    bool        transfer_d2h{true};
    bool        expose_to_cpu{true};
    bool        materialize{true};
};

struct BatchState
{
    void releaseExternalInputs() noexcept
    {
        for (const auto &request : requests) request->external_inputs.clear();
    }

    std::vector<RequestPtr>                          requests;
    int                                              actual_batch{0};
    int                                              execution_batch{0};
    InputTicket                                     *input_ticket{nullptr};
    OutputTicket                                    *output_ticket{nullptr};
    std::vector<size_t>                                 output_elements_per_request;
    std::vector<irt::Shape>                             output_shapes_per_request;
    std::vector<irt::TensorDataType>                    output_dtypes;
    std::shared_ptr<const std::vector<ModelOutputPlan>> output_plans;
    std::vector<TensorShapeMap>                         request_tensor_shapes;
    int                                                 device_id{-1};
    std::chrono::steady_clock::time_point scheduled;
    std::chrono::steady_clock::time_point cpu_preprocess_started;
    std::chrono::steady_clock::time_point cpu_preprocess_finished;
    std::chrono::steady_clock::time_point gpu_submitted;
    std::chrono::steady_clock::time_point gpu_finished;
    std::chrono::steady_clock::time_point cpu_postprocess_started;
    std::chrono::steady_clock::time_point cpu_postprocess_finished;
    size_t                                d2h_bytes{0};
    std::atomic<size_t>                   materialized_bytes{0};
    std::atomic_bool                      finalized{false};
};

using BatchPtr = std::shared_ptr<BatchState>;

struct Slot
{
    explicit Slot(const int device)
        : device_id(device)
    {
    }

    ~Slot()
    {
        if (!uses_cuda)
        {
            context.reset();
            return;
        }
        irt::model::internal::CudaDeviceScope scope(device_id, irt::model::internal::CudaDeviceScope::Cleanup{});
        context.reset();
        device_arena.reset();
        if (h2d_done != nullptr)
        {
            cudaEventDestroy(h2d_done);
        }
        if (compute_done != nullptr)
        {
            cudaEventDestroy(compute_done);
        }
        if (d2h_done != nullptr)
        {
            cudaEventDestroy(d2h_done);
        }
        if (h2d_stream != nullptr)
        {
            cudaStreamDestroy(h2d_stream);
        }
        if (compute_stream != nullptr)
        {
            cudaStreamDestroy(compute_stream);
        }
        if (d2h_stream != nullptr)
        {
            cudaStreamDestroy(d2h_stream);
        }
    }

    int                                              device_id;
    bool                                             uses_cuda{false};
    ExecutionDomain                                  execution_domain{ExecutionDomain::Device};
    std::shared_ptr<irt::IExecutionPlan>             runtime_plan;
    std::unique_ptr<irt::ITensorRuntimeSession>      context;
    struct InputBinding
    {
        std::string tensor_name;
        std::string runtime_name;
        irt::Shape  declared_shape;
    };
    std::vector<InputBinding> model_inputs;
    std::vector<irt::TensorInfo>                      output_infos;
    cudaStream_t                                     h2d_stream{nullptr};
    cudaStream_t                                     compute_stream{nullptr};
    cudaStream_t                                     d2h_stream{nullptr};
    cudaEvent_t                                      h2d_done{nullptr};
    cudaEvent_t                                      compute_done{nullptr};
    cudaEvent_t                                      d2h_done{nullptr};
    DeviceArena                                      device_arena;
    size_t                                           device_arena_bytes{0};
    int                                              capacity_batch{0};
    std::vector<void *> node_scratch;
    std::unordered_map<std::string, TensorView>         device_tensors;
    std::vector<irt::BufferView>                        device_outputs;
    std::vector<size_t>                                 output_capacity_bytes;
    std::vector<size_t>                                 output_host_capacity_bytes;
    std::shared_ptr<const std::vector<ModelOutputPlan>> output_plans;
    std::vector<std::unique_ptr<IOperator>>             operators;
    std::mutex                                       mutex;
    BatchPtr                                         active_batch;
    std::condition_variable                          dispatched;
    bool                                             dispatch_closed{false};
};

} // namespace irt::engine::priv
