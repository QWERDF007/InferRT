#pragma once

#include <inferrt/core/ExecutionContract.hpp>
#include <inferrt/core/Status.hpp>
#include <inferrt/engine/EngineConfig.hpp>
#include <inferrt/engine/Export.h>
#include <inferrt/engine/Pipeline.hpp>
#include <opencv2/core.hpp>

#include <array>
#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace irt::engine {

/**
 * @brief 单张图像请求的推理输出。
 *
 * ``outputs`` 存放 float32 物化输出（兼容既有接口）；``tensors`` 存放非 float32
 * （``I32``/``I64``/``F16``/``U8``/``I8``/``Bool``）物化输出及后处理写入的强类型宿主张量，
 * 并保留真实数据类型与单请求形状。同一输出不会同时拷贝进两张表。
 */
struct INFERRT_ENGINE_API InferenceResult
{
    uint64_t                                            request_id{0};
    std::string                                         source_id;
    uint64_t                                            source_sequence{0};
    std::unordered_map<std::string, std::vector<float>> outputs;
    std::unordered_map<std::string, irt::HostTensor>    tensors;

    /// 原始 F32 输出的单请求描述；算子新建的浮点向量默认按一维解释。
    std::unordered_map<std::string, irt::TensorDesc> float_descriptors;

    /**
     * @brief 统一按名称查找输出结果视图（兼容 ``tensors`` 与 ``outputs``）。
     * @param name 输出名称。
     * @return 若存在则返回指向当前对象内部存储的只读 ``TensorView``，否则返回 ``std::nullopt``。
     */
    [[nodiscard]] std::optional<irt::TensorView> findTensorView(const std::string &name) const;
};

/**
 * @brief 单个请求的可选调度约束。
 *
 * deadline 从 submit 时刻起计算，零值表示不限时。等待入队超时直接抛出 NOT_READY。
 * 入队后通过 future 报告超时。同源保序可能延迟交付，交付时已过期的结果不再返回成功。
 * 已提交的设备工作仍会运行至完成。
 */
struct INFERRT_ENGINE_API RequestOptions
{
    std::chrono::microseconds deadline{0};
    /** 优先级越大越优先；同优先级时优先调度最早提交的兼容组。 */
    int                       priority{0};
    /** 相同非空 key 才允许被 scheduler 组入同一 batch；空值表示默认兼容组。 */
    std::string               compatibility_key;
    /** 同一 source 的 future 按提交顺序兑现；空值归入 default source。 */
    std::string               source_id;
    bool                      preserve_source_order{true};
    /** 可选：随请求附带的强类型命名输入张量（供 ``cpu.copy_typed_tensor`` 或自定义算子消费）。 */
    TypedTensorInputMap       typed_inputs;
};

/** 已完成预处理的单请求模型输入。引擎保留 owner 至 GPU 完成读取；在 CPU 后处理及保序交付前释放。 */
struct ExternalTensorInput
{
    irt::BufferView             view;
    std::shared_ptr<const void> owner;
    EventHandle                 ready{nullptr}; ///< 已记录的事件；空表示数据现在可读。
    int                         device_id{-1};  ///< DEVICE 指针所属的 CUDA 设备。
};
using ExternalInputs = std::unordered_map<std::string, ExternalTensorInput>;

enum class FaultStage
{
    Start,
    Scheduler,
    CpuPreprocess,
    GpuDispatch,
    CompletionPoll,
    CpuPostprocess,
    Shutdown,
};

struct INFERRT_ENGINE_API FaultRecord
{
    std::chrono::system_clock::time_point timestamp;
    uint64_t                              request_id{0};
    std::string                           source_id;
    uint64_t                              source_sequence{0};
    int                                   device_id{-1};
    FaultStage                            stage{FaultStage::Start};
    irt::Status                           status{irt::Status::ERROR_INTERNAL};
    bool                                  fatal{false};
    std::string                           message;
};

/** @brief Engine 的生命周期状态。失败后应新建 Engine，而不是复用 CUDA/TensorRT 状态。 */
enum class EngineState
{
    Created,
    Starting,
    Running,
    Draining,
    Stopped,
    Failed,
};

/** @brief 单个阶段的聚合延迟；histogram 单位为微秒的对数桶。 */
struct INFERRT_ENGINE_API StageLatencySnapshot
{
    uint64_t                samples{0};
    uint64_t                total_microseconds{0};
    uint64_t                max_microseconds{0};
    std::array<uint64_t, 8> histogram{};
};

/** @brief 带 request id 的异步请求结果，用于取消尚未完成的请求。 */
class INFERRT_ENGINE_API RequestHandle final
{
public:
    RequestHandle()                                     = default;
    RequestHandle(const RequestHandle &)                = delete;
    RequestHandle &operator=(const RequestHandle &)     = delete;
    RequestHandle(RequestHandle &&) noexcept            = default;
    RequestHandle &operator=(RequestHandle &&) noexcept = default;

    [[nodiscard]] uint64_t                     id() const noexcept;
    [[nodiscard]] bool                         valid() const noexcept;
    [[nodiscard]] std::future<InferenceResult> takeFuture() &&;

private:
    friend class InferenceEngine;

    RequestHandle(uint64_t request_id, std::future<InferenceResult> future);

    uint64_t                     request_id_{0};
    std::future<InferenceResult> future_;
};

/** @brief Engine 的线程安全运行指标快照。 */
struct INFERRT_ENGINE_API EngineMetricsSnapshot
{
    uint64_t             accepted_requests{0};
    uint64_t             completed_requests{0};
    uint64_t             failed_requests{0};
    uint64_t             cancelled_requests{0};
    uint64_t             timed_out_requests{0};
    uint64_t             rejected_requests{0};
    uint64_t             dropped_requests{0};
    size_t               queued_requests{0};
    size_t               queued_high_watermark{0};
    size_t               inflight_batches{0};
    uint64_t             completed_batches{0};
    size_t               prepare_queue_high_watermark{0};
    size_t               gpu_queue_high_watermark{0};
    size_t               postprocess_queue_high_watermark{0};
    size_t               pinned_input_in_use{0};
    size_t               pinned_input_high_watermark{0};
    size_t               pinned_output_in_use{0};
    size_t               pinned_output_high_watermark{0};
    size_t               pinned_memory_capacity_bytes{0};
    size_t               device_arena_bytes{0};
    size_t               d2h_bytes{0};          ///< 累计提交的设备到主机复制字节。
    size_t               materialized_bytes{0}; ///< 累计复制进请求结果的张量字节。
    StageLatencySnapshot queue_latency;
    StageLatencySnapshot cpu_preprocess_latency;
    StageLatencySnapshot gpu_latency;
    StageLatencySnapshot cpu_postprocess_latency;

    // Lifecycle resource counts used to prove failed-start and shutdown
    // invariants without exposing Engine::Impl internals.
    size_t active_requests{0};
    size_t slot_count{0};
    size_t idle_slot_count{0};
    size_t active_slot_count{0};
    size_t prepare_queue_size{0};
    size_t gpu_queue_size{0};
    size_t postprocess_queue_size{0};
    size_t input_ticket_count{0};
    size_t output_ticket_count{0};
    size_t thread_count{0};
    size_t joinable_thread_count{0};
    size_t session_device_memory_bytes{0}; ///< 运行中各槽后端上报的会话设备内存估算之和；不含未上报项。
};

/**
 * @brief OpenCV 图像推理编排器。
 *
 * Engine 在启动时为每个设备准备只读执行计划，并为每个 ExecutionSlot 创建独立执行会话。它负责图像所有权、动态组批、Pinned H2D/D2H、队列策略
 * 和异步结果分发。
 */
class INFERRT_ENGINE_API InferenceEngine final
{
public:
    /**
     * @brief 使用已编译的不可变 PipelinePlan 创建 Engine。
     *
     * Pipeline 由调用方在 C++ 中定义。需要改变 DAG 时，应构建新的 Plan 并创建
     * 新的 Engine，不支持运行期修改当前 Plan。
     */
    InferenceEngine(EngineConfig config, std::shared_ptr<const PipelinePlan> pipeline);
    /**
     * @brief 使用外部已加载的只读执行计划（如已构建的 ``IModel``、ONNX Runtime 或 OpenVINO 计划）创建 Engine。
     * @param config 引擎配置；注入外部计划时 ``engine_file`` 允许留空。
     * @param pipeline 已编译的不可变数据流水线。
     * @param execution_plan 外部提供的只读 ``irt::IExecutionPlan``（``std::shared_ptr<irt::model::IModel>`` 可直接隐式转型传入）。
     */
    InferenceEngine(EngineConfig config, std::shared_ptr<const PipelinePlan> pipeline,
                    std::shared_ptr<irt::IExecutionPlan> execution_plan);
    /**
     * @brief 使用按设备编号映射的多份外部执行计划创建 Engine。
     * @param config 引擎配置；注入外部计划时 ``engine_file`` 允许留空。
     * @param pipeline 已编译的不可变数据流水线。
     * @param execution_plans 按非负设备编号索引的只读 ``irt::IExecutionPlan`` 映射表。
     */
    InferenceEngine(EngineConfig config, std::shared_ptr<const PipelinePlan> pipeline,
                    std::unordered_map<int, std::shared_ptr<irt::IExecutionPlan>> execution_plans);

    ~InferenceEngine();

    InferenceEngine(const InferenceEngine &)            = delete;
    InferenceEngine &operator=(const InferenceEngine &) = delete;
    InferenceEngine(InferenceEngine &&)                 = delete;
    InferenceEngine &operator=(InferenceEngine &&)      = delete;

    /** @brief 创建但不启动使用代码定义 DAG 的 engine。 */
    static std::unique_ptr<InferenceEngine> create(EngineConfig config, std::shared_ptr<const PipelinePlan> pipeline);
    /** @brief 创建但不启动，注入单份外部只读 ``IExecutionPlan`` / ``IModel``。 */
    static std::unique_ptr<InferenceEngine> create(EngineConfig config, std::shared_ptr<const PipelinePlan> pipeline,
                                                   std::shared_ptr<irt::IExecutionPlan> execution_plan);
    /** @brief 创建但不启动，注入按设备编号映射的多份外部只读 ``IExecutionPlan`` / ``IModel``。 */
    static std::unique_ptr<InferenceEngine> create(
        EngineConfig config, std::shared_ptr<const PipelinePlan> pipeline,
        std::unordered_map<int, std::shared_ptr<irt::IExecutionPlan>> execution_plans);

    /** 按流水线绑定名提交全部模型输入，跳过图像预处理。256 B 对齐的 DEVICE 单样本批直接绑定；
     *  PINNED_HOST 与合批输入异步汇入槽。DEVICE 输入要求引擎仅调度该设备。
     *  后处理的 image 为空，且不能依赖图像预处理生成的中间张量。 */
    RequestHandle submit(ExternalInputs inputs, RequestOptions options = {});

    /** @brief 分配资源、加载每个执行槽并启动调度线程。 */
    void start();

    /**
     * @brief 提交一张 BGR/Gray OpenCV 图像。
     *
     * 函数在返回前 clone 输入，调用方可以立即复用或释放原始 cv::Mat。
     * 队列已满或 engine 未运行时抛出 irt::Exception。
     */
    std::future<InferenceResult> submit(const cv::Mat &image);
    std::future<InferenceResult> submit(const cv::Mat &image, TensorInputMap inputs);
    /**
     * @brief 移交一张由调用方独占的 OpenCV 图像以避免深拷贝。
     *
     * 仅当传入的右值 ``cv::Mat`` 是 OpenCV 托管缓冲区的唯一引用且非 ROI 子矩阵时零拷贝接管
     * （调用后源 ``cv::Mat`` 变为空）；其余情况（共享引用、子矩阵、外部裸指针）自动回退为安全深拷贝。
     * 若请求因队列满或引擎未运行而被拒收，不会修改调用方原图。
     */
    std::future<InferenceResult> submit(cv::Mat &&image);
    std::future<InferenceResult> submit(cv::Mat &&image, TensorInputMap inputs);

    /**
     * @brief 提交带 request id 和 deadline 的异步请求。
     *
     * 通过返回的 id 调用 cancel() 可取消尚未完成的请求。已提交 GPU 的请求不会
     * 中断 kernel，但其结果会被丢弃且 future 以取消错误结束。
     */
    RequestHandle submit(const cv::Mat &image, RequestOptions options);
    RequestHandle submit(const cv::Mat &image, TensorInputMap inputs, RequestOptions options);
    /** @brief 右值移交版本的带调度约束提交接口，唯一所有权时零拷贝接管。 */
    RequestHandle submit(cv::Mat &&image, RequestOptions options);
    RequestHandle submit(cv::Mat &&image, TensorInputMap inputs, RequestOptions options);
    /**
     * @brief 提交附带强类型辅助输入张量（支持任意 ``TensorDataType`` 与任意秩 ``Shape``）的异步请求。
     * @param image 输入图像（左值克隆，右值唯一所有权时零拷贝接管）。
     * @param inputs 按名称索引的 ``irt::HostTensor`` 辅助输入表。
     * @param options 可选调度约束（deadline、优先级、兼容组、同源保序等）。
     * @return 带请求 ID 与 future 的 ``RequestHandle``。
     */
    RequestHandle submitTyped(const cv::Mat &image, TypedTensorInputMap inputs, RequestOptions options = {});
    RequestHandle submitTyped(cv::Mat &&image, TypedTensorInputMap inputs, RequestOptions options = {});

    /** @brief 提交并等待结果；超时不会中断已经提交到 GPU 的工作。 */
    InferenceResult infer(const cv::Mat &image, std::chrono::milliseconds timeout);

    /** @brief 请求取消；不存在或已完成的 id 返回 false。 */
    bool cancel(uint64_t request_id);

    /** @brief 停止接收新请求并排空已接受请求。可重复调用。 */
    void shutdown();

    /** @brief 当前尚未被 scheduler 组批的请求数量。 */
    size_t pendingRequests() const;

    /** @brief 获取队列、完成状态和背压统计。 */
    EngineMetricsSnapshot metrics() const;

    [[nodiscard]] std::vector<FaultRecord> faults() const;

    /** 返回当前生命周期状态；Failed 状态不会尝试原地恢复 CUDA context。 */
    EngineState state() const noexcept;

    const EngineConfig &config() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace irt::engine
