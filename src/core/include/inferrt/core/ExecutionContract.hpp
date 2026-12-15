#pragma once

/**
 * @file ExecutionContract.hpp
 * @brief 后端无关的模型与执行引擎核心执行契约。
 *
 * 定义张量方向与元信息（``TensorIOMode``、``TensorInfo``）、执行选项与能力标志
 * （``ExecuteOptions``、``ExecutionCapabilities``）、具名缓冲区归一化入口
 * （``normalizeExecutionBuffers``），以及四层抽象执行接口（``IExecutionDescriptor``、
 * ``IExecutionPlan``、``IExecutableModel``、``ITensorRuntimeSession``），
 * 将不可变执行计划与并发隔离会话解耦，供 ``model`` 与 ``engine`` 模块共同遵循。
 */

#include <inferrt/core/Export.h>
#include <inferrt/core/Tensor.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace irt {

/**
 * @brief 张量输入输出方向枚举。
 */
enum class TensorIOMode
{
    Input,  ///< 模型或执行计划的输入张量。
    Output, ///< 模型或执行计划的输出张量。
};

/**
 * @brief 单个 I/O 张量的元信息描述。
 */
struct TensorInfo
{
    std::string  name;                      ///< 张量名称（在同一执行计划的 I/O 集合中唯一）。
    TensorDesc   desc;                      ///< 张量描述（数据类型、形状、布局与内存位置）。
    TensorIOMode mode{TensorIOMode::Input}; ///< 张量方向（输入或输出）。
};

/**
 * @brief 单次前向执行的运行选项。
 */
struct ExecuteOptions
{
    /**
     * @brief 不透明执行流句柄（例如 CUDA 流转换后的整数值）；为 ``0`` 时使用后端默认流。
     *
     * 流对象生命周期由后端或调用方管理，在 ``core`` 边界刻意保持不透明以避免引入特定后端头文件。
     */
    std::uintptr_t stream{0};
    /// 为 ``true`` 时仅提交异步执行，不在函数返回前等待流同步完成；为 ``false`` 时同步等待完成。
    bool           non_blocking{false};
};

/**
 * @brief 影响执行计划调度与消费方式的能力标志。
 */
struct ExecutionCapabilities
{
    bool supports_dynamic_batch{false};   ///< 是否支持动态 batch 维度。
    bool supports_feature_outputs{false}; ///< 是否支持导出中间特征张量。
    int  fixed_batch_size{0};             ///< 固定 batch 大小；动态 batch 或未指定时为 ``0``。
    std::optional<size_t> session_device_memory_bytes{}; ///< 每个独立会话的设备工作区上界；空表示未知。
};

/**
 * @brief 已初始化模型或编码器任务的执行契约与资源摘要（零第三方依赖）。
 */
struct ExecutionSummary
{
    std::string           model_name;
    std::string           runtime;             ///< 例如 "tensorrt:0"、"onnxruntime:cpu"。
    std::string           device;              ///< 例如 "cuda:0"、"cpu"。
    std::string           requested_precision; ///< "FP32" / "FP16" / "FP8" / "default"。
    std::string           verified_precision;  ///< 后端可证实时填实际精度，否则 "unverified"。
    std::string           preprocess_backend;  ///< "cpu" / "cuda"。
    std::string           input_memory;        ///< "host" / "device"。
    int                   input_width{0};
    int                   input_height{0};
    int                   max_batch{0};
    std::string           cache_identity;    ///< 引擎/权重来源或内容摘要前缀。
    std::optional<size_t> workspace_bytes{};   ///< 来自 IExecutionPlan::capabilities().session_device_memory_bytes。
};

/**
 * @brief 将 ``ExecutionSummary`` 格式化为键值规整的单行诊断字符串。
 * @param summary 执行契约与资源摘要。
 * @param feature 可选特征输出名称；非空时输出 ``feature=<...>`` 字段。
 * @param transfer 可选输入传输描述；非空时输出 ``transfer=<...>`` 字段（例如 ``host->device`` 或 ``host``）。
 * @param cache_key 来源摘要字段键名（默认 ``cache``；编码器路径可使用 ``repr``）。
 * @return 单行诊断字符串。
 */
INFERRT_CORE_API std::string formatExecutionSummary(const ExecutionSummary &summary,
                                                    std::string_view        feature   = {},
                                                    std::string_view        transfer  = {},
                                                    std::string_view        cache_key = "cache");

class ITensorRuntimeSession;

/**
 * @brief 校验并将一组具名执行缓冲区归一化为后端规范顺序。
 * @param buffers 调用方传入的输入输出缓冲区视图集合；每个视图必须携带非空 ``tensor_name``。
 * @param inputs 执行计划声明的输入张量描述列表（按规范顺序排列）。
 * @param outputs 执行计划声明的输出张量描述列表（按规范顺序排列）。
 * @return 按“全部声明输入在前、全部声明输出在后”排列的 ``BufferView`` 列表，避免后端适配器依赖调用方容器顺序。
 * @throws irt::Exception 当存在以下任一情况时抛出 ``Status::ERROR_INVALID_ARGUMENT``：
 *   - 缓冲区数量与声明的输入输出总数不匹配，或存在缺失、未知、重复张量名；
 *   - 缓冲区不完整（空指针、``bytes_per_request == 0`` 或 ``capacity_batch <= 0``）；
 *   - ``memory_kind`` 与声明不匹配；
 *   - 非 ``TensorLayout::RawBytes`` 视图的 ``data_type`` 或 ``shape`` 与声明不兼容（允许单请求视图省略第 0 维 batch）；
 *   - 声明形状为静态且缓冲区可用字节数小于所需字节数。
 */
INFERRT_CORE_API std::vector<BufferView> normalizeExecutionBuffers(std::span<const BufferView> buffers,
                                                                   std::span<const TensorInfo> inputs,
                                                                   std::span<const TensorInfo> outputs);

/**
 * @brief 后端无关的只读张量描述契约，供模型与引擎适配器共用。
 */
class INFERRT_CORE_API IExecutionDescriptor
{
public:
    /** @brief 默认构造张量描述接口。 */
    IExecutionDescriptor() = default;
    /** @brief 默认拷贝构造。 */
    IExecutionDescriptor(const IExecutionDescriptor &) = default;
    /** @brief 默认拷贝赋值。 */
    IExecutionDescriptor &operator=(const IExecutionDescriptor &) = default;
    /** @brief 虚析构函数。 */
    virtual ~IExecutionDescriptor();

    /**
     * @brief 按后端规范顺序返回全部输入张量描述。
     * @return 输入 ``TensorInfo`` 列表。
     */
    virtual std::vector<TensorInfo> inputs() const = 0;

    /**
     * @brief 按后端规范顺序返回全部输出张量描述。
     * @return 输出 ``TensorInfo`` 列表。
     */
    virtual std::vector<TensorInfo> outputs() const = 0;
};

/**
 * @brief 后端无关的不可变执行计划契约，供模型与引擎适配器共用。
 *
 * 执行计划持有不可变的可执行状态；各并发调用方通过 ``createSession()`` 获取独立的
 * ``ITensorRuntimeSession`` 以维护各自可变的形状与绑定状态，再经由 ``executeSession()`` 提交执行。
 */
class INFERRT_CORE_API IExecutionPlan : public IExecutionDescriptor
{
public:
    /** @brief 默认构造执行计划接口。 */
    IExecutionPlan() = default;
    /** @brief 禁止拷贝构造。 */
    IExecutionPlan(const IExecutionPlan &) = delete;
    /** @brief 禁止拷贝赋值。 */
    IExecutionPlan &operator=(const IExecutionPlan &) = delete;
    /** @brief 默认移动构造。 */
    IExecutionPlan(IExecutionPlan &&) noexcept = default;
    /** @brief 默认移动赋值。 */
    IExecutionPlan &operator=(IExecutionPlan &&) noexcept = default;
    /** @brief 虚析构函数。 */
    virtual ~IExecutionPlan();

    /**
     * @brief 查询调度器可见的后端执行能力。
     * @return 当前执行计划的 ``ExecutionCapabilities``。
     */
    [[nodiscard]] virtual ExecutionCapabilities capabilities() const = 0;

    /**
     * @brief 创建一个隔离的可变运行时会话，供单个并发调用方（如线程或引擎执行槽）独占使用。
     * @return 新创建的 ``ITensorRuntimeSession`` 独占指针。
     */
    [[nodiscard]] virtual std::unique_ptr<ITensorRuntimeSession> createSession() const = 0;

    /**
     * @brief 在指定独立会话上提交一次前向执行。
     * @param session 由当前执行计划 ``createSession()`` 创建的会话实例。
     * @param buffers 具名输入与输出缓冲区视图列表。
     * @param options 执行选项（流句柄与同步/异步模式）。
     */
    virtual void executeSession(ITensorRuntimeSession &session, std::span<const BufferView> buffers,
                                ExecuteOptions options = {}) const = 0;
};

/**
 * @brief 后端无关的直接可执行模型契约，供模型与引擎适配器共用。
 *
 * 在 ``IExecutionPlan`` 基础上补充面向默认会话的形状设置与直接推理入口，
 * 适用于单调用方直连执行场景。
 */
class INFERRT_CORE_API IExecutableModel : public IExecutionPlan
{
public:
    /** @brief 默认构造可执行模型接口。 */
    IExecutableModel() = default;
    /** @brief 禁止拷贝构造。 */
    IExecutableModel(const IExecutableModel &) = delete;
    /** @brief 禁止拷贝赋值。 */
    IExecutableModel &operator=(const IExecutableModel &) = delete;
    /** @brief 默认移动构造。 */
    IExecutableModel(IExecutableModel &&) noexcept = default;
    /** @brief 默认移动赋值。 */
    IExecutableModel &operator=(IExecutableModel &&) noexcept = default;
    /** @brief 虚析构函数。 */
    ~IExecutableModel() override;

    /**
     * @brief 设置模型默认会话中指定输入张量的运行时形状。
     * @param name 输入张量名称。
     * @param shape 目标运行时形状（用于解析动态维度）。
     */
    virtual void setInputShape(const std::string &name, Shape shape) = 0;

    /**
     * @brief 在模型默认会话上执行一次前向推理。
     * @param buffers 具名输入与输出缓冲区视图列表。
     * @param options 执行选项（流句柄与同步/异步模式）。
     */
    virtual void execute(std::span<const BufferView> buffers, ExecuteOptions options = {}) = 0;
};

/**
 * @brief 面向单个并发调用方的隔离执行会话接口。
 *
 * 底层后端运行时可被多个调用方共享，而每个会话独占各自可变的张量形状与绑定状态。
 * 该接口仅暴露 ``core`` 层张量契约，具体后端句柄（如 TensorRT、ONNX Runtime、OpenVINO）
 * 全部隔离在内部适配器中。
 */
class INFERRT_CORE_API ITensorRuntimeSession
{
public:
    /** @brief 默认构造运行时会话接口。 */
    ITensorRuntimeSession() = default;
    /** @brief 禁止拷贝构造。 */
    ITensorRuntimeSession(const ITensorRuntimeSession &) = delete;
    /** @brief 禁止拷贝赋值。 */
    ITensorRuntimeSession &operator=(const ITensorRuntimeSession &) = delete;
    /** @brief 虚析构函数。 */
    virtual ~ITensorRuntimeSession();

    /**
     * @brief 查询本会话中指定张量的当前运行时形状。
     * @param tensor_name 张量名称。
     * @return 该张量的 ``Shape`` 维度描述。
     */
    [[nodiscard]] virtual Shape tensorShape(const std::string &tensor_name) const = 0;

    /**
     * @brief 查询本会话中指定张量的核心数据类型。
     * @param tensor_name 张量名称。
     * @return 后端无关的 ``TensorDataType``。
     */
    [[nodiscard]] virtual TensorDataType tensorDataType(const std::string &tensor_name) const = 0;

    /**
     * @brief 设置本会话中指定输入张量的运行时形状。
     * @param tensor_name 输入张量名称。
     * @param shape 目标运行时形状。
     */
    virtual void setTensorShape(const std::string &tensor_name, const Shape &shape) = 0;

    /**
     * @brief 使用本会话的当前状态执行一次前向推理。
     * @param buffers 具名输入与输出缓冲区视图列表。
     * @param options 执行选项（流句柄与同步/异步模式）。
     */
    virtual void execute(std::span<const BufferView> buffers, ExecuteOptions options = {}) = 0;
};

} // namespace irt
