/**
 * @file Pipeline.hpp
 * @brief 代码定义的推理数据流水线。
 *
 * Pipeline 不从配置文件解析。调用方通过 PipelineBuilder 定义有类型 DAG，
 * 在 Engine 启动前编译为不可变 PipelinePlan。需要改变算子链时，应构建新的
 * PipelinePlan 并用它创建新的 Engine；运行中的 Plan 不支持增删节点。
 */

#pragma once

#if defined(INFERRT_ENGINE_HAS_CUDA) && INFERRT_ENGINE_HAS_CUDA
#    include <cuda_runtime_api.h>
namespace irt::engine {
using StreamHandle = cudaStream_t;
using EventHandle  = cudaEvent_t;
} // namespace irt::engine
#else
namespace irt::engine {
using StreamHandle = void *;
using EventHandle  = void *;
} // namespace irt::engine
#endif
#include <inferrt/engine/Export.h>
#include <opencv2/core.hpp>

#include <any>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <inferrt/core/HostTensor.hpp>

namespace irt::engine {

using irt::TensorDataType;
using irt::DType;
using irt::TensorLayout;
using irt::Layout;
using irt::MemoryKind;
using irt::Shape;
using irt::TensorDesc;
using irt::TensorView;
using irt::dataTypeSize;
using irt::dataTypeToString;

enum class ExecutionKind
{
    CPU,
    CUDA,
};

/** @brief 热路径中节点的固定执行阶段。 */
enum class PipelineStage
{
    CPU_PREPROCESS,
    H2D,
    CUDA_PREPROCESS,
    MODEL_INPUT_D2H, ///< Transfer prepared inputs to a host model before inference.
    CUDA_POSTPROCESS,
    CPU_POSTPROCESS,
};

/** @brief 控制模型原始输出的 D2H 与结果物化。
 * 未显式选模式时，流水线既消费 model.* 又绑定 addResult() 则采用 ExplicitOnly。
 * 要同时保留全部原始输出，请显式调用 setModelOutputMode(ModelOutputMode::All)。
 */
enum class ModelOutputMode
{
    All,          ///< 全部模型输出均执行 D2H，暴露给 CPU 后处理并自动拷贝到 InferenceResult::outputs。
    ExplicitOnly, ///< 按需：仅对被 CPU_POSTPROCESS 消费或通过 addModelOutput() 显式声明的输出执行 D2H；仅显式声明项自动写入 InferenceResult::outputs。
};

/** @brief 控制通过 addResult() 绑定的 GPU 后处理输出在主机端的交付范围。 */
enum class ResultDelivery
{
    OutputAndPostprocess, ///< float32 张量自动拷贝到 InferenceResult::outputs，同时所有类型以 result.<name> 暴露给 CPU_POSTPROCESS。
    PostprocessOnly,      ///< 仅 D2H 到 Pinned 视图供 CPU_POSTPROCESS 通过 result.<name> 零拷贝读取，不自动拷贝到 InferenceResult::outputs。
};

using TensorViewMap       = std::unordered_map<std::string, TensorView>;
using TensorShapeMap      = std::unordered_map<std::string, Shape>;
using ResultMap           = std::unordered_map<std::string, std::vector<float>>;
using TensorInputMap      = std::unordered_map<std::string, std::vector<float>>;
using TypedTensorInputMap = std::unordered_map<std::string, irt::HostTensor>;
using TypedResultMap      = std::unordered_map<std::string, irt::HostTensor>;

/** @brief 节点声明的执行位置和输入/输出数目约束。 */
struct INFERRT_ENGINE_API OperatorContract
{
    ExecutionKind kind{ExecutionKind::CPU};
    PipelineStage stage{PipelineStage::CPU_PREPROCESS};
    size_t        input_count{0};
    size_t        output_count{0};
    bool          in_place{false};
    bool          thread_safe{false};
    size_t        scratch_bytes{0};
};

/**
 * @brief 由 Builder 传给算子创建器的代码配置。
 *
 * `parameters` 承载调用方传入的强类型 C++ 参数；Registry 和 Pipeline 从不
 * 解析序列化文本。内置算子的参数类型定义在 BuiltinOperators.hpp。
 */
struct INFERRT_ENGINE_API NodeConfig
{
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    std::any                 parameters;
    size_t device_scratch_bytes{}; ///< Temporary storage shared by serial requests at this CUDA compute node.
};

/**
 * @brief 单次节点执行时提供的资源和数据。
 *
 * 在 ``CPU_PREPROCESS`` 与 ``CPU_POSTPROCESS`` 阶段，引擎可能在多个工作线程上按不同的
 * ``request_index`` 对同一批次并发调用各自的算子实例；因此 CPU 算子不得修改
 * ``tensors`` 映射表的结构（增删键），且仅允许读写 ``request_index`` 对应的张量切片。
 */
struct INFERRT_ENGINE_API OperatorContext
{
    int                   device_id{0};
    int                   actual_batch{0};
    int                   request_index{0};
    StreamHandle          stream{nullptr};
    const cv::Mat        *image{nullptr};
    TensorViewMap        &tensors;
    ResultMap            &results;
    const TensorInputMap *inputs{nullptr};
    // Scratch storage is owned by the operator instance and remains valid for
    // the instance lifetime. CUDA operators must not enqueue work that uses
    // host scratch after the operator is destroyed.
    void                 *scratch{nullptr};
    size_t                scratch_bytes{0};
    /// 当前请求（request_index）各动态张量的运行时实际形状；未记录时沿用 TensorView::desc.shape。
    TensorShapeMap            *runtime_shapes{nullptr};
    /// 当前请求通过 submit() 传入的强类型命名输入张量表（支持任意 TensorDataType 与 Shape）。
    const TypedTensorInputMap *typed_inputs{nullptr};
    /// 当前请求在 CPU_POSTPROCESS 阶段写入的强类型输出张量表（对应 InferenceResult::tensors）。
    TypedResultMap            *typed_results{nullptr};
    void *device_scratch{};
    size_t device_scratch_bytes{};

    /**
     * @brief 解析指定张量在当前请求下的有效描述符（优先采用运行时动态形状）。
     * @param name 流水线张量名称。
     * @param view 对应的张量缓冲区视图（提供预分配数据类型、布局、内存域及默认形状）。
     * @return 带当前请求有效形状的 ``TensorDesc``。
     */
    [[nodiscard]] TensorDesc effectiveDesc(const std::string &name, const TensorView &view) const
    {
        if (runtime_shapes != nullptr)
        {
            if (const auto found = runtime_shapes->find(name); found != runtime_shapes->end())
            {
                return TensorDesc{view.desc.data_type, view.desc.layout, view.desc.memory_kind, found->second};
            }
        }
        return view.desc;
    }

    /**
     * @brief 记录指定张量在当前请求下的运行时实际形状，供下游同请求算子读取。
     * @param name 流水线张量名称。
     * @param shape 当前请求写入该张量的实际形状。
     */
    void setRuntimeShape(const std::string &name, Shape shape) const
    {
        if (runtime_shapes != nullptr)
        {
            (*runtime_shapes)[name] = std::move(shape);
        }
    }
};

class INFERRT_ENGINE_API IOperator
{
public:
    virtual ~IOperator() = default;

    [[nodiscard]] virtual OperatorContract contract() const = 0;

    virtual void prepare() {}

    virtual void execute(OperatorContext &context) = 0;

    /**
     * @brief Execute through the engine contract.
     *
     * Pipeline workers normally own one operator instance each. The wrapper
     * still serializes non-thread-safe instances so a future scheduler may
     * safely share an instance without silently violating its contract.
     */
    void executeWithContract(OperatorContext &context, const OperatorContract &declared_contract)
    {
        if (declared_contract.thread_safe)
        {
            execute(context);
            return;
        }

        std::lock_guard lock(execution_mutex_);
        execute(context);
    }

    /** @brief Allocate persistent host scratch described by the node contract. */
    void prepareScratch(size_t bytes)
    {
        scratch_.resize(bytes);
    }

    [[nodiscard]] void *scratchData() noexcept
    {
        return scratch_.empty() ? nullptr : scratch_.data();
    }

    [[nodiscard]] size_t scratchBytes() const noexcept
    {
        return scratch_.size();
    }

private:
    std::vector<std::byte> scratch_;
    std::mutex             execution_mutex_;
};

using OperatorCreator   = std::function<std::unique_ptr<IOperator>(const NodeConfig &)>;
using OperatorValidator = std::function<void(const NodeConfig &)>;

/**
 * @brief 显式注册的算子工厂集合。
 *
 * Engine 启动前可注册自定义算子；PipelineBuilder 编译 Plan 时冻结 Registry。
 * 冻结后仅允许 create，不允许覆写或追加类型。
 */
class INFERRT_ENGINE_API OperatorRegistry final
{
public:
    bool registerCreator(std::string type, OperatorContract contract, OperatorCreator creator,
                         OperatorValidator validator = nullptr);
    void freeze();

    [[nodiscard]] std::unique_ptr<IOperator>      create(std::string_view type, const NodeConfig &config) const;
    void                                          validate(std::string_view type, const NodeConfig &config) const;
    [[nodiscard]] bool                            contains(std::string_view type) const;
    [[nodiscard]] std::optional<OperatorContract> contract(std::string_view type) const;
    [[nodiscard]] std::vector<std::string>        types() const;
    [[nodiscard]] bool                            frozen() const noexcept;

private:
    struct Entry
    {
        OperatorContract  contract;
        OperatorCreator   creator;
        OperatorValidator validator;
    };

    std::unordered_map<std::string, Entry> creators_;
    bool                                   frozen_{false};
};

class PipelinePlan;

/** @brief 在 C++ 代码中定义有向无环流水线。 */
class INFERRT_ENGINE_API PipelineBuilder final
{
public:
    PipelineBuilder &addTensor(std::string name, TensorDesc desc);
    PipelineBuilder &addNode(std::string type, NodeConfig config);
    /**
     * @brief 将 CUDA 后处理产生的 device tensor 绑定为 D2H 结果。
     * @param tensor_name 流水线中已声明且由节点产出的设备张量名称。
     * @param result_name 主机端结果名称；为空时默认与 ``tensor_name`` 相同。
     * @param delivery 主机端交付模式；默认 ``OutputAndPostprocess`` 自动将 float32 拷贝到
     *                 ``InferenceResult::outputs``，``PostprocessOnly`` 仅通过 ``result.<result_name>`` 供 CPU 后处理零拷贝读取。
     * @return 当前构造器引用。
     */
    PipelineBuilder &addResult(std::string tensor_name, std::string result_name = {},
                               ResultDelivery delivery = ResultDelivery::OutputAndPostprocess);
    /**
     * @brief 设置模型原始输出张量的 D2H 与结果物化策略。
     * @param mode ``ModelOutputMode::All``（默认）或 ``ModelOutputMode::ExplicitOnly``（按需传输与物化）。
     * @return 当前构造器引用。
     */
    PipelineBuilder &setModelOutputMode(ModelOutputMode mode);
    /**
     * @brief 显式声明需要自动写入 ``InferenceResult::outputs`` 的模型原始输出张量。
     * @param engine_tensor_name 模型后端声明的输出张量名称。
     * @param result_name 写入 ``InferenceResult::outputs`` 的结果键名；为空时默认与 ``engine_tensor_name`` 相同。
     * @return 当前构造器引用。
     *
     * 调用本方法会自动将模型输出策略切换为 ``ModelOutputMode::ExplicitOnly``；
     * 若此前已显式调用 ``setModelOutputMode(ModelOutputMode::All)``，则抛出参数异常。
     */
    PipelineBuilder &addModelOutput(std::string engine_tensor_name, std::string result_name = {});
    PipelineBuilder &setModelInput(std::string tensor_name);
    PipelineBuilder &bindModelInput(std::string tensor_name, std::string engine_tensor_name);

    [[nodiscard]] std::shared_ptr<const PipelinePlan> build(std::shared_ptr<OperatorRegistry> registry) const;

private:
    struct Node
    {
        std::string type;
        NodeConfig  config;
    };

    struct ResultEntry
    {
        std::string    tensor_name;
        std::string    result_name;
        ResultDelivery delivery{ResultDelivery::OutputAndPostprocess};
    };

    struct ModelOutputEntry
    {
        std::string engine_tensor_name;
        std::string result_name;
    };

    std::unordered_map<std::string, TensorDesc>      tensors_;
    std::vector<Node>                                nodes_;
    std::vector<ResultEntry>                         results_;
    ModelOutputMode                                  model_output_mode_{ModelOutputMode::All};
    bool                                             model_output_mode_explicit_{false};
    std::vector<ModelOutputEntry>                    model_outputs_;
    std::string                                      model_input_;
    std::vector<std::pair<std::string, std::string>> model_inputs_;
};

/**
 * @brief 编译后的不可变 DAG。
 *
 * Plan 只保存拓扑排序后的节点定义；每个 ExecutionSlot 通过 createOperators()
 * 创建自己的算子实例，避免共享含 CUDA 状态的对象。
 */
class INFERRT_ENGINE_API PipelinePlan final
{
public:
    struct ResultBinding
    {
        std::string    tensor_name;
        std::string    result_name;
        ResultDelivery delivery{ResultDelivery::OutputAndPostprocess};
    };

    struct ModelOutputBinding
    {
        std::string engine_tensor_name;
        std::string result_name;
    };

    struct ModelInputBinding
    {
        std::string tensor_name;
        std::string engine_tensor_name;
    };

    struct Node
    {
        std::string      type;
        NodeConfig       config;
        OperatorContract contract;
    };

    [[nodiscard]] const std::unordered_map<std::string, TensorDesc> &tensors() const noexcept;
    [[nodiscard]] bool acceptsPreparedInputs() const noexcept { return accepts_prepared_inputs_; }
    [[nodiscard]] const std::vector<Node>                           &nodes() const noexcept;
    [[nodiscard]] const std::vector<ResultBinding>                  &results() const noexcept;
    [[nodiscard]] ModelOutputMode                                    modelOutputMode() const noexcept;
    [[nodiscard]] const std::vector<ModelOutputBinding>             &modelOutputs() const noexcept;
    [[nodiscard]] const std::unordered_set<std::string>             &cpuConsumedModelOutputs() const noexcept;
    [[nodiscard]] const std::unordered_set<std::string>             &postprocessTensors() const noexcept;
    [[nodiscard]] const std::string                                 &modelInput() const noexcept;
    [[nodiscard]] const std::vector<ModelInputBinding>              &modelInputs() const noexcept;
    [[nodiscard]] std::vector<std::unique_ptr<IOperator>>            createOperators() const;

private:
    friend class PipelineBuilder;
    bool accepts_prepared_inputs_{true};

    PipelinePlan(std::shared_ptr<const OperatorRegistry> registry, std::unordered_map<std::string, TensorDesc> tensors,
                 std::vector<Node> nodes, std::vector<ResultBinding> results, ModelOutputMode model_output_mode,
                 std::vector<ModelOutputBinding> model_outputs, std::unordered_set<std::string> cpu_consumed_model_outputs,
                 std::unordered_set<std::string> postprocess_tensors, std::string model_input,
                 std::vector<ModelInputBinding> model_inputs);

    std::shared_ptr<const OperatorRegistry>     registry_;
    std::unordered_map<std::string, TensorDesc> tensors_;
    std::vector<Node>                           nodes_;
    std::vector<ResultBinding>                  results_;
    ModelOutputMode                             model_output_mode_{ModelOutputMode::All};
    std::vector<ModelOutputBinding>             model_outputs_;
    std::unordered_set<std::string>             cpu_consumed_model_outputs_;
    std::unordered_set<std::string>             postprocess_tensors_;
    std::string                                 model_input_;
    std::vector<ModelInputBinding>              model_inputs_;
};

} // namespace irt::engine
