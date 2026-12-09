#pragma once

/**
 * @file IModel.hpp
 * @brief 模型模块对外统一门面 ``IModel`` 公共接口声明。
 *
 * 基于 ``core`` 层的 ``irt::IExecutableModel`` 契约与不透明 PImpl 实现指针，
 * 将具体网络拓扑与底层推理后端（TensorRT、ONNX Runtime、OpenVINO）隔离在库内部，
 * 向外部提供统一的模型构建、缓存加载、配置管理、张量查询、流控制与同步/并发推理入口。
 */

#include "IModelConfig.hpp"

#include <inferrt/core/ExecutionContract.hpp>
#include <inferrt/model/Logging.hpp>
#include <inferrt/model/ModelRuntime.hpp>

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace irt::model {

/**
 * @brief 面向外部的统一模型门面与句柄类。
 *
 * 继承自后端无关执行契约 ``irt::IExecutableModel``，通过 PImpl 指针将具体网络结构与底层推理后端
 * （TensorRT、ONNX Runtime、OpenVINO）完全隔离在库内部，对外提供一致的构建、加载、配置、
 * 元信息查询、同步/异步推理与并发会话执行接口。
 *
 * 该类仅支持移动、禁止拷贝；默认构造或被移动后的对象处于无效状态（``isValid() == false``），
 * 对无效句柄调用除 ``isValid()`` 与 ``operator bool()`` 之外的成员函数会抛出
 * ``irt::Exception(Status::INVALID_OPERATION)``。
 */
class INFERRT_MODEL_API IModel : public irt::IExecutableModel
{
public:
    /**
     * @brief 模型库内部持有的不透明实现接口。
     *
     * 具体模型适配器仅在模型库内部头文件中定义；此处仅作前向声明，
     * 以保证公共头文件与底层推理后端及内部类型完全解耦。
     */
    class Implementation;

    /**
     * @brief 不透明实现指针 ``ImplementationPtr`` 的自定义删除器。
     *
     * 将 ``delete`` 调用延迟到 ``model`` 库的编译单元中执行，使外部仅包含
     * ``IModel.hpp`` 即可安全析构持有不完整类型 ``Implementation`` 的 ``std::unique_ptr``。
     */
    struct ImplementationDeleter
    {
        /**
         * @brief 释放底层模型实现对象。
         * @param implementation 待释放的实现指针；允许为空指针。
         */
        void operator()(Implementation *implementation) const noexcept;
    };

    /// 持有 ``IModel::Implementation`` 所有权的独占智能指针类型。
    using ImplementationPtr = std::unique_ptr<Implementation, ImplementationDeleter>;

    /**
     * @brief 构造一个空模型句柄（处于无效状态，``isValid() == false``）。
     */
    IModel();

    /**
     * @brief 将库内具体模型实现包装为公共 ``IModel`` 对象。
     * @tparam Impl 派生自 ``IModel::Implementation`` 的具体实现类型。
     * @param impl 已创建的模型库内部实现对象。
     * @return 接管该实现所有权的 ``IModel`` 实例。
     */
    template<typename Impl>
    static std::unique_ptr<IModel> fromImplementation(std::unique_ptr<Impl> impl)
    {
        static_assert(std::is_base_of_v<Implementation, Impl>,
                      "IModel implementation must derive from IModel::Implementation");
        ImplementationPtr implementation(impl.release());
        return std::unique_ptr<IModel>(new IModel(std::move(implementation)));
    }

    /**
     * @brief 析构模型句柄并释放其持有的内部实现。
     */
    ~IModel();

    /** @brief 禁止拷贝构造。 */
    IModel(const IModel &) = delete;
    /** @brief 禁止拷贝赋值。 */
    IModel &operator=(const IModel &) = delete;
    /**
     * @brief 移动构造模型句柄，转移底层实现所有权；源对象在移动后变为无效状态。
     */
    IModel(IModel &&) noexcept;
    /**
     * @brief 移动赋值模型句柄，转移底层实现所有权；源对象在移动后变为无效状态。
     * @return 当前对象引用。
     */
    IModel &operator=(IModel &&) noexcept;

    /**
     * @brief 判断当前模型句柄是否持有有效的内部实现。
     * @return 持有有效实现时返回 ``true``，否则返回 ``false``。
     */
    [[nodiscard]] bool isValid() const noexcept;

    /**
     * @brief 显式布尔转换，等价于调用 ``isValid()``。
     * @return 当前模型句柄有效时返回 ``true``，否则返回 ``false``。
     */
    explicit operator bool() const noexcept
    {
        return isValid();
    }

    /**
     * @brief 获取模型显示名称。
     * @return 模型名称字符串。
     */
    virtual std::string name() const;

    /**
     * @brief 获取模型默认权重文件扩展名。
     * @return 权重文件扩展名（默认 ``.wts``）。
     */
    virtual std::string wtsExtension() const;

    /**
     * @brief 获取序列化引擎文件扩展名。
     * @return 引擎文件扩展名（默认 ``.engine``）。
     */
    virtual std::string engineExtension() const;

    /**
     * @brief 获取当前运行时的日志级别。
     * @return 当前生效的 ``LogLevel``。
     */
    virtual LogLevel logLevel() const;

    /**
     * @brief 从权重文件或外部图文件构建并初始化当前后端运行时。
     * @param weights_file 输入文件路径。
     *
     * - TensorRT 后端：接受 ``.wts``、单文件 ``.safetensors`` 或纯张量 PyTorch 检查点（``.pt`` / ``.pth``），
     *   权重须匹配已注册网络，且拒绝执行任意 Python 对象反序列化。
     * - ONNX Runtime / OpenVINO 后端：传入权重文件且模型支持可移植建图时，在内存中序列化为 ONNX 并编译；
     *   传入外部模型文件（如 ``.onnx`` / ``.xml``）时直接加载。
     *
     * 构建过程满足强异常安全：失败时保持原有运行态无损。
     */
    virtual void build(const std::string &weights_file);

    /**
     * @brief 将当前已构建的运行时产物保存到磁盘，并同步写出伴随清单（``.manifest.json``）。
     * @param weights_file 目标输出文件路径。
     *
     * - TensorRT 后端：保存序列化 ``.engine`` 文件（必要时补齐 ``engineExtension()``）。
     * - 非 TensorRT 后端：保存由可移植建图生成的 ``.onnx`` 文件（要求扩展名为 ``.onnx``，
     *   且拒绝覆盖非 InferRT 生成的既有 ``.onnx`` 文件）。
     */
    virtual void save(const std::string &weights_file);

    /**
     * @brief 从磁盘加载已有引擎或外部模型文件。
     * @param weights_file 引擎或模型文件路径（TensorRT 后端为 ``.engine``，其余后端为 ``.onnx`` / ``.xml`` 等）。
     *
     * 加载过程满足强异常安全：失败时保留原有运行时与配置。
     */
    virtual void load(const std::string &weights_file);

    /**
     * @brief 优先复用匹配的本地缓存产物，缓存不存在、清单失配或加载失败时再从源文件重新构建并落盘缓存。
     * @param weights_file 权重文件或外部模型文件路径。
     *
     * - TensorRT 后端：按 ``.manifest.json`` 校验同路径派生的 ``.engine``，命中则直接加载，否则重建并保存。
     * - 非 TensorRT 后端：传入外部模型文件时直接加载；传入权重文件时校验受管 ``.onnx`` 及清单，
     *   命中则复用，未命中则可移植建图并原子写入缓存。
     */
    virtual void buildOrLoad(const std::string &weights_file);

    /**
     * @brief 执行一次主路径前向推理（等价于 ``execute(buffers, ExecuteOptions{stream, non_blocking})``）。
     * @param buffers 具名输入与输出缓冲区视图列表；内部会按张量名自动校验并归一化为规范顺序。
     * @param stream 调用方提供的不透明执行流句柄（如 ``cudaStream_t``）；为 ``0`` 时使用模型默认流。
     * @param non_blocking 为 ``true`` 时仅提交异步执行，不在函数内等待流同步完成。
     */
    virtual void infer(std::span<const irt::BufferView> buffers, std::uintptr_t stream = 0, bool non_blocking = false);

    /**
     * @brief 执行一次特征提取前向推理（等价于 ``execute(buffers, ExecuteOptions{stream, non_blocking})``）。
     * @param buffers 具名输入与特征输出缓冲区视图列表；内部会按张量名自动校验并归一化为规范顺序。
     * @param stream 调用方提供的不透明执行流句柄（如 ``cudaStream_t``）；为 ``0`` 时使用模型默认流。
     * @param non_blocking 为 ``true`` 时仅提交异步执行，不在函数内等待流同步完成。
     */
    virtual void forwardFeatures(std::span<const irt::BufferView> buffers, std::uintptr_t stream = 0,
                                 bool non_blocking = false);

    /**
     * @brief 替换模型配置并重置为对应后端的未加载运行时。
     * @param config 新的模型配置对象；传入空指针时恢复为默认 ``IModelConfig``。
     *
     * 配置校验或后端创建失败时抛出异常，并保证旧配置与旧运行时不受影响。
     */
    virtual void setModelConfig(std::unique_ptr<IModelConfig> config);

    /**
     * @brief 获取当前生效的模型配置。
     * @return 当前模型配置的常量引用。
     */
    virtual const IModelConfig &modelConfig() const;

    /**
     * @brief 获取当前模型配置的运行目标（后端与设备信息）。
     * @return 当前 ``ModelRuntime`` 的常量引用。
     */
    virtual const ModelRuntime &runtime() const;

    /**
     * @brief 获取当前运行时中指定方向的 I/O 张量名称列表。
     * @param mode 张量方向（输入或输出）。
     * @return 按后端规范顺序排列的张量名称列表。
     */
    virtual std::vector<std::string> ioTensorNames(irt::TensorIOMode mode) const;

    /**
     * @brief 查询指定张量的当前运行时形状。
     * @param tensor_name 张量名称。
     * @return 该张量的 ``irt::Shape`` 维度描述。
     */
    virtual irt::Shape tensorShape(const std::string &tensor_name) const;

    /**
     * @brief 查询指定张量的核心数据类型。
     * @param tensor_name 张量名称。
     * @return 后端无关的 ``irt::TensorDataType``。
     */
    virtual irt::TensorDataType tensorDataType(const std::string &tensor_name) const;

    /**
     * @brief 设置输入张量的运行时形状（用于动态 batch 等动态维度解析）。
     * @param tensor_name 输入张量名称。
     * @param shape 目标运行时形状。
     */
    virtual void setTensorShape(const std::string &tensor_name, irt::Shape shape);

    /**
     * @brief 绑定模型默认使用的外部执行流（如 ``cudaStream_t``）。
     * @param stream 非零的外部流句柄；传入 ``0`` 会抛出 ``Status::ERROR_INVALID_ARGUMENT``，如需重置请调用 ``clearStream()``。
     *
     * 该设置同时作用于 ``infer()``、``forwardFeatures()`` 与 ``execute()`` 路径。
     */
    virtual void setStream(std::uintptr_t stream);

    /**
     * @brief 清除已绑定的外部执行流，恢复使用后端默认流（TensorRT 后端为内部自建 CUDA stream）。
     *
     * 该设置同时作用于 ``infer()``、``forwardFeatures()`` 与 ``execute()`` 路径。
     */
    virtual void clearStream();

    /**
     * @brief 按优先级解析本次执行实际使用的执行流句柄。
     * @param stream_override 单次调用指定的覆盖流句柄；非 ``0`` 时优先级最高。
     * @return 生效的执行流句柄（优先级：``stream_override`` > 外部绑定流 > TensorRT 内部自建流）；未就绪或无可用流时返回 ``0``。
     */
    std::uintptr_t resolveExecutionStream(std::uintptr_t stream_override = 0) const;

    /**
     * @brief 设置当前后端运行时的日志级别。
     * @param level 目标日志级别。
     */
    virtual void setLogLevel(LogLevel level);

    /**
     * @brief 获取后端规范顺序下的全部输入张量描述信息。
     * @return 输入 ``irt::TensorInfo`` 列表。
     */
    std::vector<irt::TensorInfo> inputs() const override;

    /**
     * @brief 获取后端规范顺序下的全部输出张量描述信息。
     * @return 输出 ``irt::TensorInfo`` 列表。
     */
    std::vector<irt::TensorInfo> outputs() const override;

    /**
     * @brief 查询当前执行计划的能力标志（动态 batch 支持、特征输出支持及固定 batch 大小）。
     * @return 调度器可见的 ``irt::ExecutionCapabilities``。
     */
    irt::ExecutionCapabilities capabilities() const override;

    /**
     * @brief 通过 ``IExecutableModel`` 契约设置输入张量的运行时形状（等价于 ``setTensorShape()``）。
     * @param name 输入张量名称。
     * @param shape 目标运行时形状。
     */
    void setInputShape(const std::string &name, irt::Shape shape) override;

    /**
     * @brief 通过后端无关执行契约在默认会话上执行一次前向推理。
     * @param buffers 具名输入与输出缓冲区视图列表。
     * @param options 执行选项（包含可选覆盖流与是否非阻塞提交）。
     */
    void execute(std::span<const irt::BufferView> buffers, irt::ExecuteOptions options = {}) override;

    /**
     * @brief 基于当前不可变执行计划创建一个隔离的可变运行时会话，供多线程或 ``Engine`` 槽位并发推理使用。
     * @return 独占的 ``irt::ITensorRuntimeSession`` 实例。
     */
    std::unique_ptr<irt::ITensorRuntimeSession> createSession() const override;

    /**
     * @brief 使用调用方持有的独立会话执行一次前向推理。
     * @param session 由 ``createSession()`` 创建并与当前后端匹配的会话实例。
     * @param buffers 具名输入与输出缓冲区视图列表。
     * @param options 执行选项（包含可选覆盖流与是否非阻塞提交）。
     */
    void executeSession(irt::ITensorRuntimeSession &session, std::span<const irt::BufferView> buffers,
                        irt::ExecuteOptions options = {}) const override;

private:
    /**
     * @brief 内部构造函数，由 ``fromImplementation()`` 调用以接管具体实现。
     * @param impl 模型内部实现指针。
     */
    explicit IModel(ImplementationPtr impl)
        : impl_(std::move(impl))
    {
    }

    /// 模型内部实现对象；具体类型仅存在于 model 库的私有实现中。
    ImplementationPtr impl_;
};

} // namespace irt::model
