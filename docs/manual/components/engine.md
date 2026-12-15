(component-engine)=
# engine 异步推理引擎

`InferRT::engine` 围绕**不可变 `PipelinePlan` + 多线程分级流水线**实现高吞吐图像推理编排，涵盖异步请求队列、动态合批、Pinned Host / Host 票据池、多 `ExecutionSlot`（独立 `ITensorRuntimeSession` 与按需对齐的 `DeviceArena`）、同源保序交付以及阶段延时/故障采集。开启 OpenCV 且启用任意模型后端（TensorRT、ONNX Runtime 或 OpenVINO）时均可构建，在无 CUDA 的纯 CPU 构建中自动采用 `Host` 预处理与推理通道。

<!-- AUTO_COMPONENT_SPEC -->

## 连续处理 OpenCV 图像

已有 `Classifier`、`Detector` 或 `InstanceSegmenter` 时，链接 `InferRT::engine`，用 `openStream` 共享加载好的模型。每条流创建独立执行会话和缓冲区。同步使用任务只需 `InferRT::model`。

```cpp
#include <inferrt/engine/ImageStream.hpp>

void inspect(const irt::Detector &detector, const cv::Mat &a, const cv::Mat &b)
{
    auto stream = irt::engine::openStream(detector);
    auto first = stream.submit(a);
    auto second = stream.submit(b);
    stream.close();
    irt::Detections boxes = first.result();
    auto next = second.result();
    auto batches = stream.metrics().completed_batches;
}
```

第二个参数 `ImageStreamOptions` 默认允许 8 个尚未交付的请求，`batch_size=1`，`batch_wait` 为零毫秒。支持动态批次的模型可设 `batch_size` 和合批等待上限，须在模型支持范围内。固定批次沿用引擎的零填充策略。分类的第三个参数为 `top_k`，默认 1。

- `submit` 返回前复制 BGR 八位图像，支持带行距的 ROI。满载时立即抛出 `NOT_READY`，没有受理该帧。结果按同一来源的提交顺序交付。保留已完成的请求会保留对应的主机输出。
- `submit(frame, std::chrono::milliseconds(50))` 限制从引擎提交到交付的时间，零值不限时。`waitFor` 只限制本次等待，返回假后可继续等。`cancel()` 成功取消排队请求时立即释放调度队列容量。已派发的任务仍持有执行所需的输入，取消不能抢占运行中的 GPU 工作。取消和超时均从 `result()` 抛出。
- `done()` 表示引擎已有结果或异常。每次 `result()` 在取值线程调用同步任务的解码器，返回独立结果。解码时间和失败不计入引擎时限及 `metrics()`。分类和检测选项取自开流时的任务配置。
- `close()` 等待已受理请求收尾，可重复调用。关闭后仍可读取请求和最终指标。销毁流也会收尾，应在设备运行时退出前关闭。

![InferenceEngine 四阶段异步流水线](../_images/engine_pipeline_sequence.svg)

## 流式提取特征

用 `find_package(InferRT CONFIG REQUIRED COMPONENTS task)` 导入并链接 `InferRT::task`（接口已收敛至 {doc}`task`）。同步[整图编码](features.md#从-opencv-图像提取特征)仍只需 `InferRT::features`。

```cpp
#include <inferrt/task/FeatureStream.hpp>

irt::HostTensor encode(const irt::features::ImageFeatureEncoder &encoder, const cv::Mat &frame)
{
    auto stream = irt::openStream(encoder, {}, irt::FeatureOutput::Raw, {1920, 1080});
    auto request = stream.submit(frame);
    stream.close();
    return request.result();
}
```

连续处理时在循环外开流，逐帧提交。默认的 `FeatureOutput::Vector` 把单张特征展平，沿用编码器的归一化设置。`Raw` 保留 `encoder.featureShape()` 的各轴和原值。结果自持存储，读取 `tensor.asSpan<float>()` 时须保留张量。兼容保留 `irt::engine::openStream` 与 `irt::engine::FeatureOutput` 命名空间别名。

流接收八位 BGR 原图，批次上限为 `encoder.maxBatchSize()`。CUDA 预处理需要源图尺寸或上界，若加载时未设置，开流时传入最大宽高。此参数只能收紧已有上界。流创建后可释放编码器，也可继续同步编码。

## 核心契约与生命周期

### 1. 代码定义 DAG (`Pipeline.hpp` / `BuiltinOperators.hpp`)

- Pipeline 不从配置文件解析，而由调用方在 C++ 中通过 `OperatorRegistry` 与 `PipelineBuilder` 显式声明张量与节点依赖，编译为不可变 `PipelinePlan`。
- 调用 `registerBuiltinOperators(registry)` 注册全部内置 CPU 与 CVCUDA 算子；构建 `PipelinePlan` 时会校验环路、内存种类（`HOST`/`DEVICE`）及 `PipelineStage` 单向递增（`CPU_PREPROCESS` -> `H2D` -> `CUDA_PREPROCESS` -> `CUDA_POSTPROCESS` -> `CPU_POSTPROCESS`）并冻结 `OperatorRegistry`。
- `model.<output>` 仅允许在后处理阶段访问；自定义输出通过 `builder.addResult(tensor, name)` 声明。后处理只需要紧凑结果时，无须同时返回原始输出。显式原始输出选择见 `PipelineBuilder::setModelOutputMode`，有类型的结果读取见 `InferenceResult::findTensorView`。

### 2. EngineConfig 与执行计划 (`EngineConfig.hpp` / `InferenceEngine.hpp`)

- `InferenceEngine::create` 接受已编译的流水线；可以从配置加载模型，也可以传入单个 `IExecutionPlan`（含 `IModel`）或按设备索引的计划。多设备计划按名称绑定端口，允许声明顺序不同。类型、形状、布局、内存位置与输出容量须一致。
- 支持 `EngineConfig::load(path)` 从 JSON 严格校验并加载模型路径（相对配置目录解析）、设备列表 `device_ids`、预处理规格 `PreprocessSpec`、动态 batch（`min/opt/max_batch_size`、`max_wait`、`preferred_batch_sizes`）、`queue_capacity`（默认 `64`）、`queue_policy`（`Reject`/`Block`/`DropOldest`/`DropNewest`）与 `static_batch_policy`（`Reject`/`Pad`），拒绝非法类型或越界字段。
- 单设备目标解析见 `EngineConfig::resolvedDeviceId()`。设备预算按设备计算；会话工作区与 Arena 的统计口径见 `inferrt/engine/InferenceEngine.hpp` 中的 `EngineMetricsSnapshot`。预算不覆盖模型权重、驱动以及第三方算子的私有分配。

### 3. 请求提交、取消、保序与故障隔离

- `start()` 事务性分配全部资源，任一阶段失败反向回滚并进入 `EngineState::Failed`。
- `submit` 在准入后复制左值图像；传入独占 OpenCV 存储的右值可移交所有权。`infer` 提供同步封装。
- 预处理好的模型输入可用 `submit(ExternalInputs, RequestOptions)` 提交。缓冲所有权、生产者事件及可直接绑定的条件见 `InferenceEngine.hpp`。CPU 图后端可使用 `makeImagePipeline(spec, MemoryKind::HOST)`。
- **请求时限**从提交起算。等待入队超时会直接抛出 `NOT_READY`。已受理请求通过 future 交付，保序等待也计入时限。取消或超时不会抢占已提交的 GPU 工作。
- **同源保序 (`CompletionOrder`)**：同一 `source_id`（空串归一化为 `"default"`）在 `preserve_source_order = true` 时按提交序兑现 future；`DropNewest` 拒收时会临时放开该请求的序列占位以免阻塞同源后续请求。
- **不可原地恢复**：一旦进入 `EngineState::Failed`（例如致命 CUDA 错误），Engine 不会尝试原地重置 CUDA 上下文，须销毁并重建实例。

## 模型组合与显存边界

每个并发槽使用独立会话。两个正在运行的会话不能重叠使用同一激活工作区；共享工作区需要限制并发计算并等待前一会话完成。当前按独立会话预算，不提供共享模式。检测后再分类等级联可由调用方连接多个引擎；单引擎计划仍只包含一个模型。

## 最小使用示例

```cpp
#include <inferrt/engine/BuiltinOperators.hpp>
#include <inferrt/engine/InferenceEngine.hpp>

auto registry = std::make_shared<irt::engine::OperatorRegistry>();
irt::engine::registerBuiltinOperators(*registry);

irt::engine::PipelineBuilder builder;
// 添加张量、节点与 setModelInput(...)
auto plan = builder.build(registry);

irt::engine::EngineConfig cfg;
cfg.engine_file = "model.engine";
auto engine = irt::engine::InferenceEngine::create(cfg, plan);
engine->start();
auto res = engine->infer(bgr_mat, std::chrono::milliseconds(500));
```
