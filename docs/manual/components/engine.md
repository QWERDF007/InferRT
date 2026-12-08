(component-engine)=
# engine 异步推理引擎

`InferRT::engine` 围绕**不可变 `PipelinePlan` + 多线程分级流水线**实现高吞吐图像推理编排，涵盖异步请求队列、动态合批、Pinned Host 票据池、多设备 `ExecutionSlot`（独立 `ITensorRuntimeSession` 与 256B 对齐 `DeviceArena`）、同源保序交付以及阶段延时/故障采集。

<!-- AUTO_COMPONENT_SPEC -->

![InferenceEngine 四阶段异步流水线](../_images/engine_pipeline_sequence.svg)

## 核心契约与生命周期

### 1. 代码定义 DAG (`Pipeline.hpp` / `BuiltinOperators.hpp`)

- Pipeline 不从配置文件解析，而由调用方在 C++ 中通过 `OperatorRegistry` 与 `PipelineBuilder` 显式声明张量与节点依赖，编译为不可变 `PipelinePlan`。
- 调用 `registerBuiltinOperators(registry)` 注册全部内置 CPU 与 CVCUDA 算子；构建 `PipelinePlan` 时会校验环路、内存种类（`HOST`/`DEVICE`）及 `PipelineStage` 单向递增（`CPU_PREPROCESS` -> `H2D` -> `CUDA_PREPROCESS` -> `CUDA_POSTPROCESS` -> `CPU_POSTPROCESS`）并冻结 `OperatorRegistry`。
- `model.<output>` 仅允许在后处理阶段访问；自定义输出通过 `builder.addResult(tensor, name)` 声明，float32 输出直接进入 `InferenceResult::outputs`，非 float32 输出供 `CPU_POSTPROCESS` 通过 `result.<name>` 读取。

### 2. EngineConfig 与唯一构造入口 (`EngineConfig.hpp` / `InferenceEngine.hpp`)

- **唯一构造入口**：`InferenceEngine(EngineConfig, std::shared_ptr<const PipelinePlan>)` 与 `InferenceEngine::create(config, plan)`；需要变更算子链时必须编译新的 `PipelinePlan` 并重建 `InferenceEngine`。
- 支持 `EngineConfig::load(path)` 从 JSON 加载模型路径（相对配置目录解析）、设备列表 `device_ids`、预处理规格 `PreprocessSpec`、动态 batch（`min/opt/max_batch_size`、`max_wait`、`preferred_batch_sizes`）、`queue_capacity`（默认 `64`）、`queue_policy`（`Reject`/`Block`/`DropOldest`/`DropNewest`）与 `static_batch_policy`（`Reject`/`Pad`）。
- 显存预算：`device_memory_limit_bytes` 同时计入模型输出缓冲与 256B 对齐复用的 `DeviceArena`。

### 3. 请求提交、取消、保序与故障隔离

- `start()` 事务性分配全部资源，任一阶段失败反向回滚并进入 `EngineState::Failed`。
- `submit(image, [inputs], [options])` 在返回前深拷贝 `cv::Mat`，调用方可在返回后立即释放或复用原图；`infer(image, timeout)` 提供同步封装。
- **取消与超时语义**：`cancel(request_id)` 或请求 `deadline` 超时**不会中断已入队的 GPU kernel**，而是在阶段入口或完成交付阶段丢弃结果并兑现错误/取消 future。
- **同源保序 (`CompletionOrder`)**：同一 `source_id`（空串归一化为 `"default"`）在 `preserve_source_order = true` 时按提交序兑现 future；`DropNewest` 拒收时会临时放开该请求的序列占位以免阻塞同源后续请求。
- **不可原地恢复**：一旦进入 `EngineState::Failed`（例如致命 CUDA 错误），Engine 不会尝试原地重置 CUDA 上下文，须销毁并重建实例。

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
