# `src/engine` 审查问题分析与可执行修复方案（Agent Handoff Spec）

> **用途**：本文档面向直接接手代码修改与回归测试的工程 Agent。所有文件路径、符号名、行号与约束均基于当前仓库 `feat` 分支核对，可直接按批次落盘实施并逐项验收。

---

## 0. 执行前置约束与红线（另一个 Agent 必读）

1. **公共头文件边界（`tools/quality_gates.py` 门禁）**：
   - `src/engine/include/inferrt/engine/*.hpp` 禁止引入 `NvInfer.h`、ONNX Runtime、OpenVINO 或 `src/*/priv/*` 私有头文件；
   - 新增或修改的公共符号必须保留 `INFERRT_ENGINE_API` 导出宏，并维持既有重载的源码与调用兼容性。
2. **禁止隐式行为漂移**：
   - 修改 `ExternalInputs` 释放时机时，**不得破坏** `CPU_POSTPROCESS` 阶段 `context.image == nullptr` 的契约（见 **Issue 1**）；
   - 修改 `ExternalInputs` 的 `PINNED_HOST` H2D 拷贝流时，**必须遵守** `DeviceArena` 块复用不变量，严禁在混合批次中提前覆写与 `device_image` 混叠的 `model_input` 显存块（见 **Issue 9**）。
3. **测试先行与全量门禁**：
   - 每批修改完成后，必须编译对应目标并运行 `ctest` 与 `python tools/quality_gates.py`；
   - 验证通过后，按仓库 `AGENTS.md` 规范将变更摘要与实测命令证据追加到根目录 `WORKLOG.md`。

---

## 1. 问题总览与推荐落地批次

| 编号 | 优先级 | 主题 | 涉及源码文件 | 涉及测试文件 | 推荐批次 |
| :---: | :---: | --- | --- | --- | :---: |
| **#1** | P0 高危 | `ExternalInputs` 的 `owner` 未在 GPU 完成后即时释放 | `EngineTypes.hpp`, `EngineScheduler.cpp`, `EngineExecution.cpp`, `EngineSlotExecutor.cpp` | `TestEngineGpu.cpp` | Batch A |
| **#2** | P0 高危 | `SlotExecutor::stop()` `noexcept` 潜在 `std::terminate`、`startCompletionWorkers()` 异常缺回滚、`completeSlot()` 缺判空 | `EngineSlotExecutor.hpp`, `EngineSlotExecutor.cpp` | `TestEngineSlotExecutor.cpp` | Batch A |
| **#3** | P0 高危 | `EngineSlot.cpp` 显存门禁存在 `size_t` 无符号下溢 | `EngineSlot.cpp` | `TestEngineRuntimeFactory.cpp` / `TestEngineGpu.cpp` | Batch A |
| **#4** | P0 高危 | `EngineConfig::runtime` 与 `device_id` 在 C++ 直构时静默分歧 | `EngineConfig.hpp`, `EngineConfig.cpp`, `InferenceEngine.cpp` | `TestEngine.cpp`, `TestEngineRuntimeFactory.cpp` | Batch A |
| **#5** | P1 中危 | `ModelRuntimePlan` 权重直载分支绕过静态 batch 与 `output_tensor_names` 校验 | `ModelRuntimePlan.cpp`, `InferenceEngine.cpp` | `TestEngineRuntimeFactory.cpp` | Batch B |
| **#6** | P1 中危 | `ResizeOperator` 的 `crop_to_input` 路径缺少模式与输出容量校验 | `BuiltinOperators.cpp` | `TestEngine.cpp` | Batch B |
| **#7** | P1 中危 | `InferenceResult::findTensorView()` 遇空/动态 `float_descriptors` 会意外抛异常 | `InferenceEngine.cpp` | `TestEngine.cpp` | Batch B |
| **#8** | P1 中危 | `submit(ExternalInputs)` 拒绝 `capacity_bytes == 0`；`gather` 路径 `dataForRequest(i)` 未判空 | `InferenceEngine.cpp`, `EngineExecution.cpp` | `TestEngine.cpp`, `TestEngineGpu.cpp` | Batch B |
| **#9** | P2 优化 | `DropNewest` 嵌套持锁；纯外部 `PINNED_HOST` 批走 `h2d_stream`；线程快照计数与清空对齐 | `EngineScheduler.cpp`, `EngineExecution.cpp`, `EngineStageWorkers.cpp`, `EngineSlotExecutor.{hpp,cpp}`, `InferenceEngine.cpp` | `TestEngineScheduler.cpp`, `TestEngineSlotExecutor.cpp`, `TestEngineGpu.cpp` | Batch C |
| **#10** | P2 完善 | `ModelOutputMode` 自动降级文档对齐；`EngineMetricsSnapshot` 暴露 `session_device_memory_bytes` | `Pipeline.hpp`, `InferenceEngine.hpp`, `InferenceEngine.cpp` | `TestEngineRuntimeFactory.cpp`, `TestEngineGpu.cpp` | Batch C |

---

## 2. Batch A：高优先级缺陷修复（安全、资源归还与显存门禁）

### Issue #1：`ExternalInputs` 在 GPU 完成后未即时释放（上游显存池饥饿风险）

#### 1.1 精确位置
- `src/engine/priv/EngineTypes.hpp:315-332`（`struct Request`）
- `src/engine/priv/EngineScheduler.cpp:54-60`（`EngineScheduler::submitInternal`）
- `src/engine/priv/EngineExecution.cpp:25, 36, 51, 113, 508`
- `src/engine/priv/EngineSlotExecutor.cpp:277-291`（`dispatcherLoop` 异常分支）、`385-429`（`completeSlot`）

#### 1.2 根因与隐藏陷阱
- **根因**：外部输入 `ExternalInputs` 中的 `owner`（通常保活上游 NVDEC / 相机显存槽与 `cudaEvent_t`）绑定在 `Request::external_inputs` 上。在 GPU 推理完成后，该 `Request` 仍会继续在 `postprocess_queue_`、`CPU_POSTPROCESS` 以及 `CompletionOrder::sources_[source_id].pending_completions`（同源乱序等待队列）中滞留，导致上游固定大小的显存池被长期占满。
- **关键防回归陷阱（务必注意）**：
  当前 `EngineExecution.cpp:508`（`processPostprocessRequest`）通过 `request->external_inputs.empty() ? &request->image : nullptr` 决定传给 `CPU_POSTPROCESS` 的 `context.image`。如果只简单地在 GPU 完成后调用 `request->external_inputs.clear()`，会导致 `processPostprocessRequest` 误把 `&request->image`（非空指针、指向空 `cv::Mat`）传给后处理算子，破坏 `InferenceEngine.hpp:239` 声明的“后处理 `image` 为空”契约。

#### 1.3 精确修改方案
1. **`src/engine/priv/EngineTypes.hpp`**：
   在 `struct Request` 新增布尔标志，明确区分请求来源，不再把 `external_inputs.empty()` 当作请求类型标志：
   ```cpp
   bool           has_external_inputs{false};
   ExternalInputs external_inputs;
   ```
   并在 `priv` 命名空间新增辅助释放函数：
   ```cpp
   inline void releaseBatchExternalInputs(const BatchPtr &batch) noexcept
   {
       if (!batch)
       {
           return;
       }
       for (const auto &request : batch->requests)
       {
           if (request && !request->external_inputs.empty())
           {
               request->external_inputs.clear();
           }
       }
   }
   ```
2. **`src/engine/priv/EngineScheduler.cpp`**：
   在 `submitInternal` 构造 `request` 时：
   ```cpp
   request->has_external_inputs = !external.empty();
   request->external_inputs     = std::move(external);
   ```
   将第 112 行 `!transfer && request->external_inputs.empty()` 改为 `!transfer && !request->has_external_inputs`。
3. **`src/engine/priv/EngineExecution.cpp`**：
   - 第 25 行：`if (request->has_external_inputs && stage < PipelineStage::CUDA_POSTPROCESS) continue;`
   - 第 36 行：`request->has_external_inputs ? nullptr : &request->image,`
   - 第 51 行：`if (request->has_external_inputs) return;`
   - 第 508 行：`request->has_external_inputs ? nullptr : &request->image,`
   - （注意：第 113 行读取实际外部输入视图时仍检查 `if (!batch->requests[i]->has_external_inputs) continue;`，并直接 `inputs.at(pipeline_name)`）。
4. **`src/engine/priv/EngineSlotExecutor.cpp`**：
   - `completeSlot()`：
     - 正常路径：在 `cudaEventSynchronize(slot.d2h_done)` 返回 `cudaSuccess` 且未注入失败后、推入 `postprocess_queue_` **之前**调用 `releaseBatchExternalInputs(batch);`（此时 `compute_stream` 上的推理与 D2D/H2D 均早于 `compute_done -> d2h_done` 完成，GPU 已不再访问外部输入指针）。
     - 失败路径：在 `synchronizeSlot(slot);` 之后立即调用 `releaseBatchExternalInputs(batch);`。
   - `dispatcherLoop()`：
     - `state_reader_()` 为真、`acquireOutput()` 返回 `nullptr`、`acquireIdleSlot()` 返回 `nullptr` 三个提前失败分支，均调用 `releaseBatchExternalInputs(batch);`；
     - `catch (...)` 分支在 `synchronizeSlot(*slot);` 之后调用 `releaseBatchExternalInputs(batch);`。
   - 同步排查 `EngineStageWorkers::prepareLoop` / `failBatch`：当批在进入 GPU 前失败或取消时，也顺手清理 `request->external_inputs.clear()`，避免失败请求的 `owner` 在 `CompletionOrder` 排队滞留。

#### 1.4 单元测试要求（`tests/engine/TestEngineGpu.cpp`）
- 新增用例 `ExternalInputOwnerReleasesBeforeCpuPostprocessFinishes`：
  1. 注册一个带 `std::promise`/`std::future` 阻塞栅栏的 `CPU_POSTPROCESS` 算子（拦截在后处理阶段），同时验证 `context.image == nullptr`；
  2. 通过 `submit(ExternalInputs)` 提交带 `std::weak_ptr<const void>` 探针的 `owner`；
  3. 当请求卡在 `CPU_POSTPROCESS` 栅栏时，在测试主线程断言 `owner_weak.expired() == true`（证明 GPU 完成后、`CPU_POSTPROCESS` 结束前上游缓冲即已归还）；
  4. 释放栅栏，校验结果正常返回且无泄漏。

---

### Issue #2：`SlotExecutor::stop()` `noexcept` 下 `std::terminate` 风险与线程异常回滚缺口

#### 2.1 精确位置
- `src/engine/priv/EngineSlotExecutor.hpp:23-33`
- `src/engine/priv/EngineSlotExecutor.cpp:98-145, 412`

#### 2.2 根因
1. `stop()` 声明为 `noexcept`，但第 133 行写成 `for (auto &worker : completion_workers_) worker.join();`，未检查 `worker.joinable() && worker.get_id() != std::this_thread::get_id()`；若线程处于不可 join 状态或发生自 join，会直接触发 `std::terminate()`。
2. `startCompletionWorkers()`（第 98-107 行）循环 `emplace_back` 线程时缺少 `try/catch` 回滚：如果第 `k` 个线程构造抛 `std::system_error`，已创建的前 `k` 个 `completion_workers_` 不会收到 `dispatch_closed = true` 通知并回收。
3. `completeSlot()` 第 412 行 `batch->requests.front()` 未判空（而 `dispatcherLoop()` 第 282 行、`hostWorkerLoop()` 第 368 行均有 `batch->requests.empty() ? nullptr : batch->requests.front()` 防御）。

#### 2.3 精确修改方案
1. **`src/engine/priv/EngineSlotExecutor.cpp` — `startCompletionWorkers()`**：
   ```cpp
   void SlotExecutor::startCompletionWorkers()
   {
       std::lock_guard lock(lifecycle_mutex_);
       if (stop_requested_.load())
       {
           throw irt::Exception(irt::Status::INVALID_OPERATION, "SlotExecutor has stopped");
       }
       if (execution_domain_ == ExecutionDomain::Host || !completion_workers_.empty())
       {
           return;
       }
       try
       {
           completion_workers_.reserve(slots_.size());
           for (const auto &slot : slots_)
           {
               completion_workers_.emplace_back([this, ptr = slot.get()] { completeSlot(*ptr); });
           }
       }
       catch (...)
       {
           for (auto &slot : slots_)
           {
               if (slot)
               {
                   std::lock_guard slot_lock(slot->mutex);
                   slot->dispatch_closed = true;
                   slot->dispatched.notify_one();
               }
           }
           for (auto &worker : completion_workers_)
           {
               if (worker.joinable() && worker.get_id() != std::this_thread::get_id())
               {
                   worker.join();
               }
           }
           completion_workers_.clear();
           throw;
       }
   }
   ```
2. **`src/engine/priv/EngineSlotExecutor.cpp` — `stop()`**：
   将第 133 行改为：
   ```cpp
   for (auto &worker : completion_workers_)
   {
       if (worker.joinable() && worker.get_id() != std::this_thread::get_id())
       {
           worker.join();
       }
   }
   completion_workers_.clear();
   ```
   并在第 128 行增加 `if (slot)` 判空保护。
3. **`src/engine/priv/EngineSlotExecutor.cpp` — `completeSlot()` 第 412 行**：
   改为：
   ```cpp
   record_fault_(FaultStage::CompletionPoll, slot.device_id,
                 batch->requests.empty() ? nullptr : batch->requests.front(), error, fatal);
   ```

#### 2.4 单元测试要求（`tests/engine/TestEngineSlotExecutor.cpp`）
- 补充验证重复 `stop()`、未启动即 `stop()`、以及 `Host` 域多 slot 并发启动/停止幂等性与 `snapshot()` 线程数归零校验。

---

### Issue #3：`EngineSlot.cpp` 设备显存门禁存在 `size_t` 无符号下溢隐患

#### 3.1 精确位置
- `src/engine/priv/EngineSlot.cpp:426`

#### 3.2 根因
当前代码：
```cpp
if (config.device_memory_limit_bytes != 0
    && total_device_bytes > config.device_memory_limit_bytes - reserved_activation_bytes)
```
如果外部调用方或单测直接调用 `initializeEngineSlot()` 且传入 `reserved_activation_bytes > config.device_memory_limit_bytes`，右侧减法发生 `size_t` 无符号下溢（回绕到接近 `SIZE_MAX`），条件判为 `false`，导致预算检查失效并继续执行 `cudaMallocAsync`。

#### 3.3 精确修改方案
修改 `src/engine/priv/EngineSlot.cpp:423-432`：
```cpp
const size_t existing_device_bytes = device_arena_bytes_by_device[slot.device_id];
const size_t total_device_bytes
    = irt::checkedSizeAdd(existing_device_bytes, arena_bytes, "Device memory pool capacity");
const size_t total_budget_usage
    = irt::checkedSizeAdd(total_device_bytes, reserved_activation_bytes, "Total device memory budget");
if (config.device_memory_limit_bytes != 0 && total_budget_usage > config.device_memory_limit_bytes)
{
    throw irt::Exception(
        irt::Status::ERROR_OUT_OF_MEMORY,
        "Configured device memory pool limit (%zu bytes) is insufficient for session workspaces (%zu bytes) and "
        "execution arenas (%zu bytes)",
        config.device_memory_limit_bytes, reserved_activation_bytes, total_device_bytes);
}
```

#### 3.4 单元测试要求（`tests/engine/TestEngineRuntimeFactory.cpp`）
- 新增单测：直接调用 `initializeEngineSlot`（或通过 `FakeRuntimePlan` 注入 `session_device_memory_bytes`）验证当 `reserved_activation_bytes > config.device_memory_limit_bytes` 或 `arena + activation > limit` 时必然抛出 `irt::Status::ERROR_OUT_OF_MEMORY`。

---

### Issue #4：`EngineConfig::runtime` 与 `device_id` 在 C++ 直构场景下静默分歧

#### 4.1 精确位置
- `src/engine/include/inferrt/engine/EngineConfig.hpp:44-52`
- `src/engine/EngineConfig.cpp:225, 250-300`
- `src/engine/InferenceEngine.cpp:272-276, 320-325`

#### 4.2 根因
- JSON 加载路径（`EngineConfig::load` 第 225 行）会把 `parsed.deviceId()` 同步写入 `config.device_id`；
- 但 C++ 调用方构造 `EngineConfig` 后，若仅写了 `config.runtime = irt::model::ModelRuntime::parse("tensorrt:1");` 而未手动改 `config.device_id`（保持默认值 `0`），`InferenceEngine::Impl::start()` 第 274/323 行读取的是 `config_.device_id`（`0`），导致引擎**静默在 GPU 0 上创建并运行**，与用户显式指定的 `tensorrt:1` 违背。

#### 4.3 精确修改方案
1. **在 `EngineConfig.hpp` 明确语义并补充辅助解析方法**（或在 `EngineConfig.cpp` 校验）：
   - 当 `device_ids.empty() && runtime.isGpu()` 时：
     - 若 `device_id != 0 && runtime.deviceId() != 0 && device_id != runtime.deviceId()`：在 `EngineConfig::validate()` 直接抛出 `ERROR_INVALID_ARGUMENT`（`"Conflicting EngineConfig::device_id (%d) and runtime device id (%d)"`），拒绝静默分歧；
     - 在 `EngineConfig` 新增只读辅助方法 `[[nodiscard]] int resolvedDeviceId() const noexcept`（或内部统一解析逻辑）：
       - `runtime.isCpu()` → 返回 `0`；
       - `runtime.isGpu()` → 若 `device_id == 0 && runtime.deviceId() != 0` 返回 `runtime.deviceId()`，否则返回 `device_id`（兼容既有只改 `config.device_id = 1` 的老代码，同时也尊重只改 `config.runtime = ModelRuntime::parse("tensorrt:1")` 的新代码）。
   - 同时当 `runtime.isCpu()` 且 `device_ids` 包含非零项或多项且未注入多 Plan 时，校验语义清晰一致（避免误导）。
2. **`src/engine/InferenceEngine.cpp:272-276, 320-325`**：
   将两处 `(config_.runtime.isCpu() ? 0 : config_.device_id)` 统一替换为 `config_.resolvedDeviceId()`。
3. **`src/engine/include/inferrt/engine/EngineConfig.hpp`**：
   更新 `runtime` 与 `device_id` 字段注释，明确两者冲突时的报错规则与解析优先级。

#### 4.4 单元测试要求（`tests/engine/TestEngine.cpp`）
- 新增 `EngineConfigTest::ResolvesRuntimeDeviceIdAndRejectsConflictingDeviceIds`：
  1. 仅设 `config.device_id = 1`（`runtime` 默认 `tensorrt:0`）→ `resolvedDeviceId() == 1` 且 `validate()` 通过；
  2. 仅设 `config.runtime = ModelRuntime::parse("tensorrt:2")`（`device_id` 默认 `0`）→ `resolvedDeviceId() == 2` 且 `validate()` 通过；
  3. 同时设 `config.device_id = 1` 与 `config.runtime = ModelRuntime::parse("tensorrt:2")` → `validate()` 抛出 `ERROR_INVALID_ARGUMENT`；
  4. `config.runtime = ModelRuntime::parse("onnxruntime:cpu")` → `resolvedDeviceId() == 0`。

---

## 3. Batch B：中优先级契约一致性与边界校验补齐

### Issue #5：权重直载分支绕过了静态 batch 与 `output_tensor_names` 校验

#### 3.1 精确位置
- `src/engine/priv/ModelRuntimePlan.cpp:124-131, 159-174`
- `src/engine/InferenceEngine.cpp:336-350`

#### 3.2 根因
`CreateEngineRuntimePlan()`（`ModelRuntimePlan.cpp:124-131`）检测到 `irt::model::isModelWeightsFile(config.engine_file)` 时，直接创建 `IModel` 并返回，完全跳过了 `ModelRuntimePlan` 构造函数中对以下三项的校验：
1. `inputs()` / `outputs()` 非空且全为支持的 `TensorDataType`；
2. 静态模型 `fixed_batch > 0` 时要求 `config.min_batch_size == fixed_batch && config.max_batch_size == fixed_batch`；
3. `config.output_tensor_names` 中声明的每个输出名都实际存在于 `plan->outputs()` 中。

同样地，外部通过 `InferenceEngine::create(config, pipeline, external_plan)` 注入 Plan 时，也没有对 `config.output_tensor_names` 存在性做校验。

#### 3.3 精确修改方案
1. 在 `src/engine/priv/ModelRuntimePlan.cpp` 抽出公共校验函数 `validateRuntimePlanContract(const irt::IExecutionPlan &plan, const EngineConfig &config, const char *backend_label)`：
   - 校验 `inputs` / `outputs` 非空、`validateSupportedDataTypes`；
   - 校验 `fixed_batch = plan.capabilities().fixed_batch_size`：`if (fixed_batch > 0 && (config.min_batch_size != fixed_batch || config.max_batch_size != fixed_batch))` 抛 `ERROR_INVALID_ARGUMENT`；
   - 校验 `config.output_tensor_names` 全部存在于 `outputs` 中。
2. `ModelRuntimePlan` 构造函数与 `CreateEngineRuntimePlan` 的权重直载分支（`model->buildOrLoad(...)` 之后）统一调用 `validateRuntimePlanContract()`。
3. 在 `InferenceEngine::Impl::start()` 中对已收齐的 `resources.runtime_plans` 也补充校验 `config_.output_tensor_names` 存在性（注意：外部注入静态 batch 计划搭配 `StaticBatchPolicy::Pad` 时，既有测试 `InjectedHostPlanTest::PadsStaticBatchOnHostDomainAndMaterializesOnlyValidRequests` 配置的是 `min=1, max=2, fixed_batch=2`，**因此外部注入路径必须继续允许 `max_batch_size <= fixed_batch_size` 且不应用 `min == fixed_batch` 的严格拒绝**，仅校验 `max_batch_size <= fixed_batch_size` 与 `output_tensor_names` 存在性！）。

#### 3.4 单元测试要求（`tests/engine/TestEngineRuntimeFactory.cpp`）
- 验证配置了不存在的 `config.output_tensor_names = {"missing_out"}` 时，注入外部 Plan 也在 `start()` 期抛出 `ERROR_INVALID_ARGUMENT` 并干净回滚至 `EngineState::Failed`。

---

### Issue #6：`ResizeOperator` 的 `crop_to_input == true` 路径缺少模式与输出容量校验

#### 3.1 精确位置
- `src/engine/BuiltinOperators.cpp:855-869`（`ResizeOperator::execute`）
- `src/engine/BuiltinOperators.cpp:1215-1235`（`registerBuiltinOperators` 中 `cvcuda.resize` validator）

#### 3.2 根因
`ResizeOptions` 新增了 `bool crop_to_input{false};`，执行时进入 `irt::cvcuda::resizeRegion(...)` 快路径，但该分支在 `return;` 前漏掉了：
1. `options_.preprocess.padding_mode == irt::PaddingMode::CenterCrop` 校验；
2. `destination.desc.width() == options_.preprocess.input_width && destination.desc.height() == options_.preprocess.input_height` 校验；
3. `destination.desc.byteSize() <= destination.bytes_per_request`（或 `==`）容量校验。

#### 3.3 精确修改方案
1. 在 `ResizeOperator` 构造函数与 `cvcuda.resize` 的 `OperatorValidator` 中同时加入：
   ```cpp
   if (options_.crop_to_input && options_.preprocess.padding_mode != irt::PaddingMode::CenterCrop)
   {
       throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                            "cvcuda.resize crop_to_input requires CenterCrop padding mode");
   }
   ```
2. 在 `ResizeOperator::execute` 的 `if (options_.crop_to_input)` 分支内，调用 `irt::cvcuda::resizeRegion` 前补充：
   ```cpp
   if (destination.desc.width() != options_.preprocess.input_width
       || destination.desc.height() != options_.preprocess.input_height)
   {
       throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                            "cvcuda.resize crop_to_input output tensor must match PreprocessSpec input dimensions");
   }
   if (destination.desc.byteSize() > destination.bytes_per_request)
   {
       throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                            "cvcuda.resize crop_to_input destination capacity (%zu) is smaller than required (%zu)",
                            destination.bytes_per_request, destination.desc.byteSize());
   }
   ```

#### 3.4 单元测试要求（`tests/engine/TestEngine.cpp`）
- 在 `PipelinePlanTest` / `BuiltinOperatorsTest` 补充用例：
  1. `ResizeOptions{direct_resize_spec, /*crop_to_input=*/true}` 在 `PipelineBuilder::build()` 期抛出 `ERROR_INVALID_ARGUMENT`；
  2. `CenterCrop` + `crop_to_input = true` 搭配错误目标尺寸的 `destination` 张量在 `execute()` 时抛出 `ERROR_INVALID_ARGUMENT`。

---

### Issue #7：`InferenceResult::findTensorView()` 遇空/动态 `float_descriptors` 会意外抛异常

#### 3.1 精确位置
- `src/engine/InferenceEngine.cpp:740-760`

#### 3.2 根因
第 749 行直接对用户可修改的公开成员 `float_descriptors` 调用 `found->second.byteSize()`：
```cpp
if (const auto found = float_descriptors.find(name);
    found != float_descriptors.end() && found->second.byteSize() == bytes)
```
如果 `found->second` 是默认构造（`shape.empty()`）、包含动态维度（`shape.isDynamic()`）、或者 `data_type != F32`，`byteSize()` 会直接抛 `irt::Exception`，破坏 `findTensorView()` 作为安全查询接口的预期（原本声明为 `noexcept`，后来去掉了 `noexcept` 就是因为这个隐患）。

#### 3.3 精确修改方案
在调用 `byteSize()` 前增加防御前置检查（并确保不因畸形描述符崩溃或错配数据类型）：
```cpp
if (const auto found = float_descriptors.find(name);
    found != float_descriptors.end() && found->second.data_type == irt::TensorDataType::F32
    && !found->second.shape.empty() && !found->second.shape.isDynamic()
    && found->second.byteSize() == bytes)
{
    desc = found->second;
}
```
同时，若 `vec.empty()`，直接跳过 `float_descriptors` 覆盖，保持 `data == nullptr, capacity_batch == 0`。

#### 3.4 单元测试要求（`tests/engine/TestEngine.cpp`）
- 在 `InferenceResultTest::FindTensorViewReadsBothFloatOutputsAndTypedTensors` 追加断言：
  1. `float_descriptors["logits"]` 为合法多维 F32 `Shape{1, 2}` 时，`findTensorView("logits")` 返回该多维形状；
  2. `float_descriptors["logits"]` 为默认空 `TensorDesc{}`、动态 `Shape{-1, 2}` 或非 F32 类型时，`findTensorView("logits")` **不抛异常**且安全回退到 1D `F32 Shape{2}`。

---

### Issue #8：`ExternalInputs` 校验拒绝 `capacity_bytes == 0`，且 `dataForRequest(i)` 未判空

#### 3.1 精确位置
- `src/engine/InferenceEngine.cpp:477-481`
- `src/engine/priv/EngineExecution.cpp:128-131`

#### 3.2 根因
1. `src/core/include/inferrt/core/Tensor.hpp:442` 规定 `BufferView::capacity_bytes == 0` 表示调用方未显式暴露底层分配上限（`BufferView::byteSize()` 也遵循该契约）。但 `InferenceEngine::Impl::submit(ExternalInputs)` 第 480 行写成 `view.capacity_bytes < view.bytes_per_request`，导致用 4 参数聚合构造 `BufferView{ptr, desc, bytes, 1}` 的合法输入被误拒。
2. `EngineExecution.cpp:129` `cudaMemcpyAsync(model_input->second.dataForRequest(i), ...)` 未对 `dataForRequest(i)` 的返回值做 `nullptr` 检查（当 `i >= capacity_batch` 或视图损坏时会直接向 CUDA 驱动传入空指针）。

#### 3.3 精确修改方案
1. **`src/engine/InferenceEngine.cpp:480`**：
   将 `view.capacity_bytes < view.bytes_per_request` 改为：
   ```cpp
   (view.capacity_bytes != 0 && view.capacity_bytes < view.bytes_per_request)
   ```
   并在同处补充：若 `!device && input.ready != nullptr`，确认 `ready` 事件仅配合异步流同步使用（`cudaStreamWaitEvent` 同样支持等待主机侧或生产者事件，保持允许即可，但须校验 `view.byteSize() == expected.byteSize()`）。
2. **`src/engine/priv/EngineExecution.cpp:128-131`**：
   ```cpp
   void *dst = model_input->second.dataForRequest(i);
   if (dst == nullptr)
   {
       throw irt::Exception(irt::Status::ERROR_INTERNAL,
                            "External model input slot %d exceeds device tensor capacity: %s",
                            i, pipeline_name.c_str());
   }
   const auto kind = view.desc.memory_kind == MemoryKind::DEVICE ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
   irt::model::checkCuda(
       cudaMemcpyAsync(dst, view.data, view.bytes_per_request, kind, slot.compute_stream),
       "gather external model input");
   ```

#### 3.4 单元测试要求（`tests/engine/TestEngineGpu.cpp`）
- 补充 `ExternalInputAcceptsZeroCapacityBytesView`：构造 `BufferView{d_ptr, desc, bytes, 1}`（`capacity_bytes == 0`）提交 `submit(ExternalInputs)`，验证可正常通过校验并产出正确推理结果；同时验证 `capacity_bytes = bytes - 1`（非零且不足）仍被拒绝。

---

## 4. Batch C：低优先级并发性能、线程统计一致性与文档打磨

### Issue #9：锁粒度优化、纯外部 `PINNED_HOST` 批 H2D 重叠与线程池回收一致性

#### 4.1 精确位置
1. `src/engine/priv/EngineScheduler.cpp:102-110`（`DropNewest` 嵌套持锁）
2. `src/engine/priv/EngineExecution.cpp:95-140`（`PINNED_HOST` 外部输入 H2D 流选择）
3. `src/engine/priv/EngineStageWorkers.cpp:119-167`（`workers_.clear()`）
4. `src/engine/priv/EngineSlotExecutor.hpp:23-33`, `EngineSlotExecutor.cpp:150-165`, `InferenceEngine.cpp:702-715`（`joinable_completion_workers`）

#### 4.2 精确修改方案
1. **`EngineScheduler::submitInternal()` 的 `DropNewest` 分支解锁后交付**：
   ```cpp
   if (full() && config_.queue_policy == QueuePolicy::DropNewest)
   {
       request->id                    = next_request_id_++;
       request->preserve_source_order = false;
       lock.unlock();
       completions_.registerRequest(request);
       completions_.completeFailure(request, droppedError(), FailureKind::Dropped);
       return {request->id, std::move(future)};
   }
   ```
   > 安全性说明：`request` 从未进入 `requests_`，释放 `scheduler.mutex_` 后不存在其他线程竞争，且避免在持有全局入队锁期间触发 `CompletionOrder::fulfill()` 的 `promise.set_exception()` 唤醒。

2. **纯 `ExternalInputs` 批次的 `PINNED_HOST` 走 `h2d_stream`（含 `DeviceArena` 混叠保护）**：
   - **严禁对混合批次（部分普通图像 + 部分外部输入）把外部输入拷到 `h2d_stream`**：在多阶段 `CUDA_PREPROCESS` 流水线（如 `upload -> resize -> cvt_color -> normalize`）中，`DeviceArena` 允许 `model_input` 复用早先释放的 `device_image` 块；若在 `CUDA_PREPROCESS` 完成前用 `h2d_stream` 写 `model_input`，会踩踏普通图像请求的 `device_image`。
   - **安全优化条件**：计算 `const bool all_external = std::all_of(batch->requests.begin(), batch->requests.end(), [](const RequestPtr &r) { return r && r->has_external_inputs; });`：
     - 当 `all_external == true` 时，`H2D` 与 `CUDA_PREPROCESS` 节点对全批均被跳过，`device_image` 不会被触碰；此时可将所有 `MemoryKind::PINNED_HOST` 外部输入（若有 `input.ready`，在 `h2d_stream` 上 `cudaStreamWaitEvent`）在 `slot.h2d_stream` 上异步 `cudaMemcpyHostToDevice` 写入 `model_input`，再由紧随其后的 `cudaEventRecord(slot.h2d_done, slot.h2d_stream)` → `cudaStreamWaitEvent(slot.compute_stream, slot.h2d_done, 0)` 衔接 `executeSession`，恢复 3-stream H2D/Compute 重叠；
     - 当 `all_external == false`（混合批次）时，保持在 `CUDA_PREPROCESS` 之后的 `slot.compute_stream` 上汇入外部输入，确保零混叠风险。
   - **事件归还联动**：若启用了 `all_external` 的 `h2d_stream` 拷贝，且该批全部为 `PINNED_HOST`（无 `DEVICE` 零拷贝直绑），`completeSlot` 在 `h2d_done` 后即可确保主机侧 `PINNED_HOST` 已被 DMA 读完，但统一在 `d2h_done` 后调用 `releaseBatchExternalInputs(batch)` 依然覆盖所有 `PINNED_HOST` 与 `DEVICE` 零拷贝场景且实现最简、零竞态。

3. **`EngineStageWorkers` 停止/回滚后清空线程数组**：
   - `startPrepare` 的 `catch` 与 `stopPrepare` 在 `joinWorkers(prepare_workers_);` 后补充 `prepare_workers_.clear();`；
   - `startPostprocess` 的 `catch` 与 `stopPostprocess` 在 `joinWorkers(postprocess_workers_);` 后补充 `postprocess_workers_.clear();`。
   - 效果：与 `SlotExecutor::stop()` 保持一致，避免 `stopPrepare()` 后 `snapshot().prepare_worker_count` 仍显示非零而 `joinable_prepare_workers` 为 `0` 的割裂状态。

4. **`SlotExecutor::Snapshot` 精确区分 `completion_worker_count` 与 `joinable_completion_workers`**：
   - `EngineSlotExecutor.hpp` 的 `Snapshot` 增加 `size_t joinable_completion_workers{0};`（保留 `completion_workers` 或统一命名并同步修改 `TestEngineSlotExecutor.cpp` 与 `InferenceEngine.cpp`）；
   - `EngineSlotExecutor.cpp::snapshot()` 用 `std::count_if` 统计 `completion_workers_` 中 `worker.joinable()` 的实际数量；
   - `InferenceEngine.cpp::metrics()` 将 `joinable_thread_count` 改为加 `slot_snapshot.joinable_completion_workers`。

#### 4.3 单元测试要求
- `TestEngineSlotExecutor.cpp`：校验 `snapshot().joinable_completion_workers` 在启动时等于 `slots.size()`、停止后等于 `0`；
- `TestEngine.cpp`：在 `EngineStageWorkersTest` 中验证 `stopPrepare()` / `stopPostprocess()` 后 `prepare_worker_count == 0`、`postprocess_worker_count == 0`；
- `TestEngineGpu.cpp`：在多阶段 `CUDA_PREPROCESS`（`DirectResize`：`upload -> resize -> cvt_color -> normalize`）流水线上验证**纯 `PINNED_HOST` 外部批**与**普通图像 + `PINNED_HOST` 外部输入混合批**结果均逐元素准确，无显存踩踏。

---

### Issue #10：文档契约对齐与 `EngineMetricsSnapshot` 激活显存可观测性补齐

#### 4.1 精确位置
- `src/engine/include/inferrt/engine/Pipeline.hpp:61-67`
- `src/engine/include/inferrt/engine/InferenceEngine.hpp:137-170`
- `src/engine/InferenceEngine.cpp:170-240, 354-370, 665-720`

#### 4.2 精确修改方案
1. **对齐 `ModelOutputMode` 公共头注释（`Pipeline.hpp:61-67`）**：
   明确写清 `PipelineBuilder::build()` 第 675 行的自动推导行为：
   - 未显式调用 `setModelOutputMode()` 且流水线中存在节点消费 `model.*` 并通过 `addResult()` 绑定了结果时，自动采用 `ModelOutputMode::ExplicitOnly`（避免误拷贝未请求的原始模型大输出）；
   - 若调用方希望在绑定 `addResult()` 的同时仍保留全部原始模型输出，可显式调用 `setModelOutputMode(ModelOutputMode::All)`。
2. **`EngineMetricsSnapshot` 补充 `session_device_memory_bytes`**：
   - `InferenceEngine.hpp` 的 `EngineMetricsSnapshot` 在 `device_arena_bytes` 后新增：
     ```cpp
     size_t session_device_memory_bytes{0}; ///< 各执行槽上报的后端会话激活工作区设备显存总估算字节数。
     ```
   - `InferenceEngine.cpp`：
     - `Impl` 与 `StartResources` 新增 `size_t session_device_memory_bytes_{0};` / `size_t session_device_memory_bytes{0};`；
     - `start()` 在累加 `activation_by_device` 时同步使用 `irt::checkedSizeAdd` 汇总 `resources.session_device_memory_bytes`；
     - `commit()` 写入 `impl.session_device_memory_bytes_`；`start()` 开头与 `shutdown()` 清零；
     - `metrics()` 填充 `snapshot.session_device_memory_bytes = session_device_memory_bytes_;`。

#### 4.3 单元测试要求
- `TestEngineRuntimeFactory.cpp`：在带 `session_device_memory_bytes = 4096` 的模拟 `IExecutionPlan` 上启动 `execution_slots = 2`，断言 `engine->metrics().session_device_memory_bytes == 8192U`，且 `shutdown()` 后归零。

---

## 5. 完整验证与交付检查清单

请在每完成一个 Batch 后执行对应构建与测试；全部完成后执行全量验证并记录到 `WORKLOG.md`：

```powershell
# 1. 定向编译 core / cvcuda / model / engine 及全部 engine 单元测试与样例
cmake --build --preset full-release --target inferrt_core inferrt_cvcuda inferrt_model inferrt_engine inferrt_test_core inferrt_test_engine inferrt_sample_engine inferrt_benchmark_engine

# 2. 运行 core 与 engine 全量单元测试（含 GPU 回归用例）
ctest --test-dir build -C Release -R "core|engine" --output-on-failure

# 3. 运行静态质量门禁（校验公共头零私有/后端泄漏、CMake 与 CUDA 规则）
python tools/quality_gates.py
```

### 验收标准
- [ ] `ctest -R "core|engine"` 零失败，且上述 #1 ~ #10 新增回归单测全部通过（GPU 机器上无非预期 `SKIP`）；
- [ ] `python tools/quality_gates.py` 全部通过；
- [ ] `git diff src/engine/include` 确认无私有头、无 TensorRT/ORT/OpenVINO 符号泄漏、无既有公开 API 破坏性变更；
- [ ] 将本次修复与实测命令结果同步记入根目录 `WORKLOG.md`。
