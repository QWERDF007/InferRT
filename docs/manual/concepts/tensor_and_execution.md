(concepts-tensor-and-execution)=
# 张量契约、错误边界与执行接口

`InferRT::core` 是全栈数据类型、内存布局、状态传播和模型/引擎执行契约的单一真相源。

![核心张量 SSOT 与后端无关执行契约](../_images/execution_contract.svg)

## 1. 核心张量描述与溢出安全算术

定义在 `inferrt/core/Tensor.hpp`：

- **`TensorDataType`（别名 `DType`）**：`U8`（1B）、`I8`（1B）、`F16`（2B）、`F32`（4B）、`I32`（4B）、`I64`（8B）、`Bool`（1B）。
- **`TensorLayout`（别名 `Layout`）**：`HWC`、`NCHW`、`NHWC`、`CHW`、`Opaque`、`RawBytes`。
- **`MemoryKind`**：`HOST`、`DEVICE`、`PINNED_HOST`。
- **受检算术工具**：`checkedSizeAdd`、`checkedSizeMul`、`checkedSizeProduct`、`checkedSizeToInt`、`checkedInt64ToSize`、`checkedSizeToInt64` 在溢出或负数窄化时统一抛出 `irt::Exception(Status::ERROR_INVALID_ARGUMENT, ...)`。
- **`Shape` 与 `TensorDesc`**：
  - `Shape::elementCount()` 拒绝空形状与任意 `<= 0` 维度（包含动态负维度，防止未解析形状直接参与内存分配）。
  - `TensorDesc(dtype, layout, memory_kind, width, height, channels)` 按 `NCHW` / `CHW` 构造 `{c, h, w}`，按 `NHWC` / `HWC` 构造 `{h, w, c}`。带批时使用显式 `Shape`，在 `NCHW` 或 `NHWC` 最前面加批次维；`byteSize()` 通过 `checkedSizeMul(elementCount(), dataTypeSize(dtype))` 计算字节数。
- **`BufferView`**：
  - 非拥有视图，承载指针、`TensorDesc`、`capacity_bytes`、`bytes_per_request`（或由 `desc` 推导）及可选张量名 `name`。
  - `dataForRequest(request_index)` 进行乘法与边界检查：溢出或超出 `capacity_bytes` 时返回 `nullptr`（不抛异常），供批量执行切片使用。
  - `capacity_bytes == 0` 表示调用方未显式声明容量上限，跳过上界校验。

## 2. 后端无关四执行接口

定义在 `inferrt/core/ExecutionContract.hpp`：

1. **`IExecutionDescriptor`**：只读查询 `inputs()` 与 `outputs()` 返回 `std::vector<TensorInfo>`（规范顺序）。
2. **`IExecutionPlan`（继承 `IExecutionDescriptor`）**：不可变共享执行计划，提供 `capabilities()`（`supports_dynamic_batch`、`supports_feature_outputs`、`fixed_batch_size`）、`createSession()` 与 `executeSession(session, buffers, options)`。
3. **`IExecutableModel`（继承 `IExecutionPlan`）**：面向直接执行路径，提供 `setInputShape(name, shape)` 与 `execute(buffers, ExecuteOptions)`。
4. **`ITensorRuntimeSession`**：每个并发调用方或 Engine `ExecutionSlot` 独占的可变会话，独立持有 `setTensorShape()`、`tensorShape()`、`tensorDataType()` 与 `execute()` 状态。

`ExecuteOptions` 通过不透明 `std::uintptr_t stream{0}` 与 `bool non_blocking{false}` 传递执行流，使 `core` 无需引入 `cuda_runtime.h`。

`normalizeExecutionBuffers(buffers, inputs, outputs)` 负责将调用方传入的具名 `BufferView` 列表重新排列为“先输入、后输出”的规范顺序，并校验形状与类型。视图可省略批次维，固定批量要求 `capacity_batch` 至少覆盖声明的批量，即使其他维度为动态值。`Opaque` 只表示轴语义未指定，仍校验数据类型和形状。通过 `BufferView::fromBytes` 构造的 `RawBytes` 表示原始分配，检查内存域、字节描述和静态容量。

## 3. 异常与 C ABI 错误传播边界

定义在 `inferrt/core/Status.h`、`Status.hpp` 与 `Exception.hpp`：

- C++ 内部统一抛出值语义异常 `irt::Exception`，其内部格式化缓冲区大小受 `IRT_MAX_STATUS_MESSAGE_LENGTH`（256 字节含 `\0`）限制。
- 面向 C 风格或 DLL 边界的算子（如 `irt::cvcuda::*` 自由函数）通过 `ProtectCall` 模板捕获所有 C++ 异常，写入每线程独立的 `CoreTLS` 并返回 `IRTStatus`（例如 `IRT_ERROR_INVALID_ARGUMENT`）。
- 完整状态码清单、Windows `ERROR_` 宏避让规则及 `GetLastError` / `PeekAtLastError` 差异请参阅 {doc}`../reference/error_codes`。
