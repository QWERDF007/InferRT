(reference-error-codes)=
# 错误码与状态语义参考

InferRT 在 C ABI 边界使用枚举 `IRTStatus` 与每线程独立的线程局部错误状态（TLS），在 C++ 公共接口中使用强类型枚举 `irt::Status` 与异常类 `irt::Exception`。

## IRTStatus 与 irt::Status 全量对照表

定义于 `inferrt/core/Status.h` 与 `inferrt/core/Status.hpp`：

| 整数值 | C 状态码 (`IRTStatus`) | C++ 枚举 (`irt::Status`) | 语义与典型触发场景 |
| --- | --- | --- | --- |
| `0` | `IRT_SUCCESS` | `Status::SUCCESS` | 运算成功。 |
| `1` | `IRT_ERROR_NOT_IMPLEMENTED` | `Status::ERROR_NOT_IMPLEMENTED` | 功能未实现（例如 `tensorrt:cpu`、SAM3 原生建图、moved-from CVCUDA 实例调用、不支持的 B-spline 次数）。 |
| `2` | `IRT_ERROR_INVALID_ARGUMENT` | `Status::ERROR_INVALID_ARGUMENT` | 参数非法（空指针、非正维度、溢出计算、`stddev` 为零、自交多边形、不匹配的矩阵形状）。 |
| `3` | `IRT_ERROR_INVALID_OPERATION` | `Status::INVALID_OPERATION` | 当前对象状态不允许该操作（未加载模型/索引、已冻结 `OperatorRegistry`、`DinoEngine` 取消操作）。 |
| `4` | `IRT_ERROR_DEVICE` | `Status::ERROR_DEVICE` | 设备或后端错误（CUDA API / TensorRT / ONNX Runtime / OpenVINO 失败、请求 CUDA 扫描但无可用设备）。 |
| `5` | `IRT_ERROR_NOT_READY` | `Status::NOT_READY` | 资源未就绪或拒绝（如 `QueuePolicy::Reject` 队列满时 `Engine::submit`）。 |
| `6` | `IRT_ERROR_OUT_OF_MEMORY` | `Status::ERROR_OUT_OF_MEMORY` | 主机或设备内存不足（含 CUDA OOM 映射）。 |
| `7` | `IRT_ERROR_INTERNAL` | `Status::ERROR_INTERNAL` | 内部未指定错误或运行时故障。 |
| `8` | `IRT_ERROR_UNKNOWN` | `Status::UNKNOWN` | 未知错误（兜底异常捕获）。 |

```{note}
**Windows SDK 宏避让说明**：`irt::Status` 中的 `INVALID_OPERATION`、`NOT_READY` 与 `UNKNOWN` 刻意省略了 `ERROR_` 前缀，以避免与 Windows SDK 头文件（`<winerror.h>`）中的 `ERROR_INVALID_OPERATION`、`ERROR_NOT_READY`、`ERROR_UNKNOWN` 宏发生预处理器冲突。
```

## 线程局部状态读取规则 (`Status.h`)

- **`GetLastError()` / `GetLastErrorMessage(msg, len)`**：返回当前线程最后一次失败状态码（及消息）后，**立即将本线程 TLS 重置为 `IRT_SUCCESS`**；连续调用第二次将返回 `IRT_SUCCESS`。
- **`PeekAtLastError()` / `PeekAtLastErrorMessage(msg, len)`**：仅查看当前线程最后一次错误，**不重置 TLS**。
- **`StatusGetName(status)`**：返回可读状态名字符串；返回指针在同一线程下一次调用前有效，调用方不应 `free`。
- **消息长度上限**：`IRT_MAX_STATUS_MESSAGE_LENGTH` 固定为 `256` 字节（包含末尾 `\0` 终止符），超出部分截断保底 `\0`。

## C++ 与 Python 错误映射

- C++ 公共接口主要通过抛出 `irt::Exception`（携带 `Status` 与格式化消息）报告错误；
- `cvcuda` 自由函数通过 `ProtectCall` 捕获所有 C++ 异常写入 TLS 并返回 `IRTStatus`；
- Python 扩展将 `irt::Exception` 分别映射为 `inferrt_model_py.InferRTError` 与 `inferrt_ops_py.InferRTOpsError`。
