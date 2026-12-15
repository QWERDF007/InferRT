(component-core)=
# core 核心契约

`InferRT::core` 是所有上层模块的共享基础层，零 CUDA、零 OpenCV 依赖，定义统一张量描述、受检算术、预处理几何、错误状态与后端无关执行契约。

<!-- AUTO_COMPONENT_SPEC -->

## 核心 API 与职责边界

### 1. 张量契约 (`Tensor.hpp`)

- `TensorDataType` / `DType`：`U8`、`I8`、`F16`、`F32`、`I32`、`I64`、`Bool`。
- `TensorLayout` / `Layout`：`HWC`、`NCHW`、`NHWC`、`CHW`、`Opaque`、`RawBytes`。
- `MemoryKind`：`HOST`、`DEVICE`、`PINNED_HOST`。
- `Shape`：`elementCount()` 拒绝空形状或任意 `<= 0` 维度（包含动态维度）。
- `TensorDesc`：封装形状、数据类型、布局与内存位置，`byteSize()` 执行溢出检查乘法。
- `BufferView`：`dataForRequest(request_index)` 进行越界检查，溢出或超过 `capacity_bytes` 时返回 `nullptr`。

### 2. 预处理几何 (`PreprocessSpec.hpp`)

- `PreprocessSpec`：统一描述目标宽高、色彩转换（`ColorFormat`）、插值（`Interpolation`）、几何模式（`PaddingMode`：`DirectResize`/`Letterbox`/`CenterCrop`）、`pad_after_normalize` 与均值方差。
- `resolvePreprocessGeometry(spec, source_width, source_height)`：为 CPU 与 CUDA 后端产出一致的 `PreprocessGeometry`。详情参见 {doc}`../concepts/preprocess_geometry`。

### 3. 执行契约 (`ExecutionContract.hpp`)

- 四大抽象接口：`IExecutionDescriptor`、`IExecutionPlan`、`IExecutableModel`、`ITensorRuntimeSession`。
- `normalizeExecutionBuffers(buffers, inputs, outputs)`：将具名 `BufferView` 重排为“先输入后输出”规范序列并验证匹配。

### 4. 错误状态、异常与版本 (`Status.h` / `Status.hpp` / `Exception.hpp` / `Version.h`)

- `IRTStatus`（C 枚举）与 `irt::Status`（强类型 C++ 枚举）；
- `GetLastError()` / `GetLastErrorMessage()` 读取并重置 TLS 错误，`PeekAtLastError()` / `PeekAtLastErrorMessage()` 只读不重置；
- `ProtectCall` 在 C ABI 边界捕获所有 C++ 异常并转写 TLS；
- `GetVersionString()`、`GetBranchString()`、`GetCommitHashString()`、`GetFullVersionString()`、`GetBuildTimeString()` 返回构建期配置固化的版本串。

## 最小使用示例

```cpp
#include <inferrt/core/PreprocessSpec.hpp>
#include <inferrt/core/Tensor.hpp>
#include <inferrt/core/Version.h>

irt::PreprocessSpec spec;
spec.input_width  = 640;
spec.input_height = 640;
spec.padding_mode = irt::PaddingMode::Letterbox;
const auto geo = irt::resolvePreprocessGeometry(spec, 1920, 1080);
```
