(component-util)=
# util 通用基础

`InferRT::util` 为上层组件提供错误检查宏、文件与 JSON 清单工具、根目录探测、字符串清洗、单调计时以及无 NVML 导入库依赖的设备信息查询。

<!-- AUTO_COMPONENT_SPEC -->

## 核心能力速查

| 头文件 | 主要符号 | 用途与关键约束 |
| --- | --- | --- |
| `CheckError.hpp` | `IRT_CHECK_THROW`、`IRT_CHECK_LOG`、`CheckSucceeded` | 通用错误检查模板与诊断拼接；不对表达式重复求值；通用头不依赖 CUDA SDK。 |
| `CudaCheckError.hpp` | `CheckSucceeded(cudaError_t)`、`TranslateError` | 显式包含后为 `IRT_CHECK_THROW` 提供 `cudaError_t` 特化，并读取清理当前线程 CUDA 错误。 |
| `Assert.h` | `IRT_SOURCE_FILE_NAME`、`IRT_SOURCE_FILE_LINENO` | 编译期源码位置控制，未启用 `IRT_EXPOSE_CODE` 时隐藏发布版源码路径。 |
| `Device.hpp` | `getCPUDeviceName()`、`getGPUDeviceNames()`、`getGPUDeviceMemory(idx)` | CPU 通过 `cpuinfo` 查询；GPU 通过动态加载 NVML 查询，未装 NVML 时安全返回空列表或 0。 |
| `File.hpp` | `readNonEmptyLines`、`writeBinaryFile` | 跳过空行读文本行与二进制写出；失败抛出 `ERROR_INVALID_ARGUMENT`。 |
| `FileManifest.hpp` | `manifestPathForDataFile`、`writeJsonManifest`、`loadJsonManifest`、`manifestMatches` | 使用标准容器管理旁路 `.manifest.json`，不暴露底层 RapidJSON 类型。 |
| `Path.hpp` | `findProjectRoot` | 依次从 `source_file`、当前工作目录与程序目录向上探测全部必需相对路径。 |
| `String.hpp` | `trim`、`toLower`、`split`、`sanitizeFileStem` | `split` 自动裁剪并忽略空段；`sanitizeFileStem` 清洗非法文件名字符。 |
| `Timing.hpp` | `TimingClock`、`elapsedMs`、`summarizeTimings`、`printTimingStats` | 基于 `steady_clock` 计算毫秒耗时及均值/最值汇总。 |

## 最小使用示例

```cpp
#include <inferrt/util/Device.hpp>
#include <inferrt/util/FileManifest.hpp>

const auto cpu = irt::util::getCPUDeviceName();
const auto gpus = irt::util::getGPUDeviceNames();
const auto manifest_path = irt::util::manifestPathForDataFile("model.engine");
```
