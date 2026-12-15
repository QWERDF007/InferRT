(concepts-runtime-and-weights)=
# 多后端运行时、权重直载与缓存机制

InferRT 通过 `ModelRuntime` 统一描述“执行后端 + 计算设备”，并通过 `IModelImpl` 与 `GraphBuilder` 协调原生权重直载、内存 ONNX 构图及强异常安全生命周期替换。

![权重直载、可移植 GraphBuilder 建图与原子运行时替换](../_images/weights_and_backends.svg)

## 1. ModelRuntime 语法与解析规则

定义在 `inferrt/model/ModelRuntime.hpp`：

| 输入示例 | 解析后的 Backend | 解析后的 Device | 说明 |
| --- | --- | --- | --- |
| 默认构造 / `"gpu:0"` / `"cuda:0"` | `TensorRT` | `GPU` (`device_id=0`) | 裸 GPU 简写默认选择 TensorRT。 |
| `"tensorrt:1"` | `TensorRT` | `GPU` (`device_id=1`) | 显式指定 GPU 编号。 |
| `"cpu"` | `ONNXRuntime` | `CPU` (`device_id=0`) | 裸 CPU 简写默认选择 ONNX Runtime；`device_id` 归一化为 `0`。 |
| `"onnxruntime:cpu"` / `"onnxruntime:0"` | `ONNXRuntime` | `CPU` / `GPU` | 需编译时开启 `INFERRT_BUILD_ONNX=ON`。 |
| `"openvino:cpu"` / `"openvino:0"` | `OpenVINO` | `CPU` / `GPU` | 需编译时开启 `INFERRT_BUILD_OPENVINO=ON`。 |
| `"tensorrt:cpu"` | — | — | `validate()` / `parse()` 显式抛出 `ERROR_NOT_IMPLEMENTED`。 |

```{note}
**可选后端与数值精度提醒**：TensorRT 为默认必建 GPU 后端；ONNX Runtime 与 OpenVINO 为可选开关。请注意，OpenVINO 的内部执行精度提示与用户传入的 FP32 张量端口类型是独立的，实测显示部分模型在 OpenVINO GPU FP16 下的误差大于 FP32，需结合具体模型精度验收。
```

## 2. 四种权重与图文件加载路径

`IModel` 支持直接向 `build()` / `buildOrLoad()` 传入以下文件，由私有层 `WeightLoader` 统一识别：

1. **`.wts`（InferRT 十六进制权重文本）**：首行为张量总数，后续每行按 `名称 元素数 <大端 IEEE-754 float32 十六进制>` 存储，由 `samples/model/python/*_gen_wts.py` 导出。
2. **单文件 `.safetensors`**：严格校验 UTF-8 JSON 头与张量偏移恰好完整覆盖载荷，分块解码为原生 FP32 权重。原版 Hugging Face DINOv3 等单文件权重可直接传入匹配模型，无需中转 `.wts`（暂不支持分片索引）。
3. **PyTorch 张量检查点（`.pt` / `.pth`）**：`TorchPickle` 仅解析 ZIP 与 Legacy 序列化中的张量存储与字典引用，**严禁执行 pickle 对象反序列化调用**。因此：
   - 纯张量字典（如 torchvision、DINOv2、RF-DETR 检查点）可直接在 C++ 完成权重读取与原生建图；
   - 含 Python 类对象的检查点（如 Ultralytics YOLO `.pt`）会被安全拒绝，须先用 `detection_gen_wts.py` 或 `detection_export_onnx.py` 转换。
4. **外部图文件（`.onnx` / `.engine` / `.xml`）**：`.onnx` 在 TensorRT 后端经 `NvOnnxParser` 解析并在 `IModelConfig` 反向同步真实输入输出形状；在 ORT/OpenVINO 后端交由对应图运行时执行。

## 3. 可移植建图 (`GraphBuilder`) 与内存序列化

对于支持 `supportsPortableGraph()` 的模型族（**DINOv2 / DINOv3 / LingBot-Vision / RF-DETR / RF-DETR-Seg**）：

- 模型网络逻辑只在 C++ 写一次（`buildGraph(GraphBuilder &, WeightsMap &)`）；
- 指向 TensorRT 运行时时，`GraphBuilder` 直接构建 `nvinfer1::INetworkDefinition`；
- 指向 ONNX Runtime 或 OpenVINO 运行时时，`GraphBuilder` 在内存中通过 `OnnxGraph` 序列化为独立包含权重初始化器的标准 ONNX 字节流，无需调用 Python 导出即可交由图运行时编译执行。

## 4. 构建精度和缓存清单

`ModelConfig.precision` 表示请求。[构建预检](../models/catalog.md) 的 `precision_policy` 说明构建器实际采用的策略。

| Python 策略 | 本库控制的行为 |
| --- | --- |
| `FLOAT32_NO_TF32` | 原生 TensorRT 浮点图关闭 TF32。TensorRT 11 及以上的通用原生构图即使请求 FP16 也采用此路径。 |
| `ALLOW_FLOAT16` | TensorRT 11 之前的 FP16 请求允许选择半精度实现，各层仍可采用不同精度。 |
| `GRAPH_TYPES` | ONNX Runtime 或未开启半精度策略的 TensorRT 外部图沿用图类型。 |
| `INFERENCE_HINT` | OpenVINO 接收浮点精度提示，执行策略取决于设备和插件。 |

默认允许后端按上表处理请求。要求可落实的构建策略时设置 `request.strict_precision = True`，C++ 用 `setStrictPrecision(true)`。当前只接受原生 TensorRT FP32 且关闭 TF32。严格模式不推断每条硬件指令的实际精度，拒绝直接 `load` 裸引擎。请使用原始权重调用 `build` 或 `build_or_load`。通用模型入口始终拒绝未标定的 FP8，专用 ROI Patch 路径另有标定契约。

TensorRT 清单以 `requested_precision` 和 `precision_policy` 取代旧的 `precision`。旧缓存首次按权重打开时会在用户缓存中重建。实际端口名称在 `resolved_inputs`、`resolved_outputs`，对应类型在 `input_dtypes`、`output_dtypes`。未测得逐层运算精度时 `compute_precision` 为 `unknown`。单独调用 `save` 缺少构建来源，策略也记为 `unknown`。所有模式复用缓存时均比较引擎内容摘要，缺失或不匹配会触发重建。

- **普通模型**的 TensorRT `buildOrLoad` 使用独立分代缓存，忽略并保留源文件旁的旧引擎与清单，显式 `save` 沿用调用者指定的路径。
- **外置 ONNX 数据**。TensorRT 的普通和特征模式都只在能排除外置数据时使用磁盘缓存。图文件中出现 `location` 字节串即按可能引用外置权重处理，每次从图构建。即使只是节点名或注释也会触发这项保守检查。
- **强异常安全替换**：调用 `load()` 或 `setModelConfig()` 时，模型先创建临时 `IBackendRuntime` 完成加载与校验；成功后再原子提交至 `active_runtime_`，失败则释放临时对象，保证原有运行态与配置完全无损。

### 构建缓存和显式导出

TensorRT 普通和特征模式、ROI Patch 方形引擎以及由原生权重生成的可移植图都支持只读权重目录。请使用受信任的缓存根目录。Windows 默认根为 `%LOCALAPPDATA%`，Linux 优先使用绝对路径 `$XDG_CACHE_HOME`，否则使用 `$HOME/.cache`。在启动进程前可设置以下环境变量。

| 变量 | 用法 |
|---|---|
| `INFERRT_CACHE_DIR` | 指定缓存根的绝对路径，例如 `D:\InferCache`。无法创建锁或暂存目录时记录警告，继续在内存构建。 |
| `INFERRT_MODEL_CACHE_BYTES` | 普通模型引擎预算，目录为 `InferRT/trt-models-v1/`。 |
| `INFERRT_FEATURE_CACHE_BYTES` | 同一根下 TensorRT 特征引擎和 ROI Patch 方形引擎的共享预算，目录为 `InferRT/trt-features-v1/`。 |
| `INFERRT_GRAPH_CACHE_BYTES` | ONNX Runtime 和 OpenVINO 共用的可移植图预算，目录为 `InferRT/onnx-v1/`。 |

三类预算各自默认 4294967296（4 GiB），单位为十进制字节。设为 0 禁用该类缓存的读写，保留已有文件。单个新产物超过预算时不发布。`RoiPatchConfig::cache_dir` 可单独指定 Patch 的缓存根，不同根分别计量。

**可移植图**。具备原生构图能力的版本对支持的权重调用 `buildOrLoad` 时，按权重内容和构图请求复用独立 ONNX 图。同目录已有的同名图及其清单不会被加载或改写。OpenVINO 从内存图编译，不再在权重旁创建 `.ov_cache`。直接传入外部图时，仍由选定后端读取。

**导出文件**。需要独立 ONNX 文件时，调用 `model.save("export.onnx")`。导出路径与自动缓存互相独立，请一并保留 `export.onnx.manifest.json`。已有文件仅在图与清单成对存在且摘要一致时允许替换。对缺少摘要的旧版导出，请换新文件名。显式导出按文件替换，请串行写入并在成功返回后使用这两个文件。

如果整图和 ROI 经常交替使用，预算应覆盖两份引擎及其他进程仍在使用的版本。否则，加载整图时可能淘汰暂时空闲的 ROI 引擎，下一次使用 ROI 时就需要重建。

**TensorRT 普通和特征引擎**。同一单文件模型改名或搬迁后仍可复用。原构建路径保留在清单中，命中日志显示本次来源。内容、端口、形状、批次范围、模型版本、精度策略、目标设备型号、计算能力或 TensorRT 编译版本变化会区分请求。旧的平铺文件和模型旁的 `.inferrt-cache` 目录不会自动导入或删除。

**发布和回收**。同一请求的进程依次检查缓存，复用前核对请求和产物摘要。候选文件和清单刷盘并复核后才切换 `CURRENT`。构建中断后，下次重建可回收无主候选。命中或发布后，按请求最近使用时间优先回收较久未使用的产物。预算仅统计引擎或图文件，属于软上限。当前产物、在用版本及含未知文件的候选代受保护，可能暂时超额。锁文件和目录可保留。需要彻底清理时，请停用相关进程后删除对应的版本目录。
