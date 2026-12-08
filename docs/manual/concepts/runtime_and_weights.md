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

## 4. 缓存清单与强异常安全事务

- **缓存与 `.manifest.json` 隔离**：`buildOrLoad(weights_file)` 会在同目录（或指定缓存路径）生成 `.engine` 与 `.manifest.json`，记录模型键、输入形状、动态 batch 范围、精度、`engineCacheVersion` 与特征配置。只有清单完全匹配时才复用 `.engine`，防止不同模型或不同 `featureOnly` 配置串用缓存。
- **强异常安全替换**：调用 `load()` 或 `setModelConfig()` 时，模型先创建临时 `IBackendRuntime` 完成加载与校验；成功后再原子提交至 `active_runtime_`，失败则释放临时对象，保证原有运行态与配置完全无损。
