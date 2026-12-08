(component-model)=
# model 模型与运行时

`InferRT::model` 提供统一模型门面 `IModel`、配置对象 `IModelConfig`、工厂注册接口 `ModelFactory`、统一运行目标 `ModelRuntime`、后端无关缝隙 `IBackendRuntime` 及 RAII 异构张量缓冲区 `Buffers`。

<!-- AUTO_COMPONENT_SPEC -->

## 核心接口与职责

### 1. 模型工厂与静态元数据 (`ModelFactory.hpp` / `ModelFeatures.hpp`)

- `CreateModel(name, config)`：按注册键（大小写归一化）创建模型对象。
- `isSupportedModel(name)` / `getRegisteredModelNames()`：查询支持的模型键。
- `isModelWeightsFile(path)`：识别 `.wts` / `.safetensors` / `.pt` / `.pth` 等原生权重文件后缀。
- `describePatchTokens(name)`：无需创建运行时或读取权重即可静态获取注册模型的 `PatchTokenMetadata`（`patch_size`、`channels`），供 DINO 区域检索等模块提前校验。
- `modelFeatureNames(model_key)`：返回给定模型注册键的常用中间特征层名称列表，可直接用于 `IModelConfig::setFeatureTensorNames()`。

### 2. 模型配置 (`IModelConfig.hpp`)

- `setRuntime(ModelRuntime)`：设置后端与设备（默认 `tensorrt:0`）。
- `setPrecision(ModelPrecision)`：`FP32`（默认）或 `FP16`（TensorRT 内部启用 FP16，公共 I/O 仍保持 float32）。
- `setInputShape` / `setInputShapes`：校验正维度并自动同步 `optBatchSize`（未显式设动态范围时）。
- `setDynamicBatchRange(min, opt, max)`：配置 TensorRT 动态 batch profile。
- `setFeatureTensorNames` / `setOutputTensorNames` / `setFeatureOnly(true)`：抽取中间特征并截断网络输出；**注意** ONNX/OpenVINO 图后端不支持构建后动态选取隐藏张量，需在导出 ONNX 时显式公开目标输出。

### 3. 生命周期与推理执行 (`IModel.hpp`)

- `build(file)` / `save(file)` / `load(file)` / `buildOrLoad(file)`：加载 `.engine` 或从 `.wts` / 单文件 `.safetensors` / 纯张量 `.pt` `.pth` 构建并生成 `.manifest.json` 缓存；加载失败时旧状态保持完整无损。
- `infer(buffers, stream, non_blocking)` / `forwardFeatures(...)`：执行同步或流异步前向；通过 `setStream()` / `clearStream()` 管理外部流。
- `createSession()` / `executeSession(...)`：继承自 `core::IExecutionPlan`，供多线程或 `Engine` 复用不可变计划。

### 4. RAII 异构缓冲区 (`Buffers.hpp`)

- 提供 `DeviceBuffer`、`HostBuffer`、`PinnedHostBuffer`（均禁用拷贝、支持移动）；当数据类型一致且元素数不超过既有容量时复用显存/内存，不重复分配。

## 最小使用示例

```cpp
#include <inferrt/model/IModel.h>

auto cfg = std::make_unique<irt::model::IModelConfig>();
cfg->setFeatureTensorNames({"layer4"});
cfg->setOutputTensorNames({"feat"});
cfg->setFeatureOnly(true);

auto model = irt::model::CreateModel("resnet50", std::move(cfg));
model->buildOrLoad("resnet50.wts");
model->forwardFeatures(buffers);
```
