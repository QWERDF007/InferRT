(component-model)=
# model 模型与运行时

`InferRT::model` 可以独立执行外部图。开启 OpenCV 后，CPU 构建也提供分类、检测和实例分割图像任务。启用 TensorRT 的完整构建另提供原生权重构图、注册模型和异构缓冲区。下方自动生成的头文件及公开依赖清单按完整构建展示。

<!-- AUTO_COMPONENT_SPEC -->

## 在 CPU 上打开外部图

应用只需链接 `InferRT::model`。从运行目标选择后端，图文件决定端口名和类型。使用 OpenVINO 时将目标改为 `openvino:cpu`。裸 `cpu` 固定选择 ONNX Runtime。

```cpp
#include <inferrt/model/BackendRuntime.hpp>

auto model = irt::model::loadGraph("features.onnx", irt::model::ModelRuntime{"onnxruntime:cpu"});
auto inputs = model->inputs();
auto outputs = model->outputs();
```

串行直调使用 `setInputShape` 和 `execute`。并发时每位调用者单独取得 `model->createSession()`，在自己的会话上设置形状，调用 `model->executeSession(*session, bindings)`。按名称绑定宿主张量，存储至少保留到同步调用返回。动态批次须在分配输出前确定，其余未解析维度仍须由模型契约处理。

仅外部图的安装包在 `inferrt/model/` 提供 `BackendRuntime.hpp`、`IModelConfig.hpp`、`Logging.hpp`、`ModelRuntime.hpp` 和导出头。可用后端由安装配置中的 `INFERRT_BUILD_ONNX`、`INFERRT_BUILD_OPENVINO` 指示。未启用后端会报错。开启 OpenCV 后可用 `Classifier`、`Detector` 和 `InstanceSegmenter` 同步或批量运行符合下述端口契约的外部图。默认后端依次为 TensorRT、ONNX Runtime CPU、OpenVINO CPU。外部图保留原有批次范围，保持 `max_batch=1`。注册工厂和流式接口仍需要 TensorRT 构建。

## 从图像得到分类结果

```cpp
#include <inferrt/model/Classifier.hpp>
#include <inferrt/model/Utils.hpp>
#include <opencv2/imgcodecs.hpp>

irt::ClassifierConfig config;
config.model = "resnet18";
config.max_batch = 2;
config.labels = irt::model::readImagenetLabels("assets/imagenet1000_clsidx_to_labels.txt");
auto classifier = irt::Classifier::load("resnet18-f37072fd.pth", config);
cv::Mat images[]{cv::imread("assets/pics/dog.jpg"), cv::imread("assets/pics/bus.jpg")};
auto rows = classifier.classifyBatch(images, 3);
const auto &best = rows.at(0).at(0);
```

`classify(image, k)` 返回前 K 个类别，`classifyBatch(images, k)` 按输入顺序返回每张图的排名。K 默认 1，必须为正，超过类别数时返回全部类别。`class_id` 从 0 开始，未提供名称时 `label` 为 `class_<编号>`。单次结果独立持有数据，可跨调用保留。

只适用于单标签分类。图像以 BGR `CV_8UC3` 输入，直接缩放到模型宽高，转为 RGB 并按 ImageNet 均值和标准差归一化。模型须输出一份 F32 `[B,C]` 原始 logits。类别数按显式 `classes`、标签表长度、1000 的顺序确定，至少为 2。标签表与输出宽度必须匹配。外部图的张量形状不能证明其语义，调用方需确认模型输出是 logits，已归一化的概率和特征向量不适用。

如果已有推理输出，可直接调用 `decodeClassifications(logits, shape, k, labels)`。每张图保留原始 `logit`，以全部类别的 softmax 计算 `score`，再截取前 K 名。同分时类别编号小的排在前面。分数不代表经现场数据校准的合格率。

分类和检测共享同步图像会话。原生权重按模型名在内存中构建，已有引擎可直接传入路径。一个实例串行复用缓冲，直到结果解码完成。批量调用不自动拆批或填充，容量取决于模型和构建时的批次范围。

## 用 OpenCV 图像检测目标

```cpp
#include <inferrt/model/Detector.hpp>
#include <opencv2/imgcodecs.hpp>

auto detector = irt::Detector::load("yolov8n.engine");
cv::Mat image = cv::imread("bus.jpg");
auto objects = detector.detect(image, 0.6f);
```

链接 `InferRT::model`。使用 `imread` 的程序还需链接 OpenCV 图像编解码库。输入为非空的 BGR `CV_8UC3`，允许有行间距的 ROI。返回值持有坐标、类别、得分与标签，后续推理不会改写已交付的对象。坐标相对于传入图像，传入 ROI 时不补回父图偏移。检测和实例分割使用半开矩形 `cv::Rect2f box`。迁移时将原来的四个角点字段访问改为 `box.tl()`、`box.br()` 或直接使用 `box.width` 与 `box.height`。右下边界允许等于图像宽高，所有消费者需要重新编译。

- 原生权重指定 `DetectorConfig::model`，例如 `yolov8n`。默认构建单图 TensorRT 模型，设置 `max_batch` 大于 1 可构建相应范围的动态批次。此入口在内存中构建，不写入权重旁的缓存。
- `.engine` 沿用序列化引擎的批次约束。TensorRT 导入 `.onnx` 时请使用固定输入形状。当前检测器要求单个 F32 NCHW 输入、固定宽高与 F32 输出。仅在模型配置支持时选择其他运行时。
- `detectBatch` 接收一批图像，一次调用对应一个模型批次。同一实例串行复用预处理器和推理缓冲区。空批次和不支持的批量抛出异常。成功时每张图对应一组按分数降序排列的结果，未检出时该组为空。

已有推理流水线可将命名的主机张量和每张原图的宽高交给 `decodeDetections`。张量仅在本次调用中借用。每张图分别还原坐标、按类别抑制重叠框并应用数量上限。

| 模型输出 | 解释 |
|---|---|
| YOLO 单路 `output0 [B,4+C,N]` | 输入像素中心、宽高和类别概率。类别数按 `classes`、标签数、80 的顺序确定 |
| YOLO 三路 `output0/1/2` | 步长 8、16、32。三维输出为四边距离及类别 logits，四维输出按旧版锚框和目标置信度解码 |
| RF-DETR `dets [B,Q,4]`、`labels [B,Q,C]` | 归一化中心和宽高，逐类 sigmoid。91 个输出类别配 80 项 COCO 标签时按官方 ID 映射 |

YOLO 使用等比例缩放和像素值 114 补边，独立解码时需提供 `options.input_size`。RF-DETR 用整图拉伸和 ImageNet 归一化。两者的输入规格均可通过 `detectionPreprocess` 获得。

## 从检测框取得实例掩膜

```cpp
#include <inferrt/model/InstanceSegmenter.hpp>
#include <opencv2/imgcodecs.hpp>

irt::InstanceSegmenterConfig config;
config.model = "rfdetr_seg_nano";
config.max_batch = 2;
auto segmenter = irt::InstanceSegmenter::load("rf-detr-seg-nano.pt", config);
cv::Mat images[]{cv::imread("assets/pics/bus.jpg"), cv::imread("assets/pics/dog.jpg")};
auto rows = segmenter.segmentBatch(images);
for (const auto &hit : rows.front()) {
    int pixels = cv::countNonZero(hit.mask);
}
```

`segment(image)` 返回一组实例，`segmentBatch(images)` 按输入顺序返回每张图的实例。每个实例带有检测框、类别、标签、得分和独立的 `CV_8UC1` 掩膜。前景为 255，背景为 0。传入 ROI 时，框和掩膜均以 ROI 为准。每个结果占一张原图大小的单通道图，处理大图时可通过 `config.options.max_detections` 限制数量。

默认最低类别分数 0.35，同类 NMS 的 IoU 阈值 0.5，每图最多 20 个。可在单次调用中覆盖最低分数。`mask_threshold` 是插值后掩膜的 logit 阈值，默认 0，对应概率 0.5。仅严格大于阈值的像素为前景。

已有主机 F32 输出时，调用 `decodeInstances(outputs, image_sizes, options, mask_threshold)`。张量按名称绑定，坐标恢复需要每张原图的尺寸。YOLO 还需设置 `options.input_size` 为网络尺寸。

| 模型 | 输出 | 还原方式 |
|---|---|---|
| RF-DETR-Seg | `dets`、`labels`、`masks [B,Q,H,W]` | 每个查询保留最高分类，按查询编号取掩膜并缩放至原图 |
| 原生 YOLOv8-Seg | `output0`、`output1`、`output2` 和 `proto` | 三个尺度使用类别 logits，按保留的网格位置取系数 |
| 导出的 YOLOv8-Seg | `output0 [B,4+C+M,N]`、`output1 [B,M,H,W]` | 类别已是概率，显式给出类别数或按标签数、80 依次确定 |

YOLO 两条路径均在筛框后组合原型，按实际缩放尺寸去填充，映射回原图并限制在框内。RF-DETR-Seg 可直接读取匹配的张量检查点。含 Python 对象的 YOLO 权重需先转换为 WTS 或 ONNX。

以上三个图像任务也可交给 [engine 的 openStream](engine.md) 连续处理，复用已加载模型和相同的解码逻辑。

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
- 原生构图可通过 `setFeatureTensorNames`、`setOutputTensorNames` 和 `setFeatureOnly(true)` 选择中间特征。外部图只能选择已经导出的端口。TensorRT 编译 ONNX 图时，特征模式要求两个名称列表仅含同一个输出名，在解析后检查其存在性。单输入 NCHW 图可使用动态批次，通道和空间尺寸必须固定。用法见[特征组件](features.md)。

### 3. 生命周期与推理执行 (`IModel.hpp`)

- `build(file)` / `save(file)` / `load(file)` / `buildOrLoad(file)`：加载 `.engine` 或从 `.wts` / 单文件 `.safetensors` / 纯张量 `.pt` `.pth` 构建。自动缓存由 `buildOrLoad` 管理；加载失败时旧状态保持完整无损。
- `infer(buffers, stream, non_blocking)` / `forwardFeatures(...)`：执行同步或流异步前向；通过 `setStream()` / `clearStream()` 管理外部流。
- `createSession()` / `executeSession(...)`：继承自 `core::IExecutionPlan`，供多线程或 `Engine` 复用不可变计划。
- TensorRT 独立会话持有创建时的引擎和运行时。模型释放后可通过会话的 `execute` 执行。异步执行时，调用方应保留会话、缓冲区和外部流，直到设备工作完成。
- 模型与 Patch 共用 TensorRT 日志回调。调用线程使用本次操作的日志配置，TensorRT 自有线程的消息使用公共日志，不归入其他调用的错误详情。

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

## 图像任务精度

Classifier、Detector、InstanceSegmenter 的配置及 Python load 接受可选 precision 和 strict_precision。省略 precision 沿用模型预设。原生 TensorRT 严格构建可传 `precision=irt.ModelPrecision.FP32, strict_precision=True`。其余限制见[精度策略](../concepts/runtime_and_weights.md)。裸 engine 无法证明构建精度，外部 CPU 图由图自身决定精度，这两种入口拒绝显式精度或严格模式。已加载实例可通过 `executionSummary()`（`irt::ExecutionSummary`）与 `explain()` 查询真实 `runtime`、`device`、`requested_precision`/`verified_precision`、`preprocess_backend`、`input_memory`、尺寸、`max_batch`、`cache_identity` 及 `workspace_bytes`；升级后请使用配套头文件和动态库重新编译 C++ 消费者。验证见 `tests/python/test_model_catalog.py` 与 `tests/python/test_classifier.py`。
