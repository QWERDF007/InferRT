(component-task)=
# task 组合任务与流式编排

`InferRT::task` 位于 `engine`、`features` 与可选 `search` 之上，收拢跨组件的流式编排入口，避免 `engine`、`features` 与 `search` 之间形成双向或跨层依赖。凡同时构建 `InferRT::engine` 与 `InferRT::features`（包括仅启用 ONNX Runtime / OpenVINO 与 OpenCV 的纯 CPU 构建）即会构建本组件；若同时启用 `InferRT::search`，则额外提供检测-裁剪-编码-检索组合任务 `Task` 与异步流 `TaskStream`。

<!-- AUTO_COMPONENT_SPEC -->

## CMake 消费方式

下游工程只需按组件请求 `task` 并链接 `InferRT::task`：

```cmake
find_package(InferRT CONFIG REQUIRED COMPONENTS task)
target_link_libraries(my_app PRIVATE InferRT::task)
```

`InferRT::task` 会按当前安装包的实际启用开关自动引入 `engine`、`features` 与可选 `search`（未开启 TensorRT/CUDA 的纯 CPU 构建不引入 `CUDAToolkit`）。

## 1. 整图特征流 (`FeatureStream.hpp`)

`<inferrt/task/FeatureStream.hpp>` 在不依赖 `search` 的构建中同样可用，将 `irt::features::ImageFeatureEncoder` 包装为有界异步流 `irt::engine::ImageStream<irt::HostTensor>`，并保留 `irt::engine::openStream` 与 `irt::engine::FeatureOutput` 兼容别名。

```cpp
#include <inferrt/task/FeatureStream.hpp>

irt::HostTensor encodeFrame(const irt::features::ImageFeatureEncoder &encoder, const cv::Mat &frame)
{
    auto stream = irt::openStream(encoder, {}, irt::FeatureOutput::Raw, {1920, 1080});
    auto request = stream.submit(frame);
    stream.close();
    return request.result();
}
```

- `FeatureOutput::Vector`（默认）将单张样本特征展平并沿用编码器归一化设置；`FeatureOutput::Raw` 保留 `encoder.featureShape()` 各轴与原始输出值。
- 当编码器配置 CUDA 预处理且加载时未固定最大输入尺寸时，必须通过 `max_source_size` 指定像素上界；已有上界只能收紧不能放宽。
- 同源兼容入口见 {doc}`engine`。

## 2. 检测-裁剪-编码-检索组合任务 (`Task.hpp`)

`<inferrt/task/Task.hpp>`（启用 `INFERRT_BUILD_SEARCH=ON` 时可用）定义不可变流水线构造器 `irt::Task`，通过链式配置组合 `Detector`、`ImageFeatureEncoder` 与 `RoiGallery`：

```cpp
#include <inferrt/task/Task.hpp>

auto task = irt::Task()
                .detect(detector)
                .crop()
                .encode(encoder)
                .search(gallery, /*top_k=*/3);

irt::Task::Result objects = task.run(bgr_image);
std::vector<irt::Task::Result> batch_objects = task.runBatch(frames);
```

- **同步单图与批处理**：`run(image)` 与 `runBatch(frames)` 在入口调用 `gallerySnapshot()` 固定图库版本，按输入帧序返回 `std::vector<ObjectMatches>`；空检测帧保留空 `ObjectMatches` 列表；每个命中包含原始 `detection`、裁剪后的整数像素矩形 `crop`（半开 `(x, y, w, h)`）以及 `std::vector<search::RoiSearchResult> hits`。
- **继续检索入口 (`retrieve`)**：已有批量检测框结果时可调用 `task.retrieve(frames, detections)` 或显式传入快照的 `task.retrieve(frames, detections, snapshot)` 完成裁剪、编码与同代库检索。
- **配置说明 (`explain()`)**：按 `[detect]`、`[crop]`、`[encode]`、`[search]` 四阶段输出执行摘要，其中 `[detect]` 与 `[encode]` 均输出 `model`、`feature`、`runtime`、`device`、`precision=<req>/<verified>`、`input`、`max_batch`、`preprocess`、`transfer=<host|host->device>`、`cache`/`repr`、`workspace`（来自 `ExecutionSummary`），`[search]` 输出 `index=flat_ip`、`backend`、`gallery_items`、`top_k`。同步 `Task` 不启动后台调度器或执行槽，因此 `Task::explain()` 报告单会话工作区（`workspace=`）与传输边界（`transfer=`）；多槽位并发与在途统计由异步 `TaskStream::metrics()` 与 `InferenceEngine` 提供；实现见 `src/task/Task.cpp` 与 `tests/task/TestTask.cpp`。

## 3. 有界微批异步任务流 (`TaskStream.hpp`)

`<inferrt/task/TaskStream.hpp>` 提供 `irt::TaskStream` 与 `irt::TaskRequest`（同时保留 `irt::engine::TaskStream` 与 `irt::engine::TaskRequest` 兼容别名），在单次检测异步流之上串联**单一后续工作线程 + 跨帧 ROI 微批编码检索**：

```cpp
#include <inferrt/task/TaskStream.hpp>

irt::TaskStream stream(task, {.max_inflight = 8, .batch_size = 2, .batch_wait = std::chrono::milliseconds(5)});
auto req = stream.submit(bgr_image, std::chrono::milliseconds(100));
stream.close();
auto matches = req.result();
auto snap = stream.metrics();
```

- `submit(frame, deadline)` 先在锁内检查关闭状态与 `max_inflight`（含在途预占计数）并固定提交期 `RoiGallery::Snapshot`，再在锁外克隆输入图像并推入检测流，返回可查询 `id()`、`done()`、`waitFor(timeout)`、`cancel()` 与 `result()` 的 `TaskRequest`。
- 内部由单个连续工作线程聚合同一 `snapshot.generationId()` 微批内的检测裁剪区域并发往共享编码器，避免逐框零散开销及跨代混批。
- `TaskRequest::cancel()` 采用原子终态机（已完成或已取消后返回 `false`，绝不误报），取消信号同时转发检测流；`close()` 由唯一关闭者协调并发调用并阻塞等待完全收尾，停止接收新提交并排空所有已接受且未取消、未超时的在途请求（与 `ImageStream::close()` 排空语义一致）。
- `metrics()` 返回底层 `engine::EngineMetricsSnapshot` 指标。
