# ImageSearch 图像搜索完整流程

本文档说明 `src/search` 中图像搜索模块的端到端流程。核心入口是
`irt::search::ImageSearch`，它把 InferRT 特征提取模型、OpenCV 预处理和 Faiss
向量索引串成一个图库检索流程。

## 1. 主要文件

- `include/inferrt/search/ImageSearch.hpp`：公共 API、配置、结果结构和构建进度结构。
- `ImageSearch.cpp`：公共 API 的薄封装、图库扫描、默认索引路径生成。
- `priv/ImageSearchImpl.hpp`：`ImageSearch::Impl` 的 PIMPL 声明。
- [`ImageFeatureEncoder`](../features/include/inferrt/features/ImageFeatureEncoder.hpp) 负责编码；`priv/ImageSearchImpl.cpp` 负责索引构建、加载和查询。
- `priv/ImageSearchFaissIndex.hpp`：Faiss RAM IVF-PQ 和 CPU 磁盘 IVF+Flat 索引构建工具。

## 2. 配置入口

调用方通过 `ImageSearchConfig` 控制检索行为：

- `model_name`：用于提取特征的内置模型名，如 `resnet18`、`dinov2_vits14`。
- `feature_name`：用于检索的中间特征名，如 `layer4`、`x_norm_clstoken`。
- `model_runtime`：特征提取模型运行目标，统一包含后端和设备；GPU 使用 `tensorrt:0`、`onnxruntime:0` 或
  `openvino:1`，CPU 使用 `onnxruntime:cpu` 或 `openvino:cpu`。也支持裸设备简写 `cpu`、`gpu:0`、`cuda:0`。
  GPU Faiss 使用该目标的设备编号。
- `model_precision`：底层模型构建/加载精度，支持 `FP32` 和 `FP16`；TensorRT 后端据此选择 engine，图后端精度由导出的图决定。
- `preprocess_backend`：支持 CPU 或 GPU 预处理。GPU 路径使用 CVCUDA 在设备端执行颜色转换、缩放、Letterbox/CenterCrop 和归一化。
- `norm`：特征归一化方式，默认 L2。
- `faiss_backend`：Faiss 搜索后端，支持 CPU 或 GPU。
- `index_storage`：CPU Faiss 搜索时索引常驻 RAM 或使用磁盘倒排列表。
- `model_batch_size`：特征提取模型前向批量；训练特征采样、图库向量提取以及 Faiss 添加/落盘都会使用该批量推进。

## 3. 构建或加载索引

常用入口是：

```cpp
ImageSearch searcher(config);
searcher.buildOrLoad(weights_file, gallery_dir, index_file, rebuild_index, progress_callback);
```

`buildOrLoad` 的决策如下：

1. 显式指定的 `.faiss` 路径始终标识整库。目录建库省略路径时在图库下生成带时间戳的索引目录。
2. 未强制重建时，`IndexGeneration::open` 固定当前代。用 `searchContract` 和 `galleryIdentity` 核对配置、权重内容、有序 ID 与图片内容。匹配后仍要经过 `loadIndex` 校验载荷和映射。
3. 需要重建时由 `stage` 记录基准版本并取得独立目录。平铺文件只允许读取。

## 4. 重建索引流程

重建索引的主要阶段对应 `ImageSearchBuildStage`：

1. `LoadingModel`：创建 `ImageFeatureEncoder`，构建或加载模型。
2. `ExtractingFeatures`：按模型 batch 提取图库图片特征，并写入构建期间的临时特征存储。
3. `BuildingIndex`：按 batch 从临时特征存储构建 Faiss 特征库；CPU 磁盘 IVF 的两次扫描也统一归入此阶段。
4. `LoadingIndex`：已有索引路径被复用时，按配置加载索引；RAM 索引可迁移到 GPU。

进度回调只报告上述主要阶段，不再报告 Faiss 内部训练、分配、写文件和保存元数据等实现细节。阶段完成通过该阶段最后一次进度事件的 `processed_count == total_count` 表示，构建路径的最后阶段为 `BuildingIndex`，加载路径的最后阶段为 `LoadingIndex`。

## 5. 特征提取

`ImageFeatureEncoder` 负责把图片转换成检索向量：

1. 构造 `IModelConfig`，开启 `featureOnly`，把 `feature_name` 设置为输出张量。
2. 将 `model_precision` 传递到底层模型配置；TensorRT 后端会据此选择 FP16/FP32 构建精度。
3. TensorRT 后端会用 `model_batch_size` 设置动态 batch profile。
4. OpenCV 读取图片，使用共享 `PreprocessSpec` 执行预处理并转换为 NCHW float 输入；CPU 路径由 OpenCV 完成，GPU 路径由 CVCUDA 完成并直接写入 TensorRT 设备输入。
5. 调用 `forwardFeatures` 得到指定中间层输出。
6. 对每条特征按配置做 L1/L2/None 归一化。

图库先按批次编码并写入暂存文件。非连续的训练采样按行号读取暂存向量。

## 6. Faiss 索引模式

模块根据配置选择两种索引构建路径。

### RAM IVF-PQ

RAM 模式下至多 256 条向量直接使用 `IndexFlatIP`。更大的图库使用 `IndexIVFPQ`。

1. 按图库规模和内存预算选择 `nlist`。
2. 批量抽样训练特征。
3. 选择 PQ 子量化器数量和 code 位宽。
4. 训练 IVF-PQ。
5. 释放训练样本缓存；按 `model_batch_size` 分批读取暂存的图库向量，并按原序添加到索引。
6. 写入 `.faiss`，并在需要时迁移到 GPU Faiss。

### CPU 磁盘 IVF+Flat

当 `faiss_backend == CPU` 且 `index_storage == Disk` 时使用磁盘倒排列表：

1. 创建 `IndexIVFFlat` 骨架。
2. 抽样训练特征并生成 IVF 聚类中心。
3. 写入 `.faiss` 骨架。
4. 第一遍按 `model_batch_size` 扫描图库特征，统计每个倒排列表大小。
5. 初始化 `.ivfdata` 侧车文件，写入文件头和列表元数据。
6. 第二遍按 `model_batch_size` 扫描图库特征，把 ID 和 float code 分组写入 `.ivfdata`。
7. 重新加载 `.faiss`，并用 `InferRtOnDiskInvertedLists` 挂接 `.ivfdata`。

## 7. 发布和回收

[IndexGeneration](../internal/IndexGeneration.cpp) 用根锁保护版本解析和提交。特征提取、进度回调、文件刷盘与重新加载均在根锁外执行。`publish` 在锁内核对基准版本后替换指针，仅尝试回收未被占用且不再保留的代。每份快照持有该代的共享租约，覆盖磁盘映射的使用期。部署与恢复见[检索手册](../../docs/manual/components/search.md)。

## 8. 查询流程

[公开契约与迁移说明](../../docs/manual/components/search.md)给出了跨库复用、内容身份、并发和恢复边界。

1. `ImageSearch::Impl::snapshot()` 为单次请求固定 Faiss 索引、设备资源、特征表示与 ID 表。
2. 对路径或 `cv::Mat` 输入，快照按需取得 `ImageFeatureEncoder`。显式 `encode` 把向量和表示信息交给独立查询对象。
3. 传入已编码的查询时，先比对表示。所有入口在调度 Faiss 前检查向量长度，GPU 搜索按快照串行使用设备资源。
4. 过滤无结果的哨兵行，按同一快照的 ID 表解释命中行。构建或加载成功后一次切换快照，旧快照由在途读者保活。

## 9. 批量和进度

- `model_batch_size` 同时控制模型前向批量和 Faiss 添加/落盘批量。
- 进度回调的 `processed_count/total_count` 表示当前阶段已经处理的工作单元数量，通常是图片或向量数量，不是 batch 数。
- `batch_begin` 和 `batch_count` 表示当前完成批次覆盖的图库下标区间或采样数量。
- 进度回调先于新快照发布。建库临时特征文件与该次待发布索引共用暂存目录。

## 10. 常见注意事项

- 若未指定 `--rebuild-index` 且已有索引元数据匹配，流程会直接加载索引，不会重新提取图库特征。
- DINO 图像级检索通常使用 `x_norm_clstoken` 作为紧凑全局向量。
- ONNX Runtime/OpenVINO 后端要使用大于 1 的 `model_batch_size`，导出的图必须支持动态 batch。
- GPU Faiss 当前强制使用 RAM 索引路径，`index_storage=Disk` 只对 CPU Faiss 生效。
