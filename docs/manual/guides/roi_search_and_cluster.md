(guides-roi-search-and-cluster)=
# ROI 搜索与聚类三条路径选型指南

需要在图库中查近邻时，先看手里有什么数据。按路径建库、按编号复查可选 `RoiSearch`。相机帧已在内存中，且要比较区域内部的局部结构时可选 `RoiPatchLibrary`。只做离线分组可用 `RoiCluster`。前者与离线聚类共用 CropMaskedMean，Patch 库另存类别向量和局部网格。

![ROI 检索与聚类三条技术路径对比](../_images/roi_paths_comparison.svg)

## 三条路径核心对比

| 维度 | `irt::search::RoiSearch` | `irt::features::RoiPatchLibrary` | `irt::features::RoiCluster` |
| --- | --- | --- | --- |
| 所属组件 | `InferRT::search`（需 Faiss） | `InferRT::features`（**无 Faiss 依赖**） | `InferRT::features`（**无 Faiss 依赖**） |
| 输入源 | 图像文件路径 + 矩形/多边形 ROI | 内存已解码 `cv::Mat` + 矩形/多边形 ROI | 图像文件路径 + 矩形/多边形 ROI |
| 权重输入 | `.engine` / `.wts` / `.safetensors` / `.pt` / `.onnx` | `.engine` 或 `.wts`/`.safetensors`/`.pt`/`.pth`（方形引擎使用用户缓存） | `.engine` / `.wts` / `.safetensors` / `.pt` / `.onnx` |
| 检索/聚类机制 | Faiss `IndexFlatIP` / `GpuIndexFlatIP` / IVF | cuBLAS FP16 粗排 + GPU 双向 patch 精排；同库支持 `cluster()` | 无距离矩阵 `ops::hdbscan`（`Brute` + `Euclidean`） |
| 典型延迟定位 | 大规模离线建库 + 跨进程持久化复用 | 实时视频帧/工业相机流低延迟（毫秒级）检索与同库聚类 | 离线无标注 ROI 自动发现与聚类分组 |
| 额外能力 | `encodeByRoiId` / `search(query, k)` 免重推理 | `encode` 跨库复用，FP16 / FP8 索引持久化 | 返回每条 ROI 的 `cluster_id`（`-1` 噪声）与置信度 |

## RoiSearch 和 RoiCluster 的 CropMaskedMean 特征

两者共用 `RoiFeatureEncoder`，参数定义见 `RoiFeature.hpp`。

1. **按原图归集去重**：同一张图像上的多个 ROI 仅解码一次图像；每个 ROI 在原图裁剪边界后加上下文（防止图外目标变成空白背景裁剪）并跨图打包至 `model_batch_size` 批量推理。
2. **精确几何掩膜权重**：非空 `polygon` 优先于外接矩形 `roi`；多边形使用扫描线多采样点精确积分覆盖率，计算各 patch 网格的有效覆盖权重。
3. **关键配置字段 (`RoiFeatureConfig`)**：
   - `model_name`（默认 `"dinov3_vits16"`）、`feature_name`（默认 `"x_norm_patchtokens"`）、`patch_size`（DINOv3 为 `16`，DINOv2 为 `14`）。
   - `crop_margin`（默认 `0.05f`）：ROI 四周上下文留边比例。
   - `background_keep`（默认 `1.0f`）：保留自然上下文系数（可设为 `0.25f` 做背景抑制消融）。
   - `spatial_weight`（默认 `0.0f`）：`0` 输出 D 维向量；`> 0` 时融合 2x2 空间子网格，输出 `5D` 向量（建库与查询必须一致）。
   - `max_detail_views`（默认 `0`，可选 `2` 或 `3`）：针对细长 ROI 额外切分局部细节视图，按 `detail_weight`（默认 `0.25f`）融合。

## 同一批区域查两套 Patch 库

```cpp
using namespace irt::features;
RoiPatchLibrary gallery(weights, config);
gallery.loadIndex(path_a);
auto query = gallery.encode(frame, regions);
auto first = gallery.search(query, 1);
gallery.loadIndex(path_b);
auto second = gallery.search(query, 5);
```

`frame` 是八位单通道、BGR 或 BGRA 的 `cv::Mat`，`regions` 是 `std::vector<RoiFeatureItem>`。返回行按输入顺序排列，查询区域的 ID 可重复，命中 ID 来自当次图库。只查一次可以直接调用 `gallery.search(frame, regions, 5)`。

`Query` 独立持有显存，复制时共享只读数据。编码结束即可释放图像和编码实例。最后一份查询销毁才回收这部分显存。目标库须在同一设备上，且特征指纹、维度、空间模式、存储精度、面积信息有无和 FP8 峰值匹配。改变 K 不需要重编码。同一实例的操作串行，独立实例可并行。

排名按实际得分确定，同分按入库顺序。相同像素分到不同大小的推理批次，半精度矩阵乘法可能产生微小差异。复查同一次观测请保留查询，比较两次独立编码时还要记录批次设置。改变 K 可能改变粗排候选集。

### 权重、标定与缓存

- `Stretch` 拉伸到正方形，`Letterbox` 等比缩放补边。两者可用含 CLS 和方形 patch 输出的 TensorRT 引擎。按权重构建支持 FP32、FP16 和满足设备与构建条件的 FP8。`Crop` 从权重建立本地 FP16 或 FP8 编码器，按短边 48 像素分条。
- FP8 图库要求权重、CUDA 12.8 以上、SM89 以上和启用 CUTLASS 的构建。新实例用代表帧调用 `calibrate`，或让首次非空 `append` 提供样本。也可直接 `loadIndex` 恢复峰值。未标定时不能编码，已有条目时拒绝重新标定。要改标定，请在新实例上重建。
- 方形引擎使用[用户缓存](../concepts/runtime_and_weights.md)，可通过 `cache_dir` 覆盖缓存根。权重内容、模型、空间模式、精度、输入边长、批量上限、TensorRT、GPU 和实际标定峰值共同区分请求。缓存不能代替标定。旧 `.roi_patch_*.engine` 文件不会被自动迁移或删除，仍可显式加载兼容的引擎。
- `saveIndex` 完成临时文件写入和关闭后才替换目标。`ITROIDX2` 不含引擎。方形 FP16/FP32 库绑定具体引擎字节，升级时请保留原引擎和索引，指纹改变后用原图在新路径重建。FP8 和 Crop 库绑定权重内容和编码配置，FP8 另存 48 个峰值。
- `loadIndex` 在新显存中恢复图库，必要时连同标定会话一起切换。换库期间请为两份图库预留显存。若新库损坏或不兼容，仍可用旧库和原查询继续搜索。
