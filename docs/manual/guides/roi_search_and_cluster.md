(guides-roi-search-and-cluster)=
# ROI 搜索与聚类三条路径选型指南

InferRT 针对“基于图像内局部区域（ROI）的检索与聚类”提供三条目标场景互补的路径，现已全部统一为 **`CropMaskedMean` 语义特征**（已移除历史 `LegacyRoiAlign` 提取模式与逐图 PCA）：

![ROI 检索与聚类三条技术路径对比](../_images/roi_paths_comparison.svg)

## 三条路径核心对比

| 维度 | `irt::search::RoiSearch` | `irt::features::RoiPatchLibrary` | `irt::features::RoiCluster` |
| --- | --- | --- | --- |
| 所属组件 | `InferRT::search`（需 Faiss） | `InferRT::features`（**无 Faiss 依赖**） | `InferRT::features`（**无 Faiss 依赖**） |
| 输入源 | 图像文件路径 + 矩形/多边形 ROI | 内存已解码 `cv::Mat` + 矩形/多边形 ROI | 图像文件路径 + 矩形/多边形 ROI |
| 权重输入 | `.engine` / `.wts` / `.safetensors` / `.pt` / `.onnx` | `.engine` 或 `.wts`/`.safetensors`/`.pt`/`.pth`（自动生成独立 `.roi_patch_*.engine`） | `.engine` / `.wts` / `.safetensors` / `.pt` / `.onnx` |
| 检索/聚类机制 | Faiss `IndexFlatIP` / `GpuIndexFlatIP` / IVF | cuBLAS FP16 粗排 + GPU 双向 patch 精排；同库支持 `cluster()` | 无距离矩阵 `ops::hdbscan`（`Brute` + `Euclidean`） |
| 典型延迟定位 | 大规模离线建库 + 跨进程持久化复用 | 实时视频帧/工业相机流低延迟（毫秒级）检索与同库聚类 | 离线无标注 ROI 自动发现与聚类分组 |
| 额外能力 | `searchByRoiId` / `repeatSearch` 免重推理 | `saveIndex` / `loadIndex` 独立 FP16 索引持久化 | 返回每条 ROI 的 `cluster_id`（`-1` 噪声）与置信度 |

## CropMaskedMean 特征提取原理与参数

由 `RoiFeatureEncoder`（`RoiFeature.hpp`）统一提供：

1. **按原图归集去重**：同一张图像上的多个 ROI 仅解码一次图像；每个 ROI 在原图裁剪边界后加上下文（防止图外目标变成空白背景裁剪）并跨图打包至 `model_batch_size` 批量推理。
2. **精确几何掩膜权重**：非空 `polygon` 优先于外接矩形 `roi`；多边形使用扫描线多采样点精确积分覆盖率，计算各 patch 网格的有效覆盖权重。
3. **关键配置字段 (`RoiFeatureConfig`)**：
   - `model_name`（默认 `"dinov3_vits16"`）、`feature_name`（默认 `"x_norm_patchtokens"`）、`patch_size`（DINOv3 为 `16`，DINOv2 为 `14`）。
   - `crop_margin`（默认 `0.05f`）：ROI 四周上下文留边比例。
   - `background_keep`（默认 `1.0f`）：保留自然上下文系数（可设为 `0.25f` 做背景抑制消融）。
   - `spatial_weight`（默认 `0.0f`）：`0` 输出 D 维向量；`> 0` 时融合 2x2 空间子网格，输出 `5D` 向量（建库与查询必须一致）。
   - `max_detail_views`（默认 `0`，可选 `2` 或 `3`）：针对细长 ROI 额外切分局部细节视图，按 `detail_weight`（默认 `0.25f`）融合。

## RoiPatchLibrary 权重直载与独立缓存说明

`RoiPatchLibrary` 支持两种构造方式：

- **直接传入预编译 `.engine`**（`Stretch` / `Letterbox`）：需暴露 CLS token 与方形 patch tokens。
- **直接传入模型权重文件（`.wts` / `.safetensors` / `.pt` / `.pth`）与 `RoiPatchConfig`**：
  - 空间模式 `method` 支持 `Stretch`（默认，`shape_weight=0`）、`Letterbox`（保比例正方形，`shape_weight=0.25`）与 `Crop`（48px 短边 8:1 分条切块，内置 `HalfEncoder` FP16 / CUTLASS `Fp8LocalEncoder`）；
  - 精度 `precision` 支持 `FP32`、`FP16`（默认）与 `FP8`（CUDA >= 12.8 + SM89+ CUTLASS 融合块与纯 GPU `calibrate()` 峰值标定）；
  - 缓存文件以独立命名 `.roi_patch_*.engine` 与 `.manifest.json` 存放在 `cache_dir`（默认置于权重旁），**绝不与 `CropMaskedMean` 普通编码缓存互相覆盖**；
  - 通过 `saveIndex(path)` 保存的 `ITROIDX2` 索引不内嵌 TensorRT 引擎，记录 `method`/`flags`/`shape_weight`/`engine` 指纹及可选 `calibration_peaks` 校验；校验全部通过后才替换当前在用图库。
