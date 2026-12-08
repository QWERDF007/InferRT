(component-features)=
# features 特征与视觉服务

`InferRT::features` 在 `model`、`cvcuda`、`ops` 之上提供不依赖 Faiss 的高阶特征编码、无监督聚类、驻显存 GPU 相似库、SAM 提示分割与 DINO 区域检索服务。

<!-- AUTO_COMPONENT_SPEC -->

## 核心能力清单

| 类与公共头 | 核心用途 | 关键契约与约束 |
| --- | --- | --- |
| `FeatureExtractionConfig` (`FeatureConfig.hpp`) | 整图与 ROI 特征抽取共用参数 | 统一模型名（默认 `resnet18`）、特征名（`layer4`）、`ModelRuntime`、`ModelPrecision`（默认 `FP16`）、`PreprocessBackend`、`PreprocessSpec`、`FeatureNorm::L2` 与 `model_batch_size`；提供 `collectGalleryImages` 等图库工具。 |
| `ImageFeatureEncoder` (`ImageFeatureEncoder.hpp`) | 整图特征行编码器 | `extract` / `extractBatch` 每图返回一行归一化特征向量，无需建立 Faiss 索引；保留空间布局以供区域抽取使用。 |
| `RoiFeatureEncoder` (`RoiFeatureEncoder.hpp` / `RoiFeature.hpp`) | `CropMaskedMean` ROI 语义编码 | 统一按 `CropMaskedMean` 提取（已移除 `LegacyRoiAlign` 与逐图 PCA）；同图只解码一次并跨图合批；非空 `polygon` 优先于矩形 `roi`；`extractTo` 流式回调携带原始下标。 |
| `ImageCluster` (`ImageCluster.hpp`) | 整图无监督聚类 | 抽取整图特征（支持可选局部 PCA）后直接运行 `ops::hdbscan`，输出 `cluster_id`（`-1` 噪声）与置信度。 |
| `RoiCluster` (`RoiCluster.hpp`) | ROI 语义聚类 | 基于 `RoiFeatureEncoder`（默认 `dinov3_vits16` / `x_norm_patchtokens`）与无距离矩阵 `ops::hdbscan`（`Brute` + `Euclidean`）返回分组与概率。 |
| `RoiPatchLibrary` (`RoiPatchLibrary.hpp`) | 驻显存独立 FP16 ROI 库 | 支持 `.engine` 或权重直载（`.wts`/`.safetensors`/`.pt`/`.pth` 自动建缓存 `.roi_patch_*.engine`）；`append` / `search(top_k=1..50)` / `cluster` / `saveIndex` / `loadIndex`。 |
| `SAMImagePredictor` (`SAMImagePredictor.hpp`) | SAM/SAM2 单图提示分割 | 强制 5 输入 3 输出契约；默认 `StretchSquare`（SAM2），SAM v1 须显式设 `ResizeLongestSide`；支持点/框/上一轮 mask 提示及空洞/噪点连通域清理。 |
| `DinoRegionSearch` (`DinoRegionSearch.hpp`) | DINO 区域检索引擎 | 5 个静态入口（`readIndexSummary`、`needsRebuild`、`build`、`search`、`releaseRuntime`）与完整 JSON 协议编解码；独立紧凑 INT8/FP32 索引，不依赖 Faiss。 |

专题深入说明：
- DINO 区域检索双通道粗排、精定位与重建契约请参阅 {doc}`../guides/dino_region_search`。
- 三条 ROI 检索与聚类路径选型与参数调优请参阅 {doc}`../guides/roi_search_and_cluster`。
