(component-search)=
# search 向量检索

`InferRT::search` 在 `InferRT::features` 的编码能力之上私有封装 Faiss 矢量索引，提供持久化的整图检索 `ImageSearch` 与 ROI 语义检索 `RoiSearch`。第三方 Faiss 与 MKL 仅在私有实现中链接，调用方公共头无需包含任何 Faiss 类型。

<!-- AUTO_COMPONENT_SPEC -->

## 1. ImageSearch 整图检索 (`ImageSearch.hpp`)

- **配置 (`ImageSearchConfig`)**：继承 `features::FeatureExtractionConfig`（模型、特征层、运行目标、精度、预处理与归一化）与 `FaissIndexOptions`（`FaissBackend::CPU|GPU`、`IndexStorage::RAM|Disk`）。
- **索引构建模式**：
  - **RAM IVF-PQ（默认）**：按图库规模与内存预算推导 `nlist` 与 PQ 子量化参数，抽样训练后分批重新提取图库特征并添加至 `IndexIVFPQ`（支持迁移到 GPU Faiss）。
  - **CPU 磁盘 IVF-Flat（`faiss_backend=CPU` 且 `index_storage=Disk`）**：创建 `IndexIVFFlat` 骨架后两遍扫描生成 `.ivfdata` 磁盘倒排文件并挂载 `InferRtOnDiskInvertedLists`。GPU Faiss 始终走 RAM 模式。
- **旁路文件**：除 `<index>.faiss` 外，伴随生成 `<index>.manifest.json`（记录模型、特征、图库 ID 映射与索引类型，作为 `buildOrLoad` 复用判据）；CPU 磁盘模式额外生成 `<index>.faiss.ivfdata`，移动磁盘索引时须一并迁移。
- **进度回调**：`ImageSearchBuildStage` 依次经过 `LoadingModel` -> `ExtractingFeatures` -> `BuildingIndex`（或复用时的 `LoadingIndex`），`processed_count == total_count` 标志着该阶段完成。

## 2. RoiSearch 区域检索 (`RoiSearch.hpp`)

- **配置 (`RoiSearchConfig`)**：继承 `features::RoiFeatureConfig`（默认 `dinov3_vits16`、`x_norm_patchtokens`、`CropMaskedMean`）与 `FaissIndexOptions`（默认 `FaissBackend::GPU`、`exact_search=true`）。
- **精确 vs 近似检索**：`exact_search=true` 使用 `IndexFlatIP` / `GpuIndexFlatIP` 精确内积检索（无量化精度损失），并保留宿主向量以支持免重新编码的库内查询：
  - `search(query_image, roi/polygon, top_k)`：从原图或区域实时提取特征并检索；
  - `searchByRoiId(roi_id, top_k)`：直接读取库内已有向量检索，无需图像解码与前向推理；
  - `repeatSearch(top_k)`：复用上一条查询向量调整 Top-K，免重复推理。

## 最小使用示例

```cpp
#include <inferrt/search/ImageSearch.hpp>

irt::search::ImageSearchConfig cfg;
cfg.model_name = "dinov2_vits14";
cfg.feature_name = "x_norm_clstoken";
cfg.faiss_backend = irt::search::FaissBackend::GPU;

irt::search::ImageSearch searcher(cfg);
searcher.buildOrLoad("dinov2_vits14.wts", "gallery_dir", "gallery.faiss");
auto hits = searcher.search("query.jpg", 5);
```
