# RoiSearch ROI 搜索匹配完整流程

本文档说明 `src/search` 中 ROI 搜索匹配模块的端到端流程。核心入口是
[`irt::search::RoiSearch`](include/inferrt/search/RoiSearch.hpp)，默认采用 DINO 图像原图裁剪与掩膜加权平均汇聚（`CropMaskedMean`），生成统一 D 维语义特征向量，并通过精确内积索引（默认 GPU FP16 `GpuIndexFlatIP`，支持通过配置自由选择 CPU/GPU 与 FP16/FP32）完成 Top-K 检索。

## 1. 主要文件与职责索引

- [`include/inferrt/features/RoiFeature.hpp`](../features/include/inferrt/features/RoiFeature.hpp)：ROI 特征提取共用数据结构（`RoiFeatureItem` 支持矩形与多边形 `polygon`）、配置（`RoiFeatureConfig`）与工作量统计（`RoiFeatureWorkStats`）。
- [`include/inferrt/search/RoiSearch.hpp`](include/inferrt/search/RoiSearch.hpp)：公共搜索 API、配置结构（`RoiSearchConfig`，默认 `exact_search = true`）与 `RoiSearch` 类声明。
- [`RoiSearch.cpp`](RoiSearch.cpp)：原子切换已验证的实例。直接查询从取向量到解释 ID 始终持有同一实例。
- [`priv/RoiSearchImpl.hpp`](priv/RoiSearchImpl.hpp) / [`priv/RoiSearchImpl.cpp`](priv/RoiSearchImpl.cpp)：校验条目、计算表示和行映射摘要、写入并重开索引，处理图像与离线向量查询。
- [`include/inferrt/features/RoiFeatureEncoder.hpp`](../features/include/inferrt/features/RoiFeatureEncoder.hpp)：独立特征编码与流式批处理入口。

## 2. 配置与核心参数

`RoiSearchConfig` 继承自 `RoiFeatureConfig` 与 `FaissIndexOptions`：

- `model_name`：特征模型名称，默认 `dinov3_vits16`。
- `feature_name`：特征张量名称，默认 `x_norm_patchtokens`。
- `patch_size`：DINO patch 大小（DINOv3 为 16，DINOv2 为 14）。
- `crop_margin`：ROI 裁剪留边比例，默认 `0.05`。
- `background_keep`：背景抑制系数，默认 `1.0`（保留自然上下文）。
- `spatial_weight`：2×2 空间网格权重，默认 `0.0`（输出 D 维；大于 0 时输出 5D）。
- `max_detail_views`：细长 ROI 附加分区视图上限，默认 `0`（可选 2 或 3）。
- `exact_search`：搜索精确度，默认 `true`（使用精确内积检索，无近似量化损失；遵循 `faiss_backend` 与 `model_precision` 配置，默认 GPU FP16）。

## 3. 输入数据模型

```cpp
struct RoiFeaturePoint { float x{0}, y{0}; };

struct RoiFeatureItem
{
    int64_t                      roi_id{0};  ///< 调用方提供的唯一 ID
    std::filesystem::path        image_path; ///< 图像路径
    RoiFeatureBox                roi;        ///< 矩形 [x1, y1, x2, y2)
    std::vector<RoiFeaturePoint> polygon;    ///< 非空时 polygon 为权威几何，roi 为推导外接框
};
```

## 4. 特征构建与检索核心机制

1. **流式建库与跨图合批**：
   - 提取任务按 `image_path` 组织，同一张图像只解码一次。
   - 每个 ROI 根据几何规则生成裁剪图与掩膜输入，跨图打包至 `model_batch_size` 统一前向。
   - 精确模式用 `extractAll` 按输入顺序生成宿主矩阵并构建 Flat 索引。近似模式用 `extractTo` 按原始行号写入暂存文件，保留跨图交错输入的 ID 顺序。
2. **掩膜与 Patch 汇聚**：
   - 矩形使用精确水平与垂直相交覆盖率；多边形使用扫描线多采样点精确积分覆盖率。
   - patch 权重为掩膜在每个 patch 网格内的平均覆盖面积。
   - foreground token 归一化后按权重加权平均，再进行整向量 L2 归一化。
3. **离线查询与跨库复用**：
   - `searchByRoiId(roi_id, k)`：直接查找库内已有向量检索，无需图像解码与模型推理。
   - `auto q = library.encode(item)` 或 `library.encodeByRoiId(id)` 保存特征。使用 `library.search(q, k)` 多次调整返回数量。查询持有向量与表示信息，可在兼容库上复用。

[IndexGeneration](../internal/IndexGeneration.cpp) 负责保留代目录、租约与单指针提交。写出完成后再调用最终进度回调，刷盘、校验清单并经 `loadGeneration` 重开，成功后才切换版本。迁移与恢复见[检索手册](../../docs/manual/components/search.md)。

已解码图像可使用驻 GPU 的 [ROI patch 特征库](../../samples/search/roi_patch_eval/README.md)，同一图库支持搜索和聚类。
