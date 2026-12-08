(guides-dino-region-search)=
# DINO 区域检索指南

`irt::features::DinoRegionSearch` 使用冻结 DINO 骨干（不微调、不训练），在未标注图库中检索与查询 ROI 外观及局部结构相似的目标区域。索引采用独立紧凑二进制阵列存储（与 `index.json` 契约绑定），**不依赖 Faiss**。

![DinoRegionSearch 离线建库与双通道粗排 + 原图稀疏精匹配流水线](../_images/dino_region_pipeline.svg)

## 五个核心公共入口 (`DinoRegionSearch.hpp`)

| 入口 | 职责 | 关键行为 |
| --- | --- | --- |
| `readIndexSummary(index_root)` | 读取 `index.json` 摘要 | 不加载模型或向量数组；区分“元数据缺失”与“JSON 解析失败”。 |
| `needsRebuild(index_root, config)` | 校验索引兼容性 | 仅比对影响建库特征空间的硬参数；调整动态阈值/Top-K 参数无需重建。 |
| `build(items_or_dir, config, index_root, ...)` | 图库建库 | 支持显式 `DinoImageItem`（外部 `int64_t image_id`）或目录扫描；局部出错返回 `ready_with_errors=true`。 |
| `search(index_root, request, config, ...)` | 区域检索 | 返回候选框、分数、状态（`Completed`/`Incomplete`/`Failed`）与决策（`RankedOnly`/`Matches`/`NoMatch`）。 |
| `releaseRuntime(release_backbone=true)` | 释放进程级缓存 | 清理索引 reader、图像与特征网格 LRU 缓存，以及常驻 GPU 的冻结骨干。 |

## 坐标与几何契约

- 所有对外坐标均基于 **EXIF 已应用的 canonical image**，采用浮点半开区间 `[x0, y0, x1, y1)`。
- 每条请求只能提供 `bbox` 或 `polygon` 二者之一；自交、零面积或超出图像边界（容差 `1e-4`）一律报错拒绝。
- 多边形与旋转/细长区域均按 patch 精确覆盖面积比例加权，而非简单中心落点采样。

## 双通道粗排与精定位流程

1. **多尺度视图规划 (`DinoViewPlanner`)**：建库时生成整图与带重叠率的去重分片，保留原图到模型输入的精确仿射矩阵（无逐级取整误差）。
2. **双通道特征生成**：
   - **区域通道**：多尺度滑窗加权池化区域描述子；
   - **局部通道**：基于**原始 FP32 特征距组内全部原始 patch 的最大欧氏距离**驱动的四叉树局部代表节点；
   - **降维与量化**：固定种子 `20260915U` 的 Hadamard 确定性降维 + 对称 INT8 量化。
3. **分块扫描与姿态投票**：
   - `scan_backend` 显式选择 `DinoScanBackend::Cpu`（AVX2）或 `DinoScanBackend::Cuda`，**CUDA 不可用时直接抛出 `ERROR_DEVICE`，绝不静默回退 CPU**。
   - 区域通道与局部通道各按 `coarse_k / 2` 配额轮流融合（重叠去重不耗配额，保留双向 provenance）。
4. **原维稀疏定位与 4x4 紧裁复核**：
   - 按候选原图延迟解码并经过 `SparseMatcher`（3x3 邻域最大值 + 81 邻域连续微调）精定位；
   - 同图 IoU 0.85 NMS 后，截取前 `fine_verify_k` 紧裁重编码并按 `0.6 * 全局 + 0.4 * 4x4 网格` 复核重排；
   - 遇到超时或 OOM 时切换为 `DinoSearchStatus::Incomplete` 并保留已得到的候选结果，而非丢弃全部工作。

## 验证口径边界

- 接口逻辑与异常路径由 `TestDinoRegionSearch` 覆盖；
- **重要区分**：模型 GPU 输出数值对齐不能替代检索阈值验收；没有穷尽标注的正例框与可判定负样本图库时，不得由同图召回率推算全局误报率（FPR）。离线评估工具位于 `tools/evaluate_region_search.py` 与 `tools/dino_region_devkit.py`。
