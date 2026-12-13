# ROI 搜索与聚类

[公共接口](../../../src/features/include/inferrt/features/RoiPatchLibrary.hpp)接收已解码图像和矩形或多边形 ROI，通过 `RoiPatchConfig` 支持 `Stretch` / `Letterbox` / `Crop` 三种空间适配方式以及 `FP32` / `FP16` / `FP8` 精度。首次按图调用 `append`（`FP8` 权重模式可在前先调用 `calibrate`），再用 `saveIndex` 保存 `ITROIDX2` 图库。查询进程只需相同权重或引擎及索引，无需重读入库图像。

~~~cpp
using irt::features::RoiPatchLibrary;
RoiPatchLibrary bank(engine_or_weights, config); // 默认 GPU 0
bank.calibrate(cal_frames);                      // 仅 FP8 权重首次需要；也可由首次 append 自动校准
bank.append(frame, gallery_rois);                // 可分多张图追加
bank.saveIndex(index_path);

RoiPatchLibrary reader(engine_or_weights, config);
reader.loadIndex(index_path);
auto query = reader.encode(frame, queries);   // 原图在此后可以释放
auto best = reader.search(query);             // 每个区域最多一条命中
auto ranked = reader.search(query, 3);        // 复用设备特征
auto groups = reader.cluster(hdbscan_config); // 对库内样本聚类，按追加顺序返回
~~~

FP8 图库需要权重。新实例不从引擎缓存推断标定，加载索引可恢复峰值。非空图库拒绝重新标定。查询可交给同设备、同表示和相同标定的其他图库，返回该库的 ID。

Top‑K 范围为 1–50，每行最多 K 条有效命中，可能为空。按相似样本排名，同类允许重复；同分按入库行号排序。改变引擎需重新建库。需要传统单向量 Faiss 索引请用 [RoiSearch](../../../src/search/RoiSearchFlow.md)。

## RTX 4060 实测

[评测程序](Evaluate.cpp)使用 NXNY 的 553 张图、1,790 个 ROI 建库，在 562 张留出图上测试。引擎均为同一 TensorRT 10.16.1 的完整 12 层 DINOv3 ViT-S/16、80×80、FP8 推理；图库为 FP16。旧版取自提交 `52837e4`，Top‑50 显式设置 50 个候选。表中每轮均预热 12 次，使用原生灰度图和上游补框规则；时间从 SDK 接收已解码图和 50 个 ROI 开始，到 CPU 可读全部结果为止。

| 路径 | K | 调用数 | P50（ms） | P95（ms） | 最大（ms） | ≥5 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 旧 Patch | 1 | 1,686 | 2.31 | 2.54–2.59 | 6.10 | 4 |
| 当前 Patch | 1 | 1,686 | 2.27–2.29 | 2.58–2.63 | 3.67 | 0 |
| 旧 Patch | 3 | 562 | 2.31 | 2.61 | 3.74 | 0 |
| 当前 Patch | 3 | 562 | 2.23 | 2.46 | 3.38 | 0 |
| 旧 Patch | 50 | 562 | 2.73 | 2.95 | 3.87 | 0 |
| 当前 Patch | 50 | 562 | 2.48 | 2.70 | 3.56 | 0 |

Top‑1 三轮 P95 范围和三轮总体最大值分别列出；上表不构成实时上界。输入通道数影响上传量：相同旧实现在强制 BGR 时 Top‑3 的 P95 是 3.20 ms，不能直接与灰度结果比较。

自然 ROI 数量下，索引重载前后 1,771 个查询的 Top‑1 ID 和分数全部相同，命中 **1,506/1,771（85.04%）**，与原 Patch 路径一致。固定每图 50 个 ROI 时，新旧路径均命中 1,502 个原始标注；补框参与推理但不计准确率。作为另一方案，CropMaskedMean 112 + Faiss GPU 的历史自然批次结果为 1,461/1,771（82.50%）。

同一批前 256 个 ROI，不含编码的 Patch 聚类耗时 **7.45 ms**，4 簇、149 个噪声点；索引重载后所有标签和成员概率完全一致。历史单向量 CPU HDBSCAN 为 2.73 ms、2 簇、93 个噪声点。没有独立簇真值，不能把簇数差异当作准确率。

## 复现

~~~powershell
foreach ($k in 1,3,50) {
    inferrt_sample_roi_patch_eval patch16 roi-s80.engine split.json "fixed:$k" gallery.index
}
inferrt_sample_roi_patch_eval patch16 roi-s80.engine split.json 256 cluster.index
~~~

最后的路径是本次评测生成并重载的索引；可省略以测试仅驻显存的图库。
