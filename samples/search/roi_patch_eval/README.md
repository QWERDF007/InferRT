# ROI 搜索与聚类对照

[评测程序](Evaluate.cpp)使用同一份 NXNY 划分，建库 553 张图、1,790 个 ROI；留出 562 张图、1,771 个标注 ROI，按最近邻的标签计算 Top-1。设备为 RTX 4060。搜索计时在预热后取 32 张留出图，每张补足 50 个查询；补充的查询只计时，不参与准确率。

| 路径 | Top-1 | 建库 s | 含解码 P50 / P95 ms | 已解码 P95 ms |
| --- | ---: | ---: | ---: | ---: |
| CropMaskedMean 112 + Faiss GPU | 1461 / 1771（82.50%） | 5.72 | 19.95 / 23.64 | 未单测 |
| Patch 80 + FP16 库 | 1506 / 1771（85.04%） | 5.16 | 10.23 / 12.15 | 3.29 |
| Patch 80 + E4M3 库 | 1499 / 1771（84.64%） | 5.01 | 10.50 / 12.51 | 3.22 |

前 256 个入库 ROI 的单次聚类（不含编码，包含距离计算和 HDBSCAN）：旧路径 2.73 ms，2 簇、93 个噪声点；Patch FP16 7.83 ms，4 簇、149 个噪声点；Patch E4M3 23.10 ms，4 簇、146 个噪声点。没有独立的簇真值，不能仅凭簇数判定质量。两条路径的输入尺寸、编码、距离均不同；这是完整方案对照，不能归因为单一内核提速。

[驻显存接口](../../../src/features/include/inferrt/features/RoiPatchLibrary.hpp)适合传入已解码图像，实例销毁后图库释放。需要持久化索引时使用 [RoiSearch](../../../src/search/RoiSearchFlow.md)。Patch 编码器来自上游 roi_similarity 的 S80 FP8 Q/DQ ONNX，在本机 TensorRT 10.16.1 重建引擎；库的存储精度单独选择。对照的上游目录摘要为 `3860b2a048ed1b10999aae290c533ea4765aaa5497642c7772aa92e8a2c3b361`。

	inferrt_sample_roi_patch_eval crop112 dinov3_vits16.wts split.json
	inferrt_sample_roi_patch_eval patch16 roi-s80.engine split.json
	inferrt_sample_roi_patch_eval patch8 roi-s80.engine split.json 256

省略最后的样本数执行搜索评测；给定样本数执行聚类。
