# 特征示例

本目录集中放置基于 `inferrt_features` 或模型特征输出的示例：

- `feature_extract/`：导出 InferRT 特征张量，用于与 PyTorch 结果对比。
- `dino_pca_visualize/`：将 DINO patch token 通过 PCA 可视化。
- `dino_region_search/`：以标注区域在未标注图库中检索相似区域（DINOv3 / DINOv2 双骨干，[CLI 与 JSON 契约](dino_region_search/README.md)）。

构建示例：

```bash
cmake --build build --config Release --target inferrt_sample_feature_extract
cmake --build build --config Release --target inferrt_sample_dino_pca_visualize
cmake --build build --config Release --target inferrt_sample_dino_region_search
```

各示例的参数和运行方式见对应目录下的 README。Faiss 图像和 ROI 检索示例位于 [samples/search](../search)。
