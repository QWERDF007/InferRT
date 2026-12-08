(samples-vision-and-search)=
# CPU 视觉、特征导出与检索示例

## 1. CPU 形状与灰度相关模板匹配

`inferrt_sample_shape_template_matching` 仅依赖 `InferRT::vision`，支持训练保存模型与从模型文件执行搜索：

```powershell
# 训练并保存形状模板
.\bin\inferrt_sample_shape_template_matching.exe --mode train --method shape --template template.png --model part.model

# 加载模型搜索（支持运行时指定尺度容差，未命中返回退出码 2）
.\bin\inferrt_sample_shape_template_matching.exe --mode match --method shape --source frame.png --model part.model --scale-tol 10
```

## 2. 中间特征导出与 DINO PCA 可视化

- **`inferrt_sample_feature_extract`**：通过 `IModelConfig::setFeatureOnly(true)` 截断网络并导出 `manifest.txt`、`input.bin` 与各特征 `.bin` 文件（用于与 PyTorch 参考数值逐字节对照）：

```powershell
.\bin\inferrt_sample_feature_extract.exe -m dinov2_vits14 -w dinov2_vits14.wts -f x_norm_clstoken,x_norm_patchtokens -i dog.jpg -o feature_dump
```

- **`inferrt_sample_dino_pca_visualize`**：抽取 DINO patch tokens 并执行 OpenCV PCA 降维，生成直接投影、背景归零与前景掩码可视化图像。

## 3. DINO 区域检索 CLI

`inferrt_sample_dino_region_search` 封装 `DinoRegionSearch` 建库、单次查询与 JSONL 批量查询（进度输出至 `stderr`，JSON 结果输出至 `stdout` 或 `--output`）：

```powershell
.\bin\inferrt_sample_dino_region_search.exe build --gallery gallery --index index --profile dinov3_vits16.json --weights dinov3_vits16.wts
.\bin\inferrt_sample_dino_region_search.exe search --gallery gallery --index index --profile dinov3_vits16.json --weights dinov3_vits16.wts --query dog.jpg --roi 128,222,322,540
.\bin\inferrt_sample_dino_region_search.exe search-batch --gallery gallery --index index --profile dinov3_vits16.json --weights dinov3_vits16.wts --requests queries.json --output results.jsonl
```

## 4. Faiss 整图检索、ROI 检索与 Patch 库评测

- **`inferrt_sample_image_search`**：支持 RAM IVF-PQ 与 CPU 磁盘 IVF-Flat（`--faiss-backend cpu --index-storage disk`，移动磁盘索引时须同步移动 `.faiss.ivfdata` 与 `.manifest.json`）：

```powershell
.\bin\inferrt_sample_image_search.exe -w dinov2_vits14.wts -g gallery_dir -q query.jpg --model dinov2_vits14 --feature x_norm_clstoken --model-batch-size 4 --rebuild-index
```

- **`inferrt_sample_roi_search`** 与 **`inferrt_sample_benchmark_roi_search`**：读取 LabelMe `images/` + `annotations/*.json` 执行 `CropMaskedMean` 建库与 CPU/GPU Faiss 精确检索及召回比对。
- **`inferrt_sample_roi_patch_eval`**：使用固定划分文件评估 `RoiPatchLibrary` 在固定每图 50 框下的搜索 P50/P95/Max 延迟、索引重载一致性与库内样本聚类耗时。
