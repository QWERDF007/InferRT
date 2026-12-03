# DINO 区域检索 CLI

`inferrt_sample_dino_region_search` 使用[区域检索公共接口](../../../src/features/include/inferrt/features/DinoRegionSearch.hpp)。选择 [DINOv3](profiles/dinov3_vits16.json) 或 [DINOv2](profiles/dinov2_vits14_reg4.json) 预设，通过 `--weights` 指定对应权重。`--gallery` 在查询时用于把索引的图像 ID 解析回同一图库的图片。

```sh
inferrt_sample_dino_region_search build --gallery gallery --index index --profile profile.json --weights model.wts
inferrt_sample_dino_region_search search --gallery gallery --index index --profile profile.json --weights model.wts --query dog.jpg --roi 128,222,322,540
inferrt_sample_dino_region_search search-batch --gallery gallery --index index --profile profile.json --weights model.wts --requests queries.json --output results.jsonl
```

`queries.json` 是请求数组；也可以把单个请求对象传给 `search --request`。每条请求用 `bbox` 或 `polygon` 表示原图坐标，用 `query_image_id` 标明图库中的查询源图。批量输出为 JSONL，每行一个响应，顺序与输入相同。建库报告、单次查询响应为 JSON，进度写入 stderr。

[评估工具](../../../tools/evaluate_region_search.py) 读取 JSON 对象、数组或 `.jsonl` 文件。[开发集工具](../../../tools/dino_region_devkit.py) 提供几何夹具、阈值标定与同图定位探针。
