# DINO 区域检索 CLI

`inferrt_sample_dino_region_search` 使用[区域检索公共接口](../../../src/features/include/inferrt/features/DinoRegionSearch.hpp)。选择 [DINOv3](profiles/dinov3_vits16.json) 或 [DINOv2](profiles/dinov2_vits14_reg4.json) 预设，通过 `--weights` 指定对应权重。`--gallery` 在查询时用于把索引的图像 ID 解析回同一图库的图片。

```sh
inferrt_sample_dino_region_search build --gallery gallery --index index --profile profile.json --weights model.wts
inferrt_sample_dino_region_search search --gallery gallery --index index --profile profile.json --weights model.wts --query dog.jpg --roi 128,222,322,540
inferrt_sample_dino_region_search search-batch --gallery gallery --index index --profile profile.json --weights model.wts --requests queries.json --output results.jsonl
```

`queries.json` 是请求数组；也可以把单个请求对象传给 `search --request`。每条请求用 `bbox` 或 `polygon` 表示原图坐标，用 `query_image_id` 标明图库中的查询源图。批量输出为 JSONL，每行一个响应，顺序与输入相同。建库报告、单次查询响应为 JSON，进度写入 stderr。

[评估工具](../../../tools/evaluate_region_search.py) 读取 JSON 对象、数组或 `.jsonl` 文件。[开发集工具](../../../tools/dino_region_devkit.py) 提供几何夹具、阈值标定与同图定位探针。

批量命令复用一个会话，第一次成功载入后固定该版本。单条命令每次打开当前版本。批量请求若反复使用同一查询区域，可在 C++ 中用 [encode 与 search](../../../docs/manual/guides/dino_region_search.md) 复用查询特征。

## 同图排除与索引切换

在 JSON 请求中显式选择 `"exclude": "none"`、`"roi"` 或 `"image"`。后两者要求 `query_image_id`。只排除样本时，在精定位后、复核前排除同图与查询外接框 IoU 至少 0.5 的候选。若只想搜这一张图，将 `allowed_image_ids` 设为只含源图 ID 的数组。

建库验证新代后切换 `CURRENT`，旧会话继续使用原代。后续发布会清理已闲置且不再保留的新格式目录。搬迁时复制整个索引根目录。无法解码的输入见建库报告的 `failed_files`。版本冲突、文件损坏和旧库迁移见[发布与恢复](../../../docs/manual/guides/dino_region_search.md#发布与恢复)。
