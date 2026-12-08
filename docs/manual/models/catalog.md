(models-catalog)=
# 已注册模型与特征键目录

InferRT 通过 `INFERRT_REGISTER_MODEL` 将视觉模型族注册到 `ModelFactory`。下表在文档构建期直接从 `src/model/priv/` 解析全部注册类与别名键，保证与二进制注册表完全一致。

<!-- AUTO_MODEL_CATALOG -->

## 常用中间特征张量名 (`modelFeatureNames`)

当设置 `IModelConfig::setFeatureOnly(true)` 与 `setFeatureTensorNames(...)` 时，原生模型支持以下命名特征早停导出（外部 ONNX / OpenVINO 图需在导出期显式公开目标特征输出，不能在运行时选取隐藏层）：

| 模型族 | 常见中间特征键名 |
| --- | --- |
| `alexnet` | `conv1`、`pool1`、`conv2`、`pool2`、`conv3`、`conv4`、`conv5`、`pool3`、`avgpool`、`flatten`、`fc1`、`fc2`、`logits` |
| `resnet*` / `wide_resnet*` | `stem.conv1`、`stem.relu`、`stem.pool`、`layer1`、`layer2`、`layer3`、`layer4`、`avgpool`、`flatten`、`logits` |
| `mobilenet_v2` | `stem`、`features.1` 至 `features.18`、`flatten`、`logits` |
| `mobilenet_v3_*` | `stem`、`features.1` 至末层特征块、`flatten`、`classifier.0`、`logits` |
| `vgg*` | `block1`、`block2`、`block3`、`block4`、`block5`、`avgpool`、`flatten`、`fc1`、`fc2`、`logits` |
| `vit*` | `patch_embed`、`tokens`、`blockN` / `blocks.N`、`norm`、`cls`、`pre_logits`、`logits` |
| `dinov2*` | `patch_embed`、`tokens`、`blockN` / `blocks.N`、`x_prenorm`、`norm`、`cls`、`pre_logits`、`x_norm_clstoken`、`x_norm_regtokens`、`x_norm_patchtokens` |
| `dinov3*` / `lingbot_vision*` | `patch_embed`、`tokens`、`blockN` / `blocks.N`、`x_prenorm`、`norm`、`cls`、`pre_logits`、`x_norm_clstoken`、`x_storage_tokens`、`x_norm_patchtokens` |

## 已知边界与特殊约束

- **SAM3**：已保留工厂注册键 `sam3` / `sam3_image`，但原生 TensorRT 主干构建尚未实现，调用 `build()` 会显式返回 `ERROR_NOT_IMPLEMENTED`；SAM3 请使用 `sam_export_onnx.py` 导出 5 输入 3 输出 ONNX 图运行。
- **ViT 家族**：仅支持固定 `batch == 1`（不支持动态 batch），且输入宽高须能被 `patch_size` 整除。
- **YOLO 家族**：默认输入尺寸自动规范化为 `640x640`（`80` 类），要求输入宽高均为 `32` 的倍数；含 Python 对象的 Ultralytics `.pt` 检查点不能直载，须经 `detection_gen_wts.py` 导出 `.wts` 或 `detection_export_onnx.py` 导出 `.onnx`。
- **Hugging Face DINOv3**：单文件 `.safetensors` 可直接传入匹配模型键，构建器自动合并 Q/K/V 并适配普通或门控 SwiGLU MLP 布局。
