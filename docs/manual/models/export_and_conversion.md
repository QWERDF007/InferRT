(models-export)=
# 权重转换与图导出

本节归纳从第三方 PyTorch 生态（torchvision、timm、Transformers、TorchHub、Ultralytics、RF-DETR、SAM/SAM2/SAM3）准备 InferRT `.wts` 权重文件或 `.onnx` / OpenVINO IR 外部图的路径选型与命令。

## 直载 vs 导出选型

| 输入来源 | 推荐路径 | 说明 |
| --- | --- | --- |
| 原版 Hugging Face DINOv3 单文件 `.safetensors` | **直接传入 C++ `IModel`** | 无需 Python 转换；暂不支持分片索引。 |
| 纯张量 PyTorch `.pt` / `.pth`（torchvision、DINOv2、RF-DETR） | **直接传入 C++ `IModel`** 或 `*_gen_wts.py` | C++ `TorchPickle` 安全读取纯张量字典，不执行 pickle 代码。 |
| 含 Python 对象的检查点（Ultralytics YOLO `.pt`） | `detection_gen_wts.py` -> `.wts` / `detection_export_onnx.py` -> `.onnx` | C++ 禁止反序列化可执行 pickle 对象。 |
| 需要 ONNX Runtime / OpenVINO 运行（DINO / LingBot / RF-DETR） | **直接传入权重走 `GraphBuilder`** 或 `*_export_onnx.py` | 注册可移植模型可由 C++ 内存序列化 ONNX，亦可离线导出带特征名的 `.onnx`/IR。 |
| SAM3 提示分割 | `sam_export_onnx.py` -> `.onnx` | 原生 SAM3 TensorRT 建图未实现，须导出 5 输入 3 输出 ONNX。 |

## Python 转换工具矩阵（位于 `samples/model/python/`）

| 模型族 | 生成 `.wts` 脚本 | 导出 `.onnx` 脚本 | 常见额外依赖 |
| --- | --- | --- | --- |
| 分类 | `classification_gen_wts.py` | `classification_export_onnx.py` | `torchvision`、`timm` |
| DINOv2 / DINOv3 / LingBot-Vision | `dino_gen_wts.py` | `dino_export_onnx.py` | `transformers`、`timm`、本地 DINO/LingBot 源码 |
| YOLO 检测与分割 | `detection_gen_wts.py` | `detection_export_onnx.py` | `ultralytics`（或旧版 `yolov5`） |
| RF-DETR / RF-DETR-Seg | `rfdetr_gen_wts.py` | `rfdetr_export_onnx.py` | `rfdetr[onnx]` |
| SAM v1 / SAM2 / SAM3 | `sam_gen_wts.py` | `sam_export_onnx.py` | `segment-anything` / `sam2` / `transformers` |

## 典型转换命令示例

```powershell
# 1. 导出 torchvision 分类模型 .wts
python samples/model/python/classification_gen_wts.py -b torchvision -m resnet50 -o resnet50.wts

# 2. 导出 DINOv2 命名特征 ONNX 与 OpenVINO IR（含 x_norm_clstoken 与 patch tokens）
python samples/model/python/dino_export_onnx.py `
  -b torchhub -m dinov2_vits14 `
  --hub-repo <DINOV2_REPO_DIR> --hub-source local `
  --hub-weights <DINOV2_WEIGHTS_PTH> `
  -f x_norm_clstoken,x_norm_patchtokens `
  -o dinov2_vits14.features.onnx --exporter legacy --emit-openvino

# 3. 导出 RF-DETR 检测权重（自动裁剪 group-DETR 首组查询）
python samples/model/python/rfdetr_gen_wts.py `
  -m rfdetr_nano -c <RFDETR_WEIGHTS_PTH> `
  --rfdetr-root <RFDETR_REPO_DIR> -o rfdetr_nano.wts --quiet

# 4. 导出 SAM2.1 ONNX（统一 5 输入 3 输出契约）
python samples/model/python/sam_export_onnx.py `
  -m sam2_1_hiera_tiny -c <SAM2_WEIGHTS_PT> `
  --sam2-root <SAM2_REPO_DIR> -o sam2_1_hiera_tiny.onnx
```

```{note}
DINOv3 通过 Hugging Face 导出 `.wts` 时会保留原始张量键；只有当模型使用非默认 RoPE 周期时才会在权重中额外写出 `rope_embed.periods`。`sam_gen_wts.py` 使用 `sam2_1_*` 命名匹配 SAM2.1 检查点，名称与检查点版本不匹配时会显式报错。
```
