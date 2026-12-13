(samples-inference-and-engine)=
# 模型推理、CVCUDA 与异步 Engine 示例

## 1. 版本与基础 CUDA 算子示例

```powershell
# 打印当前 SDK 版本、Git 分支、提交哈希与构建时间
.\bin\inferrt_sample_version.exe

# GPU 双线性/最近邻缩放并与 OpenCV 逐像素比对（支持 CV_8UC3 / CV_32F）
.\bin\inferrt_sample_cuda_resize.exe
```

## 2. 分类、检测、分割与通用 ONNX 示例

```powershell
# 图像分类（支持 .wts / 单文件 .safetensors / PyTorch 张量检查点 / .onnx）
.\bin\inferrt_sample_classification.exe `
  --model resnet50 --weights-file resnet50.wts `
  --image-path dog.jpg --label-file imagenet1000_clsidx_to_labels.txt `
  --runtime tensorrt:0 --warmup 10 --repeat 100

# 目标检测（YOLOv5/v8 或 RF-DETR，含解码与 NMS 绘制）
.\bin\inferrt_sample_detection.exe `
  -m rfdetr_nano -w rf-detr-nano.pth `
  -i dog.jpg -l coco80.names -o rfdetr_result.jpg --runtime tensorrt:0

# 纯图像实例分割（RF-DETR-Seg 返回 dets/labels/masks；YOLOv8-Seg 返回 DFL+proto）
.\bin\inferrt_sample_segmentation.exe `
  -m rfdetr_seg_nano -w rf-detr-seg-nano.pt -i dog.jpg -o seg_result.jpg

# 通用单输入 ONNX 模型推理（支持 float32/float16 单图）
.\bin\inferrt_sample_onnx.exe --weights-file model.onnx --image-path dog.jpg
```

## 3. SAM / SAM2 / SAM3 提示分割示例

`inferrt_sample_sam` 固定使用 5 输入（`image`、`point_coords`、`point_labels`、`mask_input`、`has_mask_input`）与 3 输出契约：

```powershell
# TensorRT 原生构建 SAM v1（自动按 ResizeLongestSide + pad_after_normalize 预处理）
.\bin\inferrt_sample_sam.exe -m sam_vit_b -w sam_vit_b.wts -i dog.jpg -o sam_mask.jpg --point-x 0.5 --point-y 0.5

# 非 TensorRT 后端运行 SAM2 / SAM3 ONNX 图
.\bin\inferrt_sample_sam.exe -m onnx -w sam3.onnx -i dog.jpg -o sam3_mask.jpg --runtime onnxruntime:cpu
```

## 4. 异步 Engine 与高吞吐压测示例

### 用 C++ 和 Python 跑同一组图片

完整构建开启样例后，安装目录的 `samples/detection_stream` 包含 `detect.cpp`、`detect.py` 和独立的 CMake 工程。两份样例都使用 OpenCV 读取 BGR 图像。准备一个支持批量 1 和 2 的 YOLOv8n 检测引擎，按实际位置设置以下路径。Python 需要带模型绑定的 SDK、匹配的解释器、NumPy 和 OpenCV。

```powershell
$sdk = "D:/InferRT"
$model = "D:/models/yolov8n.engine"
$images = @("bus.jpg", "empty.png", "dog.jpg")
$env:PYTHONPATH = "$sdk/bin"
& "$sdk/bin/inferrt_sample_detection_stream.exe" $model @images
python "$sdk/samples/detection_stream/detect.py" $model @images
```

两种语言都只保留一组最多两个请求。C++ 先提交再按顺序调用 `result()`，Python 用 `asyncio.gather` 等待这一组。末尾只剩一张图时单独处理。每帧输出 `frame 序号 命中数`，从 0 开始，空结果也占一帧。随后每行 `hit 序号 类别编号 分数 x1 y1 x2 y2` 使用原图像素坐标。读图失败时程序报告路径并以非零状态退出。

已配置 OpenCV 和 CUDA 开发环境时，可以单独重新编译安装包中的 C++ 源码。

```powershell
cmake -S "$sdk/samples/detection_stream" -B build/pair -DCMAKE_PREFIX_PATH="$sdk"
cmake --build build/pair --config Release
$env:PATH = "$sdk/bin;$env:PATH"
& "./build/pair/Release/inferrt_sample_detection_stream.exe" $model @images
```

### 自定义流水线和压测

- **`inferrt_sample_engine`**：使用代码定义 DAG（支持 `resnet18`、`yolov8n`、`dinov2_vits14`），提供 `model`、`engine`、`compare` 三种模式对比直接 `IModel` 与异步 `InferenceEngine` 的数值与吞吐：

```powershell
.\bin\inferrt_sample_engine.exe `
  --example yolov8n --engine yolov8n_dynamic.engine `
  --image dog.jpg --preprocess cuda --mode compare
```

- **`inferrt_sample_engine_rfdetr`**：针对 RF-DETR 动态 batch（如 `1/8/8` @ `1024x1024`）测量 `IModel direct`、同步 Engine 与异步并发窗口（`--inflight` 不得超过 `queue_capacity=64`）：

```powershell
.\bin\inferrt_sample_engine_rfdetr.exe `
  --engine rfdetr_nano_dyn_fp16.engine --image dog.jpg `
  --warmup 10 --repeat 300 --inflight 32 --preprocess cuda
```

```{warning}
高分辨率大 batch Profile（如 RF-DETR 1024x1024 batch=8）单 context 显存占用约 6.9 GB，在 8 GB 显存显卡上建议将 `--slots` 保持为 `1`，并避免 `DirectRunner` 与 `Engine` 同时驻留。
```
