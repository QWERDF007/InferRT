(concepts-preprocess-geometry)=
# 预处理规范与几何一致性

为了消除分类模型、DINO 区域检索、异步 `InferenceEngine` 与 `CVCUDA` 核函数之间的预处理漂移，InferRT 将预处理配置与坐标映射收口到 `inferrt/core/PreprocessSpec.hpp`。

![PreprocessSpec 三种预处理几何模式与填充时机](../_images/preprocess_modes.svg)

## PreprocessSpec 核心字段

| 字段 | 默认值 | 说明与约束 |
| --- | --- | --- |
| `input_width` / `input_height` | `0` / `0` | 目标网络输入宽高；`validate(require_geometry=true)` 要求正数。 |
| `input_channels` | `3` | 目标通道数，必须与 `colorChannels(dst_color)` 一致（`GRAY=1`、`BGR/RGB=3`、`BGRA/RGBA=4`）。 |
| `source_channels` | `0` | 为 `0` 时按 `src_color` 自动推导；非 `0` 时须匹配 `src_color`。 |
| `src_color` / `dst_color` | `BGR` / `RGB` | `ColorFormat` 枚举：`BGR`、`RGB`、`GRAY`、`BGRA`、`RGBA`。 |
| `interpolation` | `Interpolation::Linear` | 支持 `Nearest`、`Linear`、`Cubic`、`Area`。 |
| `padding_mode` | `PaddingMode::DirectResize` | 支持 `DirectResize`、`Letterbox`、`CenterCrop`。 |
| `padding_alignment` | `PaddingAlignment::Center` | 支持 `Center`、`TopLeft`。 |
| `backend` | `PreprocessBackend::CPU` | 支持 `CPU`、`CUDA`；固定分辨率使用 `source_width`/`source_height`；动态输入使用 `max_source_width`/`max_source_height` 为 ticket 和设备缓冲定容。 |
| `pad_value` | `114.0f` | Letterbox 像素填充值（未归一化前空间）。 |
| `pad_after_normalize` | `false` | 仅允许配合 `PaddingMode::Letterbox`；为 `true` 时先归一化再将填充区填 `0.0f`（例如 SAM v1）。 |
| `mean` / `stddev` | ImageNet 默认均值/标准差 | 长度必须等于 `input_channels`，`abs(stddev[i]) >= 1e-7f` 且有限。 |
| `scale` | `1.0f / 255.0f` | 像素缩放系数（线性变换为 `(pixel * scale - mean[c]) / stddev[c]`）。 |
| `output_layout` / `output_dtype` | `NCHW` / `F32` | 仅允许 `NCHW` 或 `CHW`，输出类型固定要求 `TensorDataType::F32`。 |

## 三种几何模式的精确语义

`resolvePreprocessGeometry(spec, source_width, source_height)` 为任意源图计算 `PreprocessGeometry`：

1. **`PaddingMode::DirectResize`**：
   - `resized_width = input_width`、`resized_height = input_height`（两轴独立拉伸）；
   - `pad_left = pad_top = crop_left = crop_top = 0`；
   - `scale` 记录 `min(input_width / source_width, input_height / source_height)`。
2. **`PaddingMode::Letterbox`**：
   - 各向同性缩放比例 `scale = min(input_width / source_width, input_height / source_height)`；
   - `resized_width` 与 `resized_height` 按 `round(source * scale)` 取整并钳位至目标宽高；
   - 若 `padding_alignment == Center`，`pad_left = (input_width - resized_width) / 2`、`pad_top = (input_height - resized_height) / 2`；`TopLeft` 时偏移为 `0`。
   - **填充时机关键差异**：YOLO 检测通常使用 `pad_after_normalize = false`（先填 `114` 再 `/255`），而 SAM v1 在归一化之后于张量空间补 `0`（`pad_after_normalize = true`）。在 `OpLetterBoxImpl.cu` 与 CPU 路径中保持严格一致。
3. **`PaddingMode::CenterCrop`**：
   - 取 `scale = max(input_width / source_width, input_height / source_height)`（短边对齐）；
   - `crop_left = (resized_width - input_width) / 2`、`crop_top = (resized_height - input_height) / 2`。

```{important}
对于需要做目标框反算或掩码还原的模型（如 RF-DETR、YOLO、SAM），后处理解码必须使用同一份 `PreprocessGeometry` 的 `scale`、`pad_left`/`pad_top` 或 `resized_width`/`resized_height`，不要在业务侧重复假设固定缩放比例。
```

模型样例、特征提取与检索可用 `--preprocess-backend cpu|cuda` 切换；推理后端与预处理独立。对 Host 推理后端，CUDA 路径包含模型输入回传。源代码入口与实测见[CPU 写入器](../../../src/vision/include/inferrt/vision/CpuImagePreprocessor.hpp)、[CUDA 上传与渲染](../../../src/model/include/inferrt/model/ImagePreprocessor.hpp)和[预处理基准](../../../benchmark/cvcuda/preprocess.md)。
