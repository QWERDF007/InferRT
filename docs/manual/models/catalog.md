(models-catalog)=
# 已注册模型与特征键目录

下表来自构建手册时的源码。可用以下接口查询当前进程的注册表，包含额外注册的创建器。查询只复制元数据，不构造模型、加载权重或探测设备。

```cpp
#include <inferrt/model/ModelFactory.hpp>

auto info = irt::model::describeModel("vit_small_patch14_reg4_dinov2");
auto catalog = irt::model::listModels();
```

`key` 是去掉首尾空白并统一大小写后的注册键。`canonical_key` 是该变体的主键。两者相等可用于筛选主键。不同默认分辨率的模型分别保留主键。未知名称会抛出 `ERROR_INVALID_ARGUMENT`。旧版 `isSupportedModel` 只检查名称是否已注册。

| `ModelBuild` | 构建含义 |
| --- | --- |
| `TensorRT` | 有从张量权重构建 TensorRT 网络的实现 |
| `Portable` | 还可从张量权重生成可移植图，运行后端需在当前构建启用 |
| `ExternalGraph` | 以外部图为准，无法从注册键判断具体端口与批次 |
| `Unavailable` | 保留名称，尚无可用原生构图实现，例如 SAM3 |
| `Undeclared` | 创建器未声明构图能力 |

`dynamic_batch` 仅描述原生 TensorRT 构图。有值时读取其布尔值，空值表示不适用或未声明。已加载引擎的实际批次范围由自身配置决定。`patch_tokens` 可选，包含补丁边长和通道数。

<!-- AUTO_MODEL_CATALOG -->

## 在读取权重前检查构建请求

要确认一个注册键配上当前运行目标后会使用哪些端口和精度策略，可以先预检，再把同一份配置交给模型工厂。

```python
import inferrt as irt

request = irt.ModelConfig()
request.runtime = "tensorrt:0"
request.precision = irt.ModelPrecision.FP16
preview = irt.preview_model_build("yolov8-seg", request)
print(preview.model.canonical_key, preview.requested_precision, preview.precision_policy)
print(dict(zip(preview.input_names, preview.input_shapes)))
print(preview.output_names)  # output0, output1, output2, proto
```

```cpp
irt::model::IModelConfig request;
request.setPrecision(irt::model::ModelPrecision::FP32);
request.setStrictPrecision(true);
auto preview = irt::model::previewModelBuild("sam2", request);
// preview.input_names 和 preview.input_shapes 按端口一一对应
```

预检创建临时模型并检查当前构建是否包含所选后端，复用变体的配置规整和校验，不改写请求，也不读取文件或构建引擎。原生模型按张量权重路径检查。未声明构图方式、原生不可用或缺少所需可移植图时会抛出异常。外部图用 `onnx` 注册键，端口列表在此阶段为空。

下列原生 TensorRT 约束在预检、创建和替换模型配置时都会检查。替换失败会保留原配置和运行时。

| 模型 | 输入约束 | 常规输出数 |
| --- | --- | --- |
| YOLOv5 / YOLOv8 | 单个三通道 NCHW 输入，高宽各为 32 的倍数 | 检测 3，YOLOv8 实例分割 4 |
| ViT 分类 | 单个三通道 NCHW 输入，固定批次 1，高宽均能被当前变体的补丁边长整除 | 1 |
| SAM / EdgeSAM / SAM 2 完整图 | 图像、点坐标、点标签、掩膜与掩膜标志共用同一批次，空间尺寸和提示布局由变体规定 | 3 |

只导出特征时，输出名与特征名逐一对应。单个特征可以沿用默认名 `output`。以下请求只保留步长为 8 的特征图。YOLO 会在构图前检查所选变体是否有这些层。

```python
request = irt.ModelConfig()
request.feature_only = True
request.feature_tensor_names = ["yolo.model.15"]
assert irt.preview_model_build("yolov8n", request).output_names == ["output"]
```

预检返回配置中的端口。权重布局、ViT 位置表与输入网格的匹配、具体设备和网络中间层仍需构建时验证。加载后用 `model.tensor_shape(name)` 和 `model.tensor_dtype(name)` 核对实际形状和类型。策略含义与严格模式见 [运行时与权重](../concepts/runtime_and_weights.md)。

## 常用中间特征张量名 (`modelFeatureNames`)

`modelFeatureNames(key)` 与 `describeModel(key).features` 读取同一份特征声明。前者对未知名称返回空列表。对于 DINO 和 LingBot，按变体给出特征键，创建模型时就会校验 `featureOnly` 配置。其余模型只列出常用键，空列表表示未提供推荐项。外部图需在导出期显式公开目标输出。下表列举各族构图时使用的键名。

| 模型族 | 常见中间特征键名 |
| --- | --- |
| `yolov5*` | `yolo.model.17`、`yolo.model.20`、`yolo.model.23`，对应步长 8、16、32。旧版特征模式缓存需从权重重建 |
| `yolov8*` 检测与分割 | `yolo.model.15`、`yolo.model.18`、`yolo.model.21`，对应步长 8、16、32。分类分支可选 `yolo.model.22.cv3.i.j`，尺度编号 i 和层号 j 各取 0、1、2 |
| `alexnet` | `conv1`、`pool1`、`conv2`、`pool2`、`conv3`、`conv4`、`conv5`、`pool3`、`avgpool`、`flatten`、`fc1`、`fc2`、`logits` |
| `resnet*` / `wide_resnet*` | `stem.conv1`、`stem.relu`、`stem.pool`、`layer1`、`layer2`、`layer3`、`layer4`、`avgpool`、`flatten`、`logits` |
| `mobilenet_v2` | `stem`、`features.1` 至 `features.18`、`flatten`、`logits` |
| `mobilenet_v3_*` | `stem`、`features.1` 至末层特征块、`flatten`、`classifier.0`、`logits` |
| `vgg*` | `block1`、`block2`、`block3`、`block4`、`block5`、`avgpool`、`flatten`、`fc1`、`fc2`、`logits` |
| `vit*` | `patch_embed`、`tokens`、`blockN` / `blocks.N`、`norm`、`cls`、`pre_logits`、`logits` |
| `dinov2*` | `patch_embed`、`tokens`、`blockN` / `blocks.N`、`x_prenorm`、`norm`、`cls`、`pre_logits`、`x_norm_clstoken`、`x_norm_patchtokens`。仅带寄存器的变体提供 `x_norm_regtokens` |
| `dinov3*` / `lingbot_vision*` | `patch_embed`、`tokens`、`blockN` / `blocks.N`、`x_prenorm`、`norm`、`cls`、`pre_logits`、`x_norm_clstoken`、`x_storage_tokens`、`x_norm_patchtokens` |

## 已知边界与特殊约束

- **SAM3**：已保留工厂注册键 `sam3` / `sam3_image`，但原生 TensorRT 主干构建尚未实现，调用 `build()` 会显式返回 `ERROR_NOT_IMPLEMENTED`；SAM3 请使用 `sam_export_onnx.py` 导出 5 输入 3 输出 ONNX 图运行。
- **ViT 家族**：仅支持固定 `batch == 1`（不支持动态 batch），且输入宽高须能被 `patch_size` 整除。
- **YOLO 家族**：默认输入尺寸自动规范化为 `640x640`（`80` 类），要求输入宽高均为 `32` 的倍数；含 Python 对象的 Ultralytics `.pt` 检查点不能直载，须经 `detection_gen_wts.py` 导出 `.wts` 或 `detection_export_onnx.py` 导出 `.onnx`。
- **Hugging Face DINOv3**：单文件 `.safetensors` 可直接传入匹配模型键，构建器自动合并 Q/K/V 并适配普通或门控 SwiGLU MLP 布局。
