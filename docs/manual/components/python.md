(component-python)=
# Python 扩展绑定

InferRT 通过 pybind11 构建两个 CMake MODULE 扩展（随 `INFERRT_BUILD_PYTHON=ON`、`INFERRT_ENABLE_CUDA=ON`、`INFERRT_BUILD_TENSORRT=ON` 一并生成，并由 `tools/package_runtime_dlls.py` 按匹配 `PYTHON_MODULE_EXTENSION` 部署到 `bin/`）：

- **`inferrt_model_py`**：模型工厂、配置、多后端推理（NumPy 宿主路径与 DLPack 零拷贝路径）及特征前向。
- **`inferrt_ops_py`**：CPU 聚类、曲线拟合，以及支持 NumPy 和 DLPack（CPU/GPU 自动路由至 `ops` 或 `cvcuda`）的 `nms_v2` / `roi_align_v2`。

<!-- AUTO_COMPONENT_SPEC -->

## 1. inferrt_model_py 核心 API

- **特性标志与异常**：模块属性 `tensorrt_enabled`、`onnxruntime_enabled`、`openvino_enabled` 反映编译期开启的后端；异常类型 `InferRTError` 映射自 C++ `irt::Exception`。
- **模型配置 (`ModelConfig`) 与运行目标 (`ModelRuntime`)**：
  - `ModelRuntime` 支持 `"tensorrt:0"`、`"onnxruntime:cpu"`、`"openvino:0"`、`"cpu"`、`"gpu:0"`；
  - `ModelConfig` 可读写 `num_classes`、`input_shape`、`input_shapes`、`input_tensor_names`、`output_tensor_names`、`feature_tensor_names`、`feature_only`、`dynamic_batch`、`dynamic_batch_range`、`runtime`、`precision`（`ModelPrecision.FP32` / `FP16`）。
- **模型生命周期与执行 (`Model`)**：
  - `create_model(name, config=None)`、`is_supported_model(name)`、`get_registered_model_names()`；
  - `build(weights)`、`load(engine)`、`save(engine)`、`build_or_load(weights)`、`set_tensor_shape(name, shape)`、`tensor_shape(name)`、`tensor_dtype(name)`；
  - `infer(inputs, outputs, non_blocking=False)`：接收 NumPy `ndarray`、序列或 `dict`；`outputs` 为 `None` 时自动分配返回；非 TensorRT 后端自动走宿主缓冲区路径；
  - `infer_v2(inputs, outputs, stream_ptr=None, non_blocking=False)`：仅 TensorRT 后端支持，基于 `__dlpack__` 零拷贝绑定 PyTorch GPU 张量与外部 CUDA 流（`outputs` 必须由调用方预分配）；
  - `forward_features(inputs, non_blocking=False)`：返回 `featureOnly` 导出的单个 `ndarray` 或名称字典 `dict[str, ndarray]`。

## 2. inferrt_ops_py 核心 API

- **聚类**：`dbscan(samples, DBSCANConfig)`、`hdbscan(samples, HDBSCANConfig)`，支持 `ClusteringAlgorithm`（`Brute`/`KDTree`/`BallTree`）与 `ClusteringMetric`（`Cosine` 仅支持 `Brute`）。
- **曲线拟合与样条**：`fit_bezier_curve`、`evaluate_bezier_curve`、`make_interp_spline`、`splprep`、`evaluate_b_spline`。
- **NumPy 经典算子**：`nms(boxes, scores, iou_threshold)`、`roi_align(input, rois, output_size, spatial_scale=1.0, sampling_ratio=-1, aligned=False)` 与 `RoIAlign` 类。
- **DLPack 异构零拷贝算子 (`nms_v2` / `roi_align_v2`)**：
  - 要求连续行主序 `float32` DLPack 张量且输入位于同一设备；
  - CUDA 张量直接分派至 `cvcuda::nms` / `cvcuda::roiAlign` 并懒导入 `torch.empty` 在输入设备分配输出（`nms_v2` 会同步拷回 `keep_count` 裁剪返回切片）；CPU 张量走 `ops` 路径。

## 最小使用示例

```python
import numpy as np
import inferrt_model_py as irt_model

cfg = irt_model.ModelConfig()
cfg.precision = irt_model.ModelPrecision.FP16
model = irt_model.create_model("resnet18", cfg)
model.build_or_load("resnet18.wts")

x = np.zeros((1, 3, 224, 224), dtype=np.float32)
logits = model.infer(x, None)
```

```{tip}
**Windows `sys.path` 注意事项**：在开发构建树运行 Python 脚本时，请将 `build/bin`（或安装包的 `bin` 目录）置于 `sys.path` 首位（同时避免加载旧的 `build/lib` 副本），并确保第三方 DLL 已部署至同一 `bin` 目录。
```
