(concepts-architecture)=
# 分层架构与设计原则

InferRT 采用严格单向依赖的分层架构。每一层的公共边界仅向下一层公开抽象契约，将具体的第三方后端句柄、CUDA 内核、SIMD 指令集选择与内部缓存策略全部隔离在私有实现中。

## 五层依赖拓扑

![InferRT 五层模块依赖拓扑](../_images/architecture_layers.svg)

各层次职责与依赖规则如下（精确目标依赖与安装导出的最终权威为 `src/CMakeLists.txt` 与 `cmake/InferRTConfig.cmake.in`）：

- **基础契约层（无 GPU / 无 OpenCV 依赖）**：
  - `InferRT::core`：所有上层共享的唯一真相源（SSOT），包含错误码与线程局部状态（TLS）、异常边界、溢出生安全的 `Shape`/`TensorDesc`/`BufferView`、预处理几何 `PreprocessSpec` 与后端无关执行契约。
  - `InferRT::util`：依赖 `core`，提供错误格式化与 `IRT_CHECK_THROW`、动态加载 NVML 的设备查询、JSON 清单、路径探测与计时；不静态链接 CUDA 或 NVML。
  - `InferRT::ops`：仅依赖 `core`（不依赖 `util`），提供纯 CPU 的 DBSCAN/HDBSCAN 密度聚类（Brute / KDTree / BallTree）、Bezier 与 B-spline 曲线拟合、NMS 与 RoIAlign。
- **CPU 视觉层（仅依赖 `core` 与 OpenCV）**：
  - `InferRT::vision`：提供亚像素卡尺、直线/圆稳健拟合、点线二维对齐、多卡尺测量组 `MetrologyModel`、仿射重采样及多尺度 `ShapeModel`/`NccModel` 匹配。运行时自动分发标量、AVX2 与 AVX512（需 F+BW），绝不向外导出任何 ISA 私有头文件。
- **GPU 加速与多运行时层**：
  - `InferRT::cvcuda`：依赖 `core`、`util`、CUDA 运行时与 `opencv_core`，通过 move-only PImpl 包装 CUDA 图像预处理与 NMS/RoIAlign 算子。
  - `InferRT::model`：依赖 `core`、`util`，对上公开 `IModel`/`IModelConfig`/`ModelFactory`/`IBackendRuntime`，对下私有封装 TensorRT、miniz（ZIP 解析）以及可选的 ONNX Runtime / OpenVINO 后端。
- **高阶服务与 Python 绑定层**：
  - `InferRT::engine`：组合 `core`、`util`、`model` 与可选 `cvcuda` / `vision`，以不可变 `PipelinePlan` 驱动多线程 CPU 前后处理与多执行槽异步推理（支持 CUDA/TensorRT 与纯 CPU ONNX Runtime / OpenVINO 构建）。
  - `InferRT::features`：组合 `core`、`util`、`ops`、`model` 与可选 `cvcuda` / `vision`，提供整图/ROI 语义编码、聚类、单图 `RegionMatcher`、统一 `RegionGallery`、驻显存 `RoiPatchLibrary`、`SAMImagePredictor` 与 `DinoRegionSearch`（独立紧凑索引，不依赖 Faiss）。
  - `InferRT::search`：在 `features` 之上私有链接 Faiss（及 MKL），提供精确 `ImageGallery`/`RoiGallery` 与持久化 `ImageSearch`（RAM IVF-PQ / CPU 磁盘 IVF-Flat）及 `RoiSearch`（`CropMaskedMean` 精确/近似检索）。
  - `InferRT::task`：位于 `engine`、`features` 与可选 `search` 之上的编排层，提供 `FeatureStream`（`openStream`）、检测-裁剪-编码-检索 `Task` 与有界微批异步 `TaskStream`，消除兄弟组件间跨层耦合。
  - `inferrt_ops_py` / `inferrt_vision_py` / `inferrt_image_py` / `inferrt_model_py`：通过 pybind11 按组件能力暴露算子、工业视觉、同步图像任务与完整模型/流式/图库接口，支持 NumPy 与 DLPack 零拷贝互操作。

## 三条全局架构不变量

1. **公共头文件零后端与私有类型泄漏**：`src/*/include/` 下的全部公共头严禁出现 `NvInfer.h`、`nvinfer1::`、`priv::` 或 `/priv/`。`tools/quality_gates.py` 会在 CI 中静态拦截任何违规。
2. **CUDA 设备内存 RAII 管理**：除具备显式析构/重置所有者的 `Buffers`、`Allocator`、`Workspace`、`DeviceArena` 外，业务代码中禁止散落裸 `cudaMalloc`/`cudaFree`。
3. **构建与部署职责解耦**：`CMakeLists.txt` 与各子目录 CMake 脚本绝不调用 `copy_if_different` 或运行库打包脚本；第三方依赖统一经 `tools/dependencies.json` 与 `tools/package_runtime_dlls.py` 显式部署。
