# InferRT 说明文档

InferRT 是面向工业视觉检测、特征编码与向量检索的高性能模块化 C++20 / Python 推理 SDK（v0.4.0）。底层以 `core` 张量与执行契约为唯一真相源，向下按需封装 CPU 视觉测量与模板匹配、CPU 数值算子、CVCUDA 设备预处理以及 TensorRT / ONNX Runtime / OpenVINO 多后端推理，向上提供异步高吞吐 `InferenceEngine`、DINO 区域检索、驻显存 `RoiPatchLibrary`、Faiss 检索与 pybind11/DLPack 扩展。

本手册随 SDK 离线安装，覆盖构建配置、安装布局、核心契约、全部 9 个 C++ 组件与 2 个 Python 扩展、156 个注册模型键、专题指南与故障诊断。

<div class="portal-grid">
  <a class="portal-card" href="getting_started/quickstart.html">
    <div class="portal-card-title">快速上手与构建部署</div>
    <div class="portal-card-desc">掌握 CMake 预设选型、find_package 组件消费、运行库显式打包与独立安装包目录边界。</div>
    <div class="portal-card-cta">从这里开始 →</div>
  </a>
  <a class="portal-card" href="concepts/architecture.html">
    <div class="portal-card-title">核心概念与执行契约</div>
    <div class="portal-card-desc">理解五层依赖拓扑、Tensor/BufferView 边界、PreprocessSpec 几何与多后端权重直载。</div>
    <div class="portal-card-cta">理解架构 →</div>
  </a>
  <a class="portal-card" href="components/index.html">
    <div class="portal-card-title">组件与 Python 参考</div>
    <div class="portal-card-desc">查阅全部 9 个 C++ 组件（core 到 search）与 Python 绑定的公共头文件清单、依赖闭包与 API 契约。</div>
    <div class="portal-card-cta">查阅组件 →</div>
  </a>
  <a class="portal-card" href="models/catalog.html">
    <div class="portal-card-title">模型库、检索与示例</div>
    <div class="portal-card-desc">浏览 12 个模型族 156 个注册键、DINO 区域检索与 ROI 路径对比、17 个 C++ 示例及基准用法。</div>
    <div class="portal-card-cta">深入应用 →</div>
  </a>
</div>

## 推荐阅读路径

- **首次接入 InferRT**：依次阅读 {doc}`getting_started/quickstart`、{doc}`getting_started/build_and_install` 与 {doc}`getting_started/package_layout`，跑通首个 CMake 下游消费工程与示例程序。
- **理解核心契约与预处理**：阅读 {doc}`concepts/tensor_and_execution`、{doc}`concepts/preprocess_geometry` 与 {doc}`concepts/runtime_and_weights`，确保预处理几何、权重直载与多后端执行边界对齐。
- **按组件查 API**：前往 {doc}`components/index` 或直接从左侧 **组件参考** 进入目标模块页，查看安装树公共头列表与主要接口。
- **部署高阶能力与排障**：按需阅读 {doc}`guides/dino_region_search`、{doc}`guides/roi_search_and_cluster`、{doc}`models/catalog`，出现异常或状态码时查阅 {doc}`reference/error_codes` 与 {doc}`reference/troubleshooting`。

```{tip}
左侧顶部搜索栏支持**离线中文分词与英文标识符混合检索**。您可以直接输入中文概念（如「模板匹配」、「区域检索」、「状态码」）或 C++/Python 标识符（如 `InferenceEngine`、`PreprocessSpec`、`CropMaskedMean`、`RoiPatchLibrary`、`safetensors`），立即定位对应章节。
```

```{toctree}
:maxdepth: 2
:hidden:
:caption: 入门与总览

getting_started/quickstart
getting_started/build_and_install
getting_started/package_layout
```

```{toctree}
:maxdepth: 2
:hidden:
:caption: 核心概念与架构

concepts/architecture
concepts/tensor_and_execution
concepts/preprocess_geometry
concepts/runtime_and_weights
```

<!-- AUTO_COMPONENT_TOCTREE -->

```{toctree}
:maxdepth: 2
:hidden:
:caption: 专题与模型指南

models/catalog
models/export_and_conversion
guides/dino_region_search
guides/roi_search_and_cluster
```

```{toctree}
:maxdepth: 2
:hidden:
:caption: 示例与性能基准

samples/index
samples/inference_and_engine
samples/vision_and_search
samples/benchmarks
```

```{toctree}
:maxdepth: 2
:hidden:
:caption: 辅助与质量门禁

reference/public_contracts
reference/error_codes
reference/troubleshooting
reference/glossary
```
