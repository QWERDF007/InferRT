# InferRT 文档与工程索引

| 导航： [离线手册源码](manual/index.md) | [文档发布契约](../config/doc_contract.json) | [文档依赖清单](requirements.txt) | [工具脚本手册](../tools/README.md) | [任务账本](../WORKLOG.md)

本文件仅维护指向权威源码、构建配置、测试门禁与离线手册的唯一索引（SSOT），不复述代码逻辑或安装细节。

## 1. 验证门禁与任务账本

| 类别 | 入口 | 说明 |
| --- | --- | --- |
| 任务账本与阻塞裁决 | [../WORKLOG.md](../WORKLOG.md) | 唯一真实交付状态、验证命令证据与待裁决事项 |
| 静态质量门禁 | [../tools/quality_gates.py](../tools/quality_gates.py) | 检查源码残留、公共头边界、CMake 规则、CUDA 分配及安装树可重定位性 |
| CI 报告校验器 | [../tools/validate_test_report.py](../tools/validate_test_report.py) | 解析 JUnit XML，校验零失败、必选 case 与受控 skip 正则 |
| 工具与元数据契约测试 | [../tests/tools/](../tests/tools/) | 纯标准库 / PyYAML 契约测试（含文档同步与构建契约测试） |
| 离线手册端到端测试 | [../tests/docs/test_docs_sphinx.py](../tests/docs/test_docs_sphinx.py) | Sphinx 完整构建、非 ASCII 路径、隔离环境与失败回滚验证 |
| 持续集成流水线 | [../.github/workflows/ci.yml](../.github/workflows/ci.yml) | Linux / Windows 多预设构建、安装消费与质量作业定义 |

## 2. 按任务直达入口

| 工程任务 | 权威源码 / 工具入口 | 离线手册 |
| --- | --- | --- |
| 快速上手与 CMake 集成 | [../CMakePresets.json](../CMakePresets.json) | [快速开始](manual/getting_started/quickstart.md) |
| 安装目录结构与重定位消费 | [../tests/packaging/](../tests/packaging/) | [安装包布局](manual/getting_started/package_layout.md) |
| 预处理几何与张量/会话契约 | [PreprocessSpec.hpp](../src/core/include/inferrt/core/PreprocessSpec.hpp) | [张量与执行契约](manual/concepts/tensor_and_execution.md) |
| 异步推理流水线与槽位调度 | [InferenceEngine.hpp](../src/engine/include/inferrt/engine/InferenceEngine.hpp) | [engine 组件手册](manual/components/engine.md) |
| 原生权重建图（WTS / Safetensors / PyTorch） | [IModel.hpp](../src/model/include/inferrt/model/IModel.hpp) | [运行时与权重格式](manual/concepts/runtime_and_weights.md) |
| 支持模型目录与权重导出转换 | [samples/model/python/](../samples/model/python/) | [内置模型目录](manual/models/catalog.md) |
| DINO 无 Faiss 区域检索流程 | [DinoRegionSearch.hpp](../src/features/include/inferrt/features/DinoRegionSearch.hpp) | [DINO 区域检索指南](manual/guides/dino_region_search.md) |
| ROI 特征检索、聚类与 GPU Patch 图库 | [RoiCluster.hpp](../src/features/include/inferrt/features/RoiCluster.hpp) | [ROI 检索与聚类指南](manual/guides/roi_search_and_cluster.md) |

## 3. 组件矩阵（10 个 C++ 组件 + Python 绑定）

| 组件 | 源码根目录 | 公共头 / 绑定入口 | 内部设计 / 流程索引 | 离线手册 |
| --- | --- | --- | --- | --- |
| `core` | [../src/core/](../src/core/) | [include/inferrt/core/](../src/core/include/inferrt/core/) | - | [core.md](manual/components/core.md) |
| `util` | [../src/util/](../src/util/) | [include/inferrt/util/](../src/util/include/inferrt/util/) | - | [util.md](manual/components/util.md) |
| `ops` | [../src/ops/](../src/ops/) | [include/inferrt/ops/](../src/ops/include/inferrt/ops/) | - | [ops.md](manual/components/ops.md) |
| `vision` | [../src/vision/](../src/vision/) | [include/inferrt/vision/](../src/vision/include/inferrt/vision/) | - | [vision.md](manual/components/vision.md) |
| `cvcuda` | [../src/cvcuda/](../src/cvcuda/) | [include/inferrt/cvcuda/](../src/cvcuda/include/inferrt/cvcuda/) | - | [cvcuda.md](manual/components/cvcuda.md) |
| `model` | [../src/model/](../src/model/) | [include/inferrt/model/](../src/model/include/inferrt/model/) | - | [model.md](manual/components/model.md) |
| `engine` | [../src/engine/](../src/engine/) | [include/inferrt/engine/](../src/engine/include/inferrt/engine/) | [src/engine/design.md](../src/engine/design.md) | [engine.md](manual/components/engine.md) |
| `features` | [../src/features/](../src/features/) | [include/inferrt/features/](../src/features/include/inferrt/features/) | [DinoRegionSearchFlow.md](../src/features/DinoRegionSearchFlow.md) / [RoiClusterFlow.md](../src/features/RoiClusterFlow.md) | [features.md](manual/components/features.md) |
| `search` | [../src/search/](../src/search/) | [include/inferrt/search/](../src/search/include/inferrt/search/) | [ImageSearchFLow.md](../src/search/ImageSearchFLow.md) / [RoiSearchFlow.md](../src/search/RoiSearchFlow.md) | [search.md](manual/components/search.md) |
| `task` | [../src/task/](../src/task/) | [include/inferrt/task/](../src/task/include/inferrt/task/) | - | [task.md](manual/components/task.md) |
| `python` | [../src/python/](../src/python/) | [InferRTModelPybind.cpp](../src/python/InferRTModelPybind.cpp) / [InferRTOpsPybind.cpp](../src/python/InferRTOpsPybind.cpp) | - | [python.md](manual/components/python.md) |

## 4. 构建、预设与安装包交付

| 主题 | 权威文件 | 职责 |
| --- | --- | --- |
| 顶层构建与选项 | [../CMakeLists.txt](../CMakeLists.txt) | 统一版本 `0.5.0`、功能开关、子模块编排与可选 `inferrt_docs` 目标 |
| 配置与构建预设 | [../CMakePresets.json](../CMakePresets.json) | `core-only` / `cpu-vision` / `cuda` / `full` 预设及配套构建器 |
| 包导出与组件闭包 | [../cmake/ConfigCMakePackage.cmake](../cmake/ConfigCMakePackage.cmake) / [../cmake/InferRTConfig.cmake.in](../cmake/InferRTConfig.cmake.in) | 各组件独立导出 Targets 及下游 `find_package(InferRT)` 依赖解析 |
| 第三方依赖清单 | [../tools/dependencies.json](../tools/dependencies.json) | OpenCV、CUDA、TensorRT、ONNX Runtime、OpenVINO、Faiss/MKL、Python 默认路径与运行库模式 |
| 运行库显式部署 | [../tools/package_runtime_dlls.py](../tools/package_runtime_dlls.py) | 按开启特性与平台收集项目库、Python 扩展及外部运行库至安装目录 |
| 下游重定位验证 | [../tests/packaging/](../tests/packaging/) | 独立外部工程对已安装 SDK 的配置、链接与重定位回归校验 |

## 5. 离线说明手册与文档同步契约

| 组件 | 路径 | 作用 |
| --- | --- | --- |
| 手册总入口 | [manual/index.md](manual/index.md) | Sphinx + MyST + Furo 离线 HTML SDK 手册门户与目录树 |
| 组件目录清单 | [manual/manifest.json](manual/manifest.json) | 受管组件顺序、启用开关与手册相对链接 SSOT |
| Sphinx 主题与扩展配置 | [manual/conf.py](manual/conf.py) | Furo 双色主题、本地搜索及静态资源配置 |
| 发布与完整性契约 | [../config/doc_contract.json](../config/doc_contract.json) | 规定交付目录名 `doc`、入口 `index.html` 与组件链接格式 |
| 派生同步与构建脚本 | [../tools/build_docs.py](../tools/build_docs.py) / [../tools/docs_runtime.py](../tools/docs_runtime.py) / [../tools/docs_integrity.py](../tools/docs_integrity.py) | 从源码派生 `AUTO_*` 区块、调用隔离 Sphinx 构建、原子发布及静态完整性校验 |
| 文档 Python 依赖锁 | [requirements.txt](requirements.txt) | 锁定 `Sphinx`、`myst-parser`、`furo` 与 `jieba` 精确版本 |

## 6. 样例与基准入口

| 类别 | 源码根目录 | 手册汇总 |
| --- | --- | --- |
| 推理、分割、Engine 与 Python 示例 | [../samples/](../samples/) | [样例总览](manual/samples/index.md) |
| CVCUDA、Engine、视觉与检索基准 | [../benchmark/](../benchmark/) / [../tools/inferrt-benchmark](../tools/inferrt-benchmark) | [基准测试指南](manual/samples/benchmarks.md) |

## 7. 公共契约关键裁决点

| 契约主题 | 权威源码位置 | 手册参考 |
| --- | --- | --- |
| C ABI 状态码与 TLS 错误队列 | [Status.h](../src/core/include/inferrt/core/Status.h) | [error_codes.md](manual/reference/error_codes.md) |
| 张量描述、执行计划与独立会话 | [ExecutionContract.hpp](../src/core/include/inferrt/core/ExecutionContract.hpp) | [public_contracts.md](manual/reference/public_contracts.md) |
| 跨 CPU/CUDA 预处理几何规范 | [PreprocessSpec.hpp](../src/core/include/inferrt/core/PreprocessSpec.hpp) | [preprocess_geometry.md](manual/concepts/preprocess_geometry.md) |
| ROI 语义裁剪契约（仅保留 `CropMaskedMean`） | [RoiFeature.hpp](../src/features/include/inferrt/features/RoiFeature.hpp) | [roi_search_and_cluster.md](manual/guides/roi_search_and_cluster.md) |

## 8. 仓库认知与开发规则

| 资产 | 路径 | 用途 |
| --- | --- | --- |
| 工程规范与 AOCI 协议 | [../AGENTS.md](../AGENTS.md) | 编码原则、TDD/文档要求、`WORKLOG.md` 规范与 AOCI 运行合同 |
| AOCI 根清单与卷索引 | [../aoci.txt](../aoci.txt) / [../aoci.meta.txt](../aoci.meta.txt) / [../aoci.code.txt](../aoci.code.txt) | 仓库级结构化认知资产 |
