(samples-index)=
# 示例与消费者总览

`samples/` 目录下的 17 个 C++ 示例可执行程序随 `INFERRT_BUILD_SAMPLES=ON` 一并编译与安装（均在 `bin/` 下），演示从版本查询、CUDA 算子到多后端模型、异步 Engine、CPU 视觉与 Faiss/DINO 检索的真实调用方式。

## 全部 C++ 示例目标清单

下表在构建离线文档时直接从仓库 `samples/**/CMakeLists.txt` 的 `add_inferrt_sample(...)` 声明实时扫描生成：

<!-- AUTO_SAMPLES_TABLE -->

## 通用约定与计时参数

多数推理与检索示例共享 `samples/common/SampleSupport.hpp` 命令行辅助工具：

- `--help` / `-h`：打印该示例完整参数说明与默认值；
- `--warmup N` / `--repeat N`：设置预热次数与计时迭代次数；
- `--runtime <spec>`：选择运行后端与设备（如 `tensorrt:0`、`onnxruntime:cpu`、`onnxruntime:0`、`openvino:cpu`）；
- **只读权重目录**。TensorRT 特征模式、ROI Patch 方形引擎和可移植图使用[用户缓存](../concepts/runtime_and_weights.md)。普通 TensorRT 模型仍可能写到权重旁，请为这些样例准备可写副本。显式导出需要可写的目标目录。

按主题查看详细用法与参数说明：
- {doc}`inference_and_engine`：分类、检测、分割、SAM、ONNX、CVCUDA 缩放与异步 Engine 示例。
- {doc}`vision_and_search`：形状/灰度匹配、特征导出、PCA 可视化、DINO 区域检索与 ROI 搜索/聚类评测。
- {doc}`benchmarks`：Google Benchmark C++/Python 性能测量与计时边界说明。
