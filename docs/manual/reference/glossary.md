(reference-glossary)=
# 术语表

```{glossary}
SSOT (Single Source of Truth)
  单一真相源原则。相同类型、几何规范、接口契约或清单只在仓库内唯一位置定义，其余位置派生或引用，严禁手抄两份造成分叉。例如 `Tensor.hpp` 是张量描述的 SSOT，`PreprocessSpec.hpp` 是预处理几何的 SSOT，`docs/manual/manifest.json` 搭配 `tools/build_docs.py` 从源码自动派生组件与模型表。

BufferView
  定义在 `inferrt/core/Tensor.hpp` 的非拥有张量缓冲区视图，携带内存指针、`TensorDesc`、总容量字节数、单请求字节数与张量名称，`dataForRequest()` 提供溢出与越界安全的切片访问。

PreprocessSpec / PreprocessGeometry
  定义在 `inferrt/core/PreprocessSpec.hpp` 的统一预处理规范与解析结果，由 `resolvePreprocessGeometry()` 在 CPU 与 CUDA 路径共享相同的缩放、填充（含 `pad_after_normalize`）与中心裁剪坐标。

IExecutionPlan / ITensorRuntimeSession
  定义在 `inferrt/core/ExecutionContract.hpp` 的执行计划与运行会话契约。`IExecutionPlan` 持有不可变共享模型状态；`ITensorRuntimeSession` 为每个并发消费者或 `ExecutionSlot` 持有独立可变形状与绑定。

PipelinePlan / PipelineBuilder
  `InferRT::engine` 中由 C++ 代码定义的不可变计算图契约。校验张量内存类型、阶段递增（`CPU_PREPROCESS` -> `H2D` -> `CUDA_PREPROCESS` -> `CUDA_POSTPROCESS` -> `CPU_POSTPROCESS`）与无环性后冻结 `OperatorRegistry`。

ExecutionSlot / DeviceArena / TicketPool
  `InferenceEngine` 内部并发执行资源。每个 `ExecutionSlot` 独占独立 CUDA 流/事件、`ITensorRuntimeSession` 与按生命周期复用 256B 对齐的 `DeviceArena`；`TicketPool` 管理 Pinned Host 输入/输出缓冲票据。

CompletionOrder
  `InferenceEngine` 内部结果交付组件，保证同一 `source_id` 在 `preserve_source_order=true` 时按提交序列号顺序、且每个请求恰好一次（Exactly-Once）兑现 `std::future`。

CropMaskedMean
  `RoiFeatureEncoder`、`RoiSearch` 与 `RoiCluster` 统一采用的 ROI 语义特征提取方式：按原图裁剪加留边上下文，通过精确几何覆盖掩膜权重对 DINO `x_norm_patchtokens` 加权平均并执行 L2 归一化。

RoiPatchLibrary
  `InferRT::features` 提供的驻显存独立 FP16 ROI 库，支持 `.engine` 或权重直载自动缓存 `.roi_patch_*.engine`，通过 cuBLAS 粗排与 GPU 双向 patch 精排完成毫秒级搜索与聚类，不依赖 Faiss。

DinoRegionSearch
  `InferRT::features` 提供的冻结 DINO 区域检索引擎，使用独立紧凑二进制向量与 `index.json` 存储，结合区域滑窗与四叉树局部姿态投票双通道粗排及 `SparseMatcher` 原维精定位，不依赖 Faiss。

WTS (.wts)
  InferRT 文本格式浮点权重文件，首行为张量总数，后续每行存储张量名、元素数及大端 IEEE-754 float32 十六进制位模式。

DLPack
  跨深度学习框架的零拷贝张量内存交换协议。`inferrt_model_py::Model.infer_v2` 与 `inferrt_ops_py::{nms_v2, roi_align_v2}` 通过 `__dlpack__` 直接接收和复用 PyTorch GPU/CPU 张量与 CUDA 流。

IVF-PQ / IVF-Flat
  Faiss 倒排索引模式。`ImageSearch` 默认在 RAM 使用 `IndexIVFPQ`（乘积量化压缩）；`faiss_backend=CPU` 且 `index_storage=Disk` 时使用 `IndexIVFFlat` 配合 `.faiss.ivfdata` 磁盘倒排文件。
```
