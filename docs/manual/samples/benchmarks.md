(samples-benchmarks)=
# 性能基准与计时边界说明

`benchmark/` 目录下的基准目标与 `tools/inferrt-benchmark` 八组独立 CLI 用于测量算子、异步 Engine、检索与模型前向的客观性能，**不作为安装包的组成部分，也不替代回归测试**。

## 统一 Benchmark CLI (`tools/inferrt-benchmark`)

带 Python 绑定的安装或构建树将入口命令配置在 `tools/inferrt-benchmark`（Windows 提供 `inferrt-benchmark.cmd`，SDK 安装包写入 `bin/`）。八组基准各自独立运行并输出包含环境清单、硬件与缓存指纹、`p50`/`p95`/`p99`/`mean` 延迟、误差校验及内存增量的 JSON / CSV / Markdown 报告（不输出综合评分或推荐建议）：

| 组名 (`group`) | 源码入口 | 测量对象与覆盖方法 |
| --- | --- | --- |
| `match` | `tools/benchmark_match.py` | `shape`、`ncc`、`opencv`、`region-matcher`、`dino-region` 标注图库目标定位召回与定位误差 |
| `retrieval` | `tools/benchmark_retrieval.py` | `roi`、`patch-stretch`、`patch-letterbox`、`patch-crop` 已知候选框特征检索召回与延迟 |
| `index` | `tools/benchmark_suites.py` | `exact-numpy`、`gallery-cpu`、`gallery-gpu` 向量近邻一致性与检索延迟 |
| `features` | `tools/benchmark_suites.py` | `dinov2_vits14`、`dinov3_vits16` 等特征提取延迟、尺寸与吞吐 |
| `metrology` | `tools/benchmark_suites.py` | `circle-gauge`、`line-gauge`、`width-gauge`、`fit-line`、`fit-circle` 视觉量具与几何拟合延迟 |
| `image` | `tools/benchmark_suites.py` | `opencv-resize`、`opencv-cvtcolor`、`opencv-integral`、`inferrt-integral` 与 `cuda-ops-cpp`（含 `steady_allocations`） |
| `runtime` | `tools/benchmark_suites.py` | 同一编码器在 `direct`、`batch` 与 `stream` 三条执行路径下的前向延迟及输出一致性（`max_abs_diff`） |
| `ops` | `tools/benchmark_suites.py` | 聚类（`dbscan-*`、`hdbscan-*`）、曲线拟合（`bezier`、`bspline`、`splprep`）、`nms-cpu` / `nms-cuda` / `nms-cuda-stateful` 与 `roi-align-cpu` / `roi-align-cuda` 等价性及 `steady_allocations` |

直接运行常用命令示例（源码树运行需设置 `PYTHONPATH=build/full/bin` 后调用 `tools/inferrt-benchmark`，安装包内 `bin/inferrt-benchmark` 可直接运行；未传 `--output` 时，`match` 与 `retrieval` 分别默认输出至 `benchmark_output/match` 与 `benchmark_output/retrieval`）：

```powershell
# 纯 CPU 原图定位（无需外部模型权重）
inferrt-benchmark match `
  --dataset "assets/数据/标注数据" `
  --methods shape,ncc,opencv `
  --output build/bench/match

# 含深度学习区域定位与候选区域检索（需显式提供本机权重路径）
inferrt-benchmark match `
  --dataset "assets/数据/标注数据" `
  --methods shape,ncc,opencv,region-matcher `
  --weights "<path-to-dinov3_vits16.wts>" `
  --output build/bench/match-full

inferrt-benchmark retrieval `
  --dataset "assets/数据/标注数据" `
  --methods roi,patch-stretch,patch-letterbox,patch-crop `
  --weights "<path-to-dinov3_vits16.wts>" `
  --output build/bench/retrieval
```

## C++ Google Benchmark 目标

| 目标名称 | 源码位置 | 测量对象与计时边界 |
| --- | --- | --- |
| `inferrt_benchmark_cuda_ops` | `benchmark/cvcuda/ops/` | `Resize`/`CvtColor`/`LetterBox`/`Integral`/`AdaptiveThreshold`（CUDA Event 纯 GPU 与端到端计时）；`BM_NMS` 预热后断言 `steady_allocations == 0` 并报告 p50/p95/p99。 |
| `inferrt_benchmark_engine` | `benchmark/engine/` | 对比 `IModel direct`、`Engine sync` 与 `Engine async` 的端到端延迟与墙钟吞吐（不含图像解码、加载与预热），并报告队列与 TicketPool 高水位。 |
| `inferrt_benchmark_vision_models` | `benchmark/vision_models/` | DINOv2/DINOv3 与 LingBot-Vision 在不同 batch（`1,2,4,8`）和精度（`FP32`/`FP16`）下 H2D 完成后的纯 CUDA Event 前向耗时。 |
| `inferrt_benchmark_shape_template` | `benchmark/shape_template/` | 对照标量、AVX2 与 AVX512 梯度内核，测量 `ShapeModel` 模板搜索与几何测量耗时（缺少硬件指令自动标记跳过）。 |

## Python 对照基准 (`benchmark/python/`)

- `benchmark_clustering.py`：对比 `inferrt_ops_py` 的 DBSCAN/HDBSCAN 与 `scikit-learn`（`Cosine` 仅测 Brute，其余覆盖 Brute/KDTree/BallTree）。
- `benchmark_curve.py`：对比 Bezier 拟合/求值与 B-spline `make_interp_spline` / `splprep` / `evaluate_b_spline` 与 `SciPy`。
- `benchmark_vision.py`：对比 PyTorch 与 `inferrt_model_py` 的 GPU 常驻前向性能。
- `plot_benchmark_results.py` 与 `benchmark/vision_models/collect_results.py`：解析 Google Benchmark JSON 并生成图表与汇总表。

```{important}
**不可混比边界**：C++ `BenchmarkVisionModels` 统计的是 CUDA Event 设备端纯推理耗时，而 Python `benchmark_vision.py` 统计的是包含主机侧绑定与流同步的常驻前向耗时，二者计时边界不同，不能直接混作同一条曲线比较。
```
