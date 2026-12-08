(samples-benchmarks)=
# 性能基准与计时边界说明

`benchmark/` 目录下的基准目标与 Python 脚本用于测量算子、异步 Engine 与模型前向的客观性能，**不作为安装包的组成部分，也不替代回归测试**。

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
