## 稠密聚类对照

使用构建选定的 Python，安装 NumPy 和 psutil。将 `PYTHONPATH` 指向待测安装包的 `bin`，分别启动独立进程，避免混用扩展和峰值。

```powershell
foreach ($case in 'Brute','KDTree','BallTree','Cosine','Minkowski') {
    python benchmark/python/benchmark_dense_clustering.py $case
}
```

Windows CPU Release，固定种子 16，进程亲和掩码 65535。预热一次后取七次中位数，含 Python 调用与返回，不含造数和摘要。五组标签和对应核心下标或成员概率的 SHA-256 均与改动前一致。峰值为整个进程的 Windows 工作集，缺少该计数器的平台报告 unavailable。

| 输入 | 旧版 ms | 新版 ms | 旧版峰值 MiB | 新版峰值 MiB |
|---|---:|---:|---:|---:|
| DBSCAN Brute | 221.215 | 0.740 | 37.00 | 37.11 |
| DBSCAN KDTree | 24.883 | 0.660 | 36.46 | 36.25 |
| DBSCAN BallTree | 24.629 | 0.849 | 36.29 | 36.34 |
| HDBSCAN Cosine，3072 × 8 | 86.389 | 78.063 | 108.89 | 73.04 |
| HDBSCAN Minkowski，p=1.5，768 × 8 | 24.658 | 24.569 | 40.77 | 38.53 |

DBSCAN 使用 4096 × 3 的单簇，所有点互为邻居，专门测量提前结束的收益。多簇和稀疏数据仍可能遍历全部点对。HDBSCAN 使用四组带扰动的向量，主要观察缓存占用。

### 大邻域 HDBSCAN

沿用上述计时环境。用 `--neighbors` 指定 HDBSCAN 的 `min_samples`。Sparse 为三个三维点群，每八个样本取一个放大 30 倍，Wide 为四组 128 维向量。两组都用欧氏距离。下面比较的是压缩距离缓存已启用的版本与分批选择核心距离的版本。

```powershell
foreach ($case in 'Sparse','Wide','Cosine','Minkowski') {
    python benchmark/python/benchmark_dense_clustering.py $case --neighbors 192
}
```

| 输入 | 旧版 ms | 新版 ms | 旧版峰值 MiB | 新版峰值 MiB |
|---|---:|---:|---:|---:|
| Sparse，2048 × 3 | 233.255 | 184.789 | 39.38 | 36.73 |
| Wide，1024 × 128 | 62.215 | 25.381 | 39.04 | 39.03 |
| Cosine，3072 × 8 | 282.264 | 123.265 | 77.46 | 73.52 |
| Minkowski，768 × 8 | 57.878 | 27.244 | 39.53 | 38.59 |

四组输出摘要分别一致。分批时，未缓存的部分点对会计算两次，因此小邻域继续共享点对。以 Sparse 为例，强制从 33 个邻居开始分批时耗时从 115.542 增至 184.731 ms。最终保留前 160 个邻居范围的原策略，161 个邻居时实测从 198.647 降到 184.028 ms。切换点仅为实现选择，收益随样本分布和硬件变化。

## 曲线拟合的大样本对照

Windows CPU Release，使用相同 Python 环境和独立安装包，进程亲和掩码 65535。每项使用独立进程，按下列方式生成数据。首次调用预热，随后七次调用取中位数，含返回结果，不含造数和读取 Python 属性。

```python
import numpy as np
import inferrt_ops_py as ops

from statistics import median
from time import perf_counter_ns

case = "fit"  # 另两项分别设置为 "interp"、"smooth"
n = {"fit": 1000000, "interp": 250000, "smooth": 8192}[case]
u = np.linspace(0, 1, n, dtype="f")
points = np.stack([u, u * u], axis=1)

def run():
    if case == "fit":
        return ops.fit_bezier_curve(points, 3, u)
    return ops.splprep(points, 0.001 if case == "smooth" else 0.0, 3, u)

result = run()
times = []
for _ in range(7):
    start = perf_counter_ns()
    result = run()
    times.append((perf_counter_ns() - start) / 1e6)
print(median(times), result.residual_sum_squares)
```

| 场景 | 旧版 ms | 新版 ms |
|---|---:|---:|
| 三次 Bezier，100 万点 | 31.362 | 25.786 |
| 三次插值，25 万点 | 23.330 | 20.660 |
| 三次平滑，8192 点 | 5.533 | 5.623 |

Bezier 去掉了整张基函数表。仅此表原需 30.52 MiB，分块 QR 的主矩阵为 260 × 6 个 double。两个版本都保留输出参数数组。平滑耗时略增，本次数据不支持平滑加速结论。

## 其他基准

  用法示例：

  'D:\Software\anaconda3\envs\py312\python.exe' benchmark\python\benchmark_clustering.py --benchmark_min_time=0.05s
  --benchmark_format=json --benchmark_out=benchmark\python\results\clustering.json --benchmark_out_format=json

  'D:\Software\anaconda3\envs\py312\python.exe' benchmark\python\benchmark_curve.py --benchmark_min_time=0.05s
  --benchmark_format=json --benchmark_out=benchmark\python\results\curve.json --benchmark_out_format=json

  'D:\Software\anaconda3\envs\py312\python.exe' benchmark\python\plot_benchmark_results.py
  benchmark\python\results\clustering.json benchmark\python\results\curve.json --output-dir benchmark\python\plots

不传 JSON 参数时，脚本默认读取 benchmark\python\results\*.json，图片默认保存到 benchmark\python\plots。
聚类图会按 D 维度拆分，N 轴默认使用 log scale。支持参数：
--image-format png|svg|pdf、--linear-x、--log-y、--time-field real_time|cpu_time。

## DINO / LingBot-Vision

`benchmark_vision.py` 比较 PyTorch 与 InferRT 的 GPU 常驻前向，默认覆盖：

- `dinov2_vits14`、`dinov2_vitb14`
- `dinov3_vits16`、`dinov3_vitb16`
- `lingbot_vision_vits16`、`lingbot_vision_vitb16`

每个模型会测试 batch `1,2,4,8` 和 FP32/FP16。默认模型、权重和源码路径分别对应：

- `F:\models\dinov2`、`F:\models\dinov3`、`F:\models\lingbot-vision`
- `F:\Github\DINO-based\dinov2`、`F:\Github\DINO-based\dinov3`
- `F:\Github\lingbot-vision`

首次运行会把 LingBot-Vision 的 `.pt` 转成 `.wts`，放在 `build\benchmark_vision_artifacts`，并由 C++ benchmark 复用：

```powershell
python benchmark\python\benchmark_vision.py `
  --benchmark_min_time=0.05s `
  --benchmark_format=json `
  --benchmark_out=benchmark\python\results\vision.json
```

可用 `--models dinov2_vits14,lingbot_vision_vits16`、`--batches 1,2`、
`--precisions fp32,fp16` 缩小测试范围；`--build-dir`、`--model-root`、
`--dino-root` 和 `--lingbot-root` 可覆盖默认路径。

## C++ TensorRT benchmark

构建目标为 `inferrt_benchmark_vision_models`。它只统计 CUDA event 包围的
InferRT 推理时间，支持相同的模型、动态 batch、FP32/FP16 参数：

```powershell
build\bin\inferrt_benchmark_vision_models.exe `
  --models all --batches 1,2,4,8 --precisions fp32,fp16 `
  --benchmark_min_time=0.05s
```

C++ benchmark 会递归搜索 `--weights-root`（默认 `F:\models`）和
`--artifact-root`（默认 `build\benchmark_vision_artifacts`）中的 `.wts`。
DINO 的现有 `.wts` 可直接使用；LingBot-Vision 需要先运行上面的 Python
benchmark 生成 `.wts`，或者手动传入 `--weights-file`。FP16/FP32 engine
会通过 manifest 中的 precision 字段区分缓存。
