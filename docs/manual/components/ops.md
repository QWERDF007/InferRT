(component-ops)=
# ops 数值算子

`InferRT::ops` 是纯 CPU、无 CUDA、无 OpenCV 依赖的数值算子库，提供密度聚类（DBSCAN / HDBSCAN）、曲线拟合与插值（Bezier / B-spline）、CPU 非极大值抑制与 RoIAlign。

<!-- AUTO_COMPONENT_SPEC -->

## 核心接口与约束

### 1. 密度聚类 (`Clustering.hpp` / `DBSCAN.hpp` / `HDBSCAN.hpp`)

- **输入布局**：样本矩阵按 `[num_samples, num_features]` 行主序 `float*` 传入；标签中 `-1` 表示噪声点。
- **距离度量 (`ClusteringMetric`)**：`Euclidean`、`Cosine`、`Manhattan`、`Chebyshev`、`Minkowski`（由 `minkowski_p` 指定阶数）。
- **近邻算法 (`ClusteringAlgorithm`)**：`Brute`、`KDTree`、`BallTree`。
  - **关键约束**：`ClusteringMetric::Cosine` **仅支持 `ClusteringAlgorithm::Brute`**；`KDTree` 与 `BallTree` 禁止 `Cosine`，且 `Minkowski` 要求 `minkowski_p >= 1.0`。
- **DBSCAN (`dbscan`)**：默认 `eps=0.5f`、`min_samples=5`、`KDTree` + `Euclidean`，返回 `core_sample_indices` 与 `labels`。
  - 邻域包含自身及距离恰为 `eps` 的点。按各簇首个核心点的输入顺序编号，多个簇共享的边界点取最小编号。边界点不会把两个簇连在一起。
- **HDBSCAN (`hdbscan` / `hdbscanPrecomputed`)**：
  - `HDBSCANConfig` 支持 `min_cluster_size`（默认 `5`）、`min_samples`（`0` 表示跟随 `min_cluster_size`）、`cluster_selection_epsilon`、`max_cluster_size`、`alpha`、`cluster_selection_method`（`Eom` / `Leaf`）、`allow_single_cluster`。
  - `hdbscanPrecomputed` 接收逐行严格上三角非负有限距离数组 `std::span<const float>`。
    例如四个样本依次传入 `d01, d02, d03, d12, d13, d23`，无需对角线或镜像副本。两个入口都拒绝未知选簇方式。
  - 特征输入使用暴力余弦距离时，内部距离缓存占 `8 × n × (n - 1) / 2` 字节。这个数字不含近邻工作区和输出，样本数翻倍时距离缓存约增至四倍。
  - 暴力搜索和预计算距离的核心距离计算都把样本自身计入近邻。有效 `min_samples` 较大时分批选取第 k 小距离，近邻工作区随样本数线性增长。预计算数组仍由调用方持有，计算不会改写数组。

### 2. 曲线拟合与插值 (`BezierFit.hpp` / `BSplineInterp.hpp`)

- **Bezier 曲线**：
  - `chordLengthParameters`：生成归一化 `[0, 1]` 弦长参数；
  - `fitBezierCurve`：要求 `degree >= 1` 且样本数 `>= degree + 1`，返回控制点 `[degree + 1, D]` 与残差平方和；
  - `evaluateBezierCurve`：在 `[0, 1]` 参数上求值（要求控制点数 `>= 2`）。
  - 弦长在双精度下归一化后才转为单精度。多点全部重合时使用均匀参数。分块 QR 只保留当前批次和三角系统，结果仍保留每个样本的参数。残差用实际交付的单精度控制点计算，数值秩不足或控制点超出单精度范围时抛出异常。
- **B-spline**：
  - `makeInterpSpline(x, y, num_points, num_dims, degree=3)`：构造一维严格递增自变量插值样条，目前支持 `degree = 1` 或 `3`（其他次数抛出 `ERROR_NOT_IMPLEMENTED`）；
  - `splPrep(points, num_points, num_dims, smoothing=0.0f, degree=3, parameters=nullptr)`：参数曲线拟合（`smoothing=0` 为精确插值，对齐 SciPy `splprep`）；
  - `evaluateBSpline`：要求 `num_knots == num_coefficients + degree + 1` 且节点非降序。
  - 自动参数也须严格递增。若局部重复点导致参数相同，请合并重复点或显式给出递增参数。正平滑预算约束用返回系数在采样参数处计算的残差平方和。找不到预算内的可表示结果时抛出 `ERROR_INVALID_ARGUMENT`。

### 3. CPU 检测与池化算子 (`NMS.hpp` / `RoIAlign.hpp`)

- **坐标约定边界**：高层视觉/检测/检索 API 统一采用半开矩形 `cv::Rect` / `cv::Rect2f` `(x, y, w, h)`，底层张量算子 `ops::nms` 与 `ops::RoIAlign` 明确保留行主序 `xyxy` (`x1, y1, x2, y2`) 契约。
- `nms(boxes, scores, num_boxes, iou_threshold)`：输入 `[num_boxes, 4]`（`x1, y1, x2, y2`），按分数降序稳定排序并仅在 IoU 严格大于阈值时抑制，返回保留下标。
- `RoIAlign`：接收 `[N, C, H, W]` NCHW 特征图与 `[num_rois, 5]`（`batch_index, x1, y1, x2, y2`），支持 `sampling_ratio <= 0` 自适应网格与 `aligned` 半像素对齐模式；实现层在入口处校验索引/维度溢出并在通道循环外预计算每 ROI 1D 双线性采样权重表（零采样网格退化直接填零）。

## 最小使用示例

```cpp
#include <inferrt/ops/HDBSCAN.hpp>

irt::ops::HDBSCANConfig cfg;
cfg.min_cluster_size = 5;
cfg.metric = irt::ops::ClusteringMetric::Euclidean;
cfg.algorithm = irt::ops::ClusteringAlgorithm::Brute;
auto res = irt::ops::hdbscan(features_ptr, num_samples, feature_dim, cfg);
```
