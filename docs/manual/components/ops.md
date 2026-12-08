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
- **HDBSCAN (`hdbscan` / `hdbscanPrecomputed`)**：
  - `HDBSCANConfig` 支持 `min_cluster_size`（默认 `5`）、`min_samples`（`0` 表示跟随 `min_cluster_size`）、`cluster_selection_epsilon`、`max_cluster_size`、`alpha`、`cluster_selection_method`（`Eom` / `Leaf`）、`allow_single_cluster`。
  - `hdbscanPrecomputed` 接收逐行严格上三角非负有限距离数组 `std::span<const float>`。

### 2. 曲线拟合与插值 (`BezierFit.hpp` / `BSplineInterp.hpp`)

- **Bezier 曲线**：
  - `chordLengthParameters`：生成归一化 `[0, 1]` 弦长参数；
  - `fitBezierCurve`：要求 `degree >= 1` 且样本数 `>= degree + 1`，返回控制点 `[degree + 1, D]` 与残差平方和；
  - `evaluateBezierCurve`：在 `[0, 1]` 参数上求值（要求控制点数 `>= 2`）。
- **B-spline**：
  - `makeInterpSpline(x, y, num_points, num_dims, degree=3)`：构造一维严格递增自变量插值样条，目前支持 `degree = 1` 或 `3`（其他次数抛出 `ERROR_NOT_IMPLEMENTED`）；
  - `splPrep(points, num_points, num_dims, smoothing=0.0f, degree=3, parameters=nullptr)`：参数曲线拟合（`smoothing=0` 为精确插值，对齐 SciPy `splprep`）；
  - `evaluateBSpline`：要求 `num_knots == num_coefficients + degree + 1` 且节点非降序。

### 3. CPU 检测与池化算子 (`NMS.hpp` / `RoIAlign.hpp`)

- `nms(boxes, scores, num_boxes, iou_threshold)`：输入 `[num_boxes, 4]`（`x1, y1, x2, y2`），按分数降序稳定排序并仅在 IoU 严格大于阈值时抑制，返回保留下标。
- `RoIAlign`：接收 `[N, C, H, W]` NCHW 特征图与 `[num_rois, 5]`（`batch_index, x1, y1, x2, y2`），支持 `sampling_ratio <= 0` 自适应网格与 `aligned` 半像素对齐模式。

## 最小使用示例

```cpp
#include <inferrt/ops/HDBSCAN.hpp>

irt::ops::HDBSCANConfig cfg;
cfg.min_cluster_size = 5;
cfg.metric = irt::ops::ClusteringMetric::Euclidean;
cfg.algorithm = irt::ops::ClusteringAlgorithm::Brute;
auto res = irt::ops::hdbscan(features_ptr, num_samples, feature_dim, cfg);
```
