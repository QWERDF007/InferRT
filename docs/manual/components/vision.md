(component-vision)=
# vision 工业视觉

`InferRT::vision` 提供纯 CPU 高精度工业视觉算法（仅依赖 `core` 与 OpenCV），涵盖亚像素卡尺、稳健几何拟合、二维刚体/相似/仿射对齐、多卡尺测量模型、仿射图像重采样以及多尺度轮廓/灰度相关模板匹配。内部按运行时 CPU 特性自动调度标量、AVX2 与 AVX512（F+BW）内核，不导出任何 ISA 私有头文件。

<!-- AUTO_COMPONENT_SPEC -->

![InferRT::vision 纯 CPU 测量、对齐变换与模板匹配体系](../_images/vision_metrology_matching.svg)

## 核心能力概览

### 1. 基础几何与通道提取 (`VisionTypes.hpp`)

- 统一图像坐标约定：**像素中心位于整数坐标 `(col, row)`，图像平面内正角度为顺时针（x 向右、y 向下）**。
- `Transform2D`：6 系数行主序二维仿射矩阵 `[m00, m01, tx, m10, m11, ty]`，约定由**参考坐标映射至当前图像坐标**，提供 `fromRigid`、`fromSimilarity`、`apply`、`inverse`、`compose`、`isRigid`、`isSimilarity`。
- `extractSingleChannel8U(image, ColorChannelMode)`：统一校验并转换为单通道 `CV_8UC1`（支持 `LuminanceGray`、`Channel0`、`ChannelRed`）。

### 2. 亚像素卡尺与边缘对 (`Caliper.hpp`)

- `MeasureRectangle2`：`length1`（扫描轴半长 `>= 1.0`）、`length2`（切向平均半宽 `>= 0.0`）与 `angle_rad`。
- `CaliperHandle`：预计算扫描采样网格，可跨帧复用；提供 `measurePos`（单边缘）、`measurePairs`（边缘对）与 `sampleIntensityProfile`。
- 支持 `EdgeTransition`（`All` / `Positive` / `Negative`）、`EdgeSelect`（`All` / `First` / `Last` / `Strongest` / `Nearest`）、三种亚像素峰值模式（`Parabolic` / `GaussianZeroCrossing` / `CubicSpline`）与 `contrast_normalized`（默认 `true`，使理想阶跃对比度跨尺度可比）。

### 3. 稳健几何拟合与点线配准 (`GeometryFit.hpp`)

- `fitLine`：支持 `Regression`（正交 TLS）、`Huber`、`Tukey`、`Drop`、`Gauss`、`MsacLoRansac`。
- `fitCircle`：支持 `AlgebraicHyper`、`AlgebraicHuber`、`AlgebraicTukey`、`GeometricLM`、`GeometricHuber`、`GeometricTukey`、`MsacLoRansac`，返回圆心、半径、弧角覆盖与内点下标。
- 点线二维对齐：`pointLineToTransform2D`（输出 `effective_rank` 与 `condition_number`，支持 Huber IRLS 稳健配准）、`segmentsToRigidTransform2D`（有向线段约束唯一旋转半周）、`vectorAngleToRigid`。

### 4. Metrology 测量组与仿射变换 (`Metrology.hpp` / `ImageTransform.hpp`)

- `MetrologyModel`：通过 `addLineMeasure` / `addCircleMeasure` 布置卡尺组（优先使用 `num_measures > 0`，否则按 `measure_distance` 计算），支持 `align(ref_to_cur)` 对齐跟随与 `adaptive_refine_pass` 二次重对齐；结果的 `score` 定义为实际参与拟合卡尺数除以计划卡尺数。
- `warpAffineImage`：按参考-当前变换执行图像重采样，支持自适应输出画布尺寸调整正向平移。

### 5. 多尺度模板匹配 (`ShapeModel.hpp` / `NccModel.hpp`)

- **`ShapeModel`**：提取多尺度定向轮廓，在角度与尺度空间搜索并支持二次插值与 IRLS 最小二乘（`LeastSquares`..`LeastSquaresVeryHigh`）亚像素精化，支持 `UsePolarity` / `IgnoreGlobalPolarity` / `IgnoreLocalPolarity` / `IgnoreColorPolarity`（Di Zenzo 多通道结构张量），返回刚体与相似对齐变换及序列化接口。
- **`NccModel`**：构建带掩膜的多尺度灰度相关金字塔，支持 `QuadraticInterpolation` 与 `InverseCompositionalGN` 连续精化，支持 `IgnoreGlobalPolarity`（`|ZNCC|`）与二进制序列化/反序列化。

## 最小使用示例

```cpp
#include <inferrt/vision/Vision.hpp>

irt::vision::ShapeModelCreateParams create_p;
auto model = irt::vision::ShapeModel::create(template_img, {}, create_p);
const auto bytes = model.serialize();

auto loaded = irt::vision::ShapeModel::deserialize(bytes);
irt::vision::ShapeModelFindParams find_p;
find_p.min_score = 0.7;
const auto hits = loaded.find(search_img, find_p);
```
