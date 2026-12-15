(component-vision)=
# vision 工业视觉

`InferRT::vision` 提供纯 CPU 高精度工业视觉算法（仅依赖 `core` 与 OpenCV），涵盖亚像素卡尺、稳健几何拟合、二维刚体/相似/仿射对齐、多卡尺测量模型、仿射图像重采样以及多尺度轮廓/灰度相关模板匹配。内部按运行时 CPU 特性自动调度标量、AVX2 与 AVX512（F+BW）内核，不导出任何 ISA 私有头文件。

<!-- AUTO_COMPONENT_SPEC -->

`irt::Inspection::explain()` 按量具添加顺序展示 CPU 定位方式、判定范围、采样通道、边缘阈值和指定的卡尺数量或间距。双线测距分别展示两条线的配置，宽度量具区分亮带和暗带。单件记录和离线重放见 [Python 组件手册](python.md)。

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

两种拟合都先校验全部输入坐标，再按 `clipping_end_points` 从两端各去掉指定数量的点，最后按 `max_num_points` 均匀取样。默认值 `-1` 保留全部可用点。限制点数时，迭代和残差统计只使用入选点，`inlier_indices` 仍指向原数组。直线端点是原输入首尾点到拟合直线的投影。圆弧方向按入选内点的输入顺序计算。

有效点不足或全部重合时返回空结果。未知算法、负迭代次数、非正或非有限的裁剪因子，以及负值或 NaN 的距离阈值、圆拟合 RMS 上限或闭合距离会抛出参数异常。`computeAngularCoverageDeg` 要求有限角度。

### 4. Metrology 测量组与仿射变换 (`Metrology.hpp` / `ImageTransform.hpp`)

- `MetrologyModel`：通过 `addLineMeasure` / `addCircleMeasure` 布置卡尺组（优先使用 `num_measures > 0`，否则按 `measure_distance` 计算），支持 `align(ref_to_cur)` 对齐跟随与 `adaptive_refine_pass` 二次重对齐；结果的 `score` 定义为实际参与拟合卡尺数除以计划卡尺数。
- `warpAffineImage`：按参考-当前变换执行图像重采样，支持自适应输出画布尺寸调整正向平移。

### 5. 多尺度模板匹配 (`ShapeModel.hpp` / `NccModel.hpp`)

高层 `ShapeMatcher` 对大模板在已训练的金字塔中选择轮廓比较层。每下采样一次，有效区域最小外接矩形的短边仍须至少保留 32 像素。原本较小的模板使用原始分辨率。直接搜索和 `prepare` 复用同一选择逻辑，中心与变换始终映射回原图像素坐标。粗层可减弱局部纹理的影响，也可能让相似结构获得更高的分数。升级时应复核旧模板的阈值。

需要严格比较原始像素细节时，可在学习时设 `num_levels=1`，或在 C++ 中使用 `ShapeModel::find` 指定 `min_level=1`，后者仍可从粗层生成候选。验证见 `tests/vision/TestNativeVision.cpp` 与 `tests/python/test_native_vision.py`。

- **`ShapeModel`**：提取多尺度定向轮廓，在角度与尺度空间搜索并支持二次插值与 IRLS 最小二乘（`LeastSquares`..`LeastSquaresVeryHigh`）亚像素精化，支持 `UsePolarity` / `IgnoreGlobalPolarity` / `IgnoreLocalPolarity` / `IgnoreColorPolarity`（Di Zenzo 多通道结构张量），返回刚体与相似对齐变换及序列化接口。
- **`NccModel`**：构建带掩膜的多尺度灰度相关金字塔，支持 `QuadraticInterpolation` 与 `InverseCompositionalGN` 连续精化，支持 `IgnoreGlobalPolarity`（`|ZNCC|`）与二进制序列化/反序列化。

## 同一帧上多次查找

同一个模板需要在一帧上比较多组条件时，`ShapeMatcher` 和 `NccMatcher` 都可以先准备一次搜索数据。

```cpp
auto matcher = irt::ShapeMatcher::learn(image, roi, {.angle_extent_rad = 0});
auto scene = matcher.prepare(image);
auto best = scene.find({.min_score = .8, .top_k = 1});
auto others = scene.find({.min_score = .65, .top_k = 5, .exclude = roi});
```

`scene` 保留模板和本帧的金字塔特征，返回后即可改写或释放输入。每次查找独立执行候选搜索和位姿精化，可并发使用不同的选项和掩膜。最后一个副本释放时回收特征。按各层像素数之和估算，Shape 的梯度与幅值占每像素 12 字节，NCC 的灰度及平方值占 8 字节，另需搜索临时空间。每帧只查一次时直接用 `matcher.find(image)`。

## 组合定位和测量

同一帧上有多个量具时，将它们放在一个 `Inspection` 中。一次 `run` 或 `runEach` 内，测量阶段按需提取亮度、首通道或红通道，同通道的量具和实例共享转换结果。距离量具的两条线可以使用不同通道。`MetrologyModel::apply` 也按本次调用复用通道。灰度输入直接借用，彩色输入每种用到的通道约占宽 × 高字节，调用结束即释放。下一次调用重新读取像素。

各量具仍按自己的几何、极性、阈值和搜索范围采样与选边。非法通道编号会报参数错误。低层 `sampleIntensityProfile` 即使显式放大采样预算，也要求轴向和横向样本数分别能用 `int` 表示。

使用 `<inferrt/vision.hpp>` 访问以下入口。图像仍由 OpenCV 持有。匹配位姿将模板局部像素中心映射到输入图，角度为顺时针弧度。量具仅接受有限的刚体变换。

```cpp
irt::InspectionResult inspect(const cv::Mat &sample, const cv::Mat &image)
{
    irt::Inspection task(irt::NccMatcher::learn(sample, {}, {.angle_extent_rad = 0}), .9);
    irt::vision::MetrologyObjectParams options;
    options.num_measures = 48;
    options.measure_length2 = 2;
    options.transition = irt::vision::MetrologyTransition::Positive;
    options.select = irt::vision::EdgeSelect::First;
    irt::CircleGauge bore({85, 70}, 23, options, 0, 2 * CV_PI, std::pair{17., 25.});
    task.add("bore", bore, {22.5, 23.5});
    return task.run(image);
}
```

- `CircleGauge::measure` 返回独立的 `CircleMeasurement`。先检查 `valid()`，再从 `value->circle` 读取圆。无读数时检查 `reason`，并通过 `sample_count`、`observable_count`、`inlier_count` 与逐卡尺失败分项计数（`out_of_bounds_count` 越界、`low_contrast_count` 低对比度、`subpixel_failed_count` 亚像素定位失败）定位失配原因。传入起止角可测圆弧。指定半径区间后，采样余量依据高斯核与亚像素算法确定，在选边前过滤区间外的候选。诊断模式提供原图中的采样矩形和候选点。
- `LineGauge` 以有向基准线的右法线为正，返回拟合线段中点相对于基准的偏移。`DistanceGauge` 测第一条拟合线段的中点到第二条拟合直线的垂距。`WidthGauge` 沿基准线放置卡尺，取仅有一对有效边的各处宽度中位数，默认测亮带。三者均返回 `LinearMeasurement`（含上述逐卡尺失败计数）。
- `run` 返回单工件结果，`runEach` 逐目标执行。通过 `std::get<irt::CircleMeasurement>(result["bore"])` 读取圆测量，未定位时测量表为空。观测结果不借用输入图像。
- 低层 `MetrologyModel` 的对齐、设定尺寸与执行失败都会清空旧读数。预建 `CaliperHandle` 支持省略参数，显式提供参数时步长必须与网格一致。边对只接受 All、First、Last。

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
