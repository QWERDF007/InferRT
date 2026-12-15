(component-cvcuda)=
# cvcuda CUDA 算子

`InferRT::cvcuda` 提供 GPU 设备侧图像预处理与目标检测/特征后处理算子，所有设备内存、流绑定与核函数分派均封装在私有 `.cu`/`.cpp` 实现之后，公共头仅引入最小化 `<opencv2/core/types.hpp>`（及 `OpResize` 枚举所需的 `<opencv2/imgproc.hpp>`），绝不泄漏完整 `<opencv2/opencv.hpp>` 或私有实现类型。底层张量算子 `cvcuda::NMS` / `cvcuda::nms` 与 `cvcuda::RoIAlign` / `cvcuda::roiAlign` 显式遵循行主序 `xyxy` 坐标契约（高层视觉与检索接口使用半开 `(x, y, w, h)`）。

<!-- AUTO_COMPONENT_SPEC -->

## 算子与类型实例化约束

每个算子同时提供 **move-only C++ 包装类**（继承 `IOperator`，析构自动释放，可调用 `operator()`）与 **自由函数入口**（通过 `ProtectCall` 将异常转为 `IRTStatus` 并写入 TLS）：

| 算子 | 公共头 | 支持像素/元素类型 | 关键约束与注意事项 |
| --- | --- | --- | --- |
| `Resize` / `resize` | `OpResize.hpp` / `OpResize.h` | `uint8_t`、`float` | 假定输入输出均为打包步长 `width * CH`；`moved-from` 实例返回 `IRT_ERROR_NOT_IMPLEMENTED`。 |
| `CvtColor` / `cvtColor` | `OpCvtColor.hpp` / `OpCvtColor.h` | `uint8_t`、`float` | 输入输出均为设备指针；按 OpenCV 颜色码分派。 |
| `Normalize` / `normalize` | `OpNormalize.hpp` / `OpNormalize.h` | HWC `uint8_t` -> NCHW `float` | 支持 1/3/4 通道；保持原通道顺序；`stddev` 含 0 或非有限值报错；7 参数重载默认 `scale = 1/255`。 |
| `LetterBox` / `letterBox` | `OpLetterBox.hpp` / `OpLetterBox.h` | HWC `uint8_t` -> NCHW `float` | 与 `core::PreprocessSpec` 共用 `resolvePreprocessGeometry()`；支持 `source_stride_bytes`（传 0 取打包步长）及 `pad_after_normalize`。 |
| `Integral` / `integral` | `OpIntegral.hpp` / `OpIntegral.h` | `(uint8_t, uint32_t)`、`(float, float)` | 仅支持 1 或 3 通道；输出尺寸为 `(H + 1) x (W + 1)` 带零边界；禁止 `width == INT_MAX`。 |
| `AdaptiveThreshold` / `adaptiveThreshold` | `OpAdaptiveThreshold.hpp` / `OpAdaptiveThreshold.h` | 仅 `uint8_t` | 支持 1 或 3 通道、奇数 `block_size > 1`；高斯模式需预分配设备权重。 |
| `NMS` / `nms` | `OpNMS.hpp` / `OpNMS.h` | 设备端 `float` boxes/scores -> `int64_t` keep | **重要**：自由函数 `nms` 每次构造临时实例不复用显存；持有同一 `NMS` 对象可复用 RAII 工作区（可通过 `workspaceStats()` 观测分配次数）。 |
| `RoIAlign` / `roiAlign` | `OpRoIAlign.hpp` / `OpRoIAlign.h` | 设备端 NCHW `float` | `d_rois` 每项 5 个 `float`（`batch_idx, x1, y1, x2, y2`）；构造时固定输出尺寸/缩放/采样率/对齐模式；`num_rois=0` 允许输入为空指针。 |

```{tip}
**NMS 零分配稳态实践**：在高频检测后处理热路径中，请长期持有同一个 `irt::cvcuda::NMS` 实例并在相同设备与流上调用，切换流前会同步旧流；不要在每帧热循环中直接调用自由函数 `irt::cvcuda::nms()`，以免反复分配释放 GPU 工作区。
```
