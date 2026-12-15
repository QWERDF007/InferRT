(reference-public-contracts)=
# 公共契约、消费者与入口决策

本文档汇集 InferRT 公共安装合同、下游消费者测试矩阵、入口迁移决策以及静态质量门禁边界。公共接口的最终权威以安装树 `include/inferrt/<component>/` 与 `cmake/InferRTConfig.cmake.in` 为准。

## 安装导出合同

- **CMake 包发现入口**：`lib/cmake/InferRT/InferRTConfig.cmake`（由 `cmake/InferRTConfig.cmake.in` 与 `cmake/ConfigCMakePackage.cmake` 按启用开关生成各组件 `InferRT_<component>Targets.cmake`）。
- **默认无组件行为**：`find_package(InferRT CONFIG REQUIRED)` 不指定 `COMPONENTS` 时只导入零第三方依赖的 `InferRT::core`。
- **按需请求组件**：如 `find_package(InferRT CONFIG REQUIRED COMPONENTS vision)` 仅发现 OpenCV 而不要求 CUDA；`features` 可独立使用而不拉入 Faiss；仅 `search` 组件私有链接 Faiss（安装消费者无需定义 `Faiss` 目标）。
- **Python 绑定**：`inferrt_model_py` 与 `inferrt_ops_py` 作为 CMake MODULE 目标安装到 `bin/`，不属于 `find_package` 组件或独立 wheel。
- **可选图后端**：ONNX Runtime 与 OpenVINO 为可选构建能力，实际启用后才按 `tools/dependencies.json` 纳入运行库部署集合。

## 消费者与发布门禁矩阵

| 验证维度 | 仓库入口 | 验证内容 |
| --- | --- | --- |
| 默认 `core` 下游消费 | `tests/packaging/consumer` | 仅请求 `InferRT::core` 时的配置、编译与运行。 |
| 独立组件依赖闭合 | `tests/packaging/component_consumer` | 逐个组件验证 `COMPONENTS <name>` 头文件与依赖闭包。 |
| 安装树移动重定位 | `tests/packaging/verify_relocation.cmake` | 校验安装 `.cmake` 无源码/构建路径与私有依赖泄漏，整目录移动后重编译并隔离 `PATH` 运行。 |
| PE 导入表闭包 | `tests/tools/test_dll_dependency_closure.py` | 以 `INFERRT_PE_BIN_DIR` 检查安装包 `bin/` 内 DLL 依赖闭合与 CPU 组件零 GPU 污染。 |
| 静态质量门禁 | `tools/quality_gates.py` | 检查公共头无 `NvInfer`/`priv`/ISA 头泄漏、CMake 无硬编码路径/`copy`、CUDA 分配使用 RAII、安装 `.cmake` 无路径泄漏。 |
| 测试报告门禁 | `tools/validate_test_report.py` | 解析 JUnit XML，强制校验执行数、零失败、必测用例与 `--allow-skip-regex` 允许列表。 |
| 离线文档门禁 | `tools/build_docs.py --check-only` | 校验离线 HTML 链接/锚点/资源，并逐文件核对安装包 `include/inferrt/` 公共头 SHA-256。 |

## 分代发布与故障恢复

开启测试并构建 TensorRT 或检索组件后，运行 `ctest --test-dir build/full -C Release -R inferrt_test_generation_recovery --output-on-failure`。
`tests/packaging/generation_recovery.cmake` 让写进程在封存后、切换 `CURRENT` 前退出。新进程先读旧版，再提交新版，并确认旧读者仍可读。测试使用小文件覆盖 Faiss、DINO、引擎和可移植图共用的发布协议，载荷内容由各组件单独校验。

Linux 上可在允许非特权用户命名空间的环境中额外验证磁盘写满。按实际构建目录替换下列路径。

```bash
cmake --build build/full --target inferrt_generation_probe
bash tests/packaging/check_disk_full.sh build/full/bin/inferrt_generation_probe
```

脚本在私有挂载空间内创建 1 MiB 的 tmpfs。挂载失败即停止。每种格式分别检查两种情况。元数据写失败后，即使腾出空间也不能直接发布该候选。载荷写满后进程退出，下次写入须先回收无主候选，再完成提交。这些检查不覆盖物理断电。

### Linux 提交持久性

首次建库或准备构建缓存时，SDK 从已有目录开始逐级创建缺失的目录，每新增一级就同步它的父目录。同步失败会中止本次目录准备，并尝试撤销本次新建的空目录。已存在的上级目录由调用方负责持久化。Linux 恢复测试在两条路径上分别向三级父目录连续注入两次 `fsync` 错误，再解除故障验证首次提交。

测试还分别向重命名涉及的两个目录注入一次 `fsync` 错误。指针已经切换时，新版本仍可见，清理延迟到后续成功提交。此时不能保证重启后一定看到新版本。

在允许 loop 挂载的隔离 Linux 测试机上，可额外运行 ext4 日志回放。以下命令由 root 执行，最后一个参数替换为能运行探针的普通账户。

```bash
bash tests/packaging/check_ext4_recovery.sh build/full/bin/inferrt_generation_probe testuser
```

脚本只挂载自己创建的 32 MiB 临时镜像，在正常卸载前复制底层镜像，重新挂载副本触发日志回放。它以 Faiss 布局的小文件验证共享协议，每次恢复都须能再次提交并通过 `e2fsck`。

| 中断时点 | 恢复后允许读到的版本 |
| --- | --- |
| 从空目录开始，首次提交成功后 | 新版，含新建的三级目录 |
| 更新已有库，封存后、重命名前 | 旧版 |
| 重命名后、目录同步前 | 完整旧版或完整新版 |
| 正常发布返回后 | 新版 |

复制时内核仍可能写回数据。实验不模拟所有写入重排、设备缓存失效或硬件断电。

## 公共入口迁移决策表

| 入口 | 合同判定 | 决策与现状 |
| --- | --- | --- |
| `InferenceEngine(EngineConfig, PipelinePlan)` / `create(...)` | 唯一 Engine 构造入口 | Pipeline 必须由调用方在 C++ 显式编译；单参数 legacy 入口已删除，测试专用 legacy pipeline 仅保留在 `src/engine/priv/EngineTestHooks.hpp`。 |
| `DinoRegionSearch` | 区域检索会话和静态兼容入口 | 重新编译调用方，旧索引另目录重建。重复查询复用会话，`releaseRuntime` 保留为空操作。见 {doc}`../guides/dino_region_search`。 |
| `describePatchTokens` | 无需创建运行时的注册模型描述 | 模型构造与描述复用同一静态规格 `patchTokenSpec()`，供 DINO 索引合同提前派生与校验。 |
| `RoiFeatureEncoder` / `RoiSearch` / `RoiCluster` | 已移除 `LegacyRoiAlign` / `RoiFeatureMode` / 逐图 PCA | 统一采用 `CropMaskedMean` 语义特征；底层通用 `ops::RoIAlign` 与 `cvcuda::RoIAlign` 保持独立不变（显式 `xyxy` 坐标）。 |
| `RoiPatchLibrary` | 显存驻留 CLS+Patch ROI 库 | 原生支持直接传入 `.engine` 或 `.wts`/`.safetensors`/`.pt`/`.pth`（方形引擎按 `RoiPatchConfig` 分代缓存），并新增 `cv::Rect2f` 重载。 |
| 模型族别名 | 权重与模型选择合同 | 保留经真实模型门禁覆盖的 156 个注册键；SAM3 原生 TensorRT 主干返回 `ERROR_NOT_IMPLEMENTED`。 |
| 工业视觉几何与模板 | `inferrt/vision/Vision.hpp` / `vision.hpp` | 标量及 AVX2/AVX512 SIMD 选择由内部实现负责，不导出 ISA 头文件；`CircleMeasurement` / `LinearMeasurement` 公开逐卡尺失败分项计数。 |
| `InferRT::task` 编排边界 | `<inferrt/task/{FeatureStream,Task,TaskStream}.hpp>` | 将 `FeatureStream`（原 `<inferrt/engine/FeatureStream.hpp>`）、`Task` 与 `TaskStream` 收拢到顶层 `InferRT::task`；保留 `irt::engine::openStream` / `TaskStream` 等命名空间别名以保障迁移期编译兼容。 |
| 统一图库与坐标契约 | `ImageGallery` / `RoiGallery` / `RegionGallery` | C++ 与 Python 统一提供 `ImageGallery`、`RoiGallery` 与 `RegionGallery`；高层 Vision/Model/Features/Search API 统一半开 `(x, y, w, h)`，底层 `ops::nms`/`ops::RoIAlign` 与 `cvcuda::NMS`/`cvcuda::RoIAlign` 保留 `xyxy`。 |

## 0.4.0 重构迁移与回滚契约

本轮重构在保持 **CMake 语义版本号 `0.4.0` 不变** 且保留旧版底层类（`ShapeModel`、`NccModel`、`MetrologyModel`、`RoiSearch`、`ImageSearch` 与 `cvcuda::IOperator` 包装）的前提下落地分层解耦与性能优化：

1. **迁移路径（0.4.0 兼容窗口）**：
   - 使用特征流与组合任务的 C++ 调用方请迁移至 `#include <inferrt/task/FeatureStream.hpp>` / `<inferrt/task/Task.hpp>` / `<inferrt/task/TaskStream.hpp>` 并改用 `find_package(InferRT CONFIG REQUIRED COMPONENTS task)` 链接 `InferRT::task`；原有 `irt::engine::openStream`、`irt::engine::FeatureOutput` 与 `irt::engine::TaskStream` 类型别名在兼容窗口内继续有效。
   - Python 调用 `NMS` 热路径可迁移至有状态 `irt.NMS()` 并通过 `workspace_stats()` 校验稳态零分配；`Model.infer()` 内部复用设备暂存缓冲，无需改动调用签名。
   - 公共 `cvcuda` 头文件已隔离完整 `<opencv2/opencv.hpp>`（仅包含 `<opencv2/core/types.hpp>` 及按需 `<opencv2/imgproc.hpp>`），下游若依赖旧头文件间接传递 `cv::imread`/`cv::Mat` 全部声明，请显式包含 `<opencv2/core/mat.hpp>` 或 `<opencv2/imgcodecs.hpp>`。
2. **延后的破坏性 M5 变更（待 1.0.0 统一执行）**：
   - 将 `CMakeLists.txt` 版本由 `0.4.0` 升级至 `1.0.0`；
   - 在下游消费者完成迁移后评估并清理旧版底层类（`ShapeModel` / `NccModel` / `MetrologyModel` / `RoiSearch` / `ImageSearch` / 旧 `cvcuda::IOperator` 兼容壳）。
3. **安全回滚流程**：
   - **索引与资产隔离**：新图库与新索引目录始终写入独立目录或新分代路径，保留 `0.4.0` 重构前已有 `ImageSearch` / `RoiSearch` / `DinoRegionSearch` 索引根目录及 `.engine` 文件原状，不原地覆盖旧格式文件。
   - **SDK 前缀共存**：新安装树与预存 `build/sdk-*` 目录分目录部署；如需回退，直接将下游 `InferRT_DIR` 与 `PATH` 指回旧 SDK 前缀并复原对应旧索引目录即可，无需重编码历史数据。

```{warning}
删除或重命名任何公共入口前，必须同步更新本决策表、`tests/packaging` 消费者、对应真实资源测试与安装重定位门禁；主仓内部无调用者不能单独作为删除依据。
```
