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

## 公共入口迁移决策表

| 入口 | 合同判定 | 决策与现状 |
| --- | --- | --- |
| `InferenceEngine(EngineConfig, PipelinePlan)` / `create(...)` | 唯一 Engine 构造入口 | Pipeline 必须由调用方在 C++ 显式编译；单参数 legacy 入口已删除，测试专用 legacy pipeline 仅保留在 `src/engine/priv/EngineTestHooks.hpp`。 |
| `DinoRegionSearch` 五静态入口 | 区域检索公共门面 | 摘要仅从 `index.json` 读取；采用 9 组模块化配置与 `int64_t image_id`；`scan_backend` 仅显式支持 `Cpu`/`Cuda`（不静默回退）；硬参数变更触发重建，动态调优无需重建。 |
| `describePatchTokens` | 无需创建运行时的注册模型描述 | 模型构造与描述复用同一静态规格 `patchTokenSpec()`，供 DINO 索引合同提前派生与校验。 |
| `RoiFeatureEncoder` / `RoiSearch` / `RoiCluster` | 已移除 `LegacyRoiAlign` / `RoiFeatureMode` / 逐图 PCA | 统一采用 `CropMaskedMean` 语义特征；底层通用 `ops::RoIAlign` 与 `cvcuda::RoIAlign` 保持独立不变。 |
| `RoiPatchLibrary` | 显存驻留 CLS+Patch ROI 库 | 原生支持直接传入 `.engine` 或 `.wts`/`.safetensors`/`.pt`/`.pth`（按 `RoiPatchConfig` 自动构建并缓存独立命名 `.roi_patch_*.engine`）。 |
| 模型族别名 | 权重与模型选择合同 | 保留经真实模型门禁覆盖的 156 个注册键；SAM3 原生 TensorRT 主干返回 `ERROR_NOT_IMPLEMENTED`。 |
| 工业视觉几何与模板 | `inferrt/vision/Vision.hpp` | 标量及 AVX2/AVX512 SIMD 选择由内部实现负责，不导出 ISA 头文件。 |

```{warning}
删除或重命名任何公共入口前，必须同步更新本决策表、`tests/packaging` 消费者、对应真实资源测试与安装重定位门禁；主仓内部无调用者不能单独作为删除依据。
```
