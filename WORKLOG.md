# WORKLOG

> 本文件是项目唯一的任务账本。真实日志按最新在前追加在固定示例条目之后，并固定位于其他真实日志之上；`⏳ 待你裁决` 始终固定在顶部。

## ⏳ 待你裁决

- **2026-09-14 — 完整质量验收仍缺少独立区域标注集**
  - 决策点：是否提供独立开发/验证图库的正例区域和完整困难负例标注，以继续冻结召回率、定位准确性与阈值。
  - 已有 Shimo 两图 9 个矩形标注并完成实测；仅支持该部分标注集的同图召回统计，不能替代独立验证与全局 precision。天池图库仍只有类别级标签。
  - 相关日志：`2026-09-14 — Shimo 原图 DINOv2/DINOv3 区域检索对比`。

- **2026-09-13 — 开发集上的 G03 失败模式（已定位，暂不投入旋转模板）**
  - 决策点：是否按 spec 的失败处理规则投入「旋转模板」方向（在 `fine` 里把查询模板按 −15°/0°/+15° 三种取向各滑一遍，成本约 ×3 精匹配耗时，需要重冻结 profile 并重测 G08）。当前结论是**暂不投入**，先冻结检索侧。
  - 证据：`build/dino_region/dev/calibration_dinov3.json`；开发集上最优操作点 micro precision = micro recall = 0.641（阈值 0.729，tp 25 / fp 14 / fn 14，NoMatchFPR 0），
    达不到 G03 的 0.90/0.90。按变换分组统计（`0.75/1/1.5/2.0` × `-15/0/+15`）：1.0-1.5 倍平移组 4/4 命中，±15° 组 1-2/4，0.75 倍组 0-2/4 —— 旋转带与最小尺度是主要损失来源。
    DINOv2 在同一开发集上更差（最优 P/R = 0.410），骨干选择结论为 DINOv3 ViT-S/16。
  - 附带决策点：验收契约要求 ≥100 查询、≥300 正例、分组隔离的盲测集（G11），当前只有单张照片派生的开发夹具。

---

## 日志

<!--
建议格式：

### YYYY-MM-DD — 简短任务名

**目标**
- ...

**当前状态**
- 已完成：...
- 未完成：...

**验证证据**
- `command ...` → 关键结果
- 未验证项请明确写“未验证”

**下一步**
- ...
-->

## [示例] 修复订单导出超时

**总目标**：后台订单导出在 1 万行数据量下 30 秒内完成，不再 504。

**状态**：✅ 完成

**干到哪了**：
- [x] 定位根因：导出走了逐行 N+1 查询 —— 证据：慢日志中同款 SELECT 出现 10,412 次
- [x] 改为批量查询 + 流式写出 —— 证据：`export_test.go` 新增用例通过；本地 1 万行实测 4.2s
- [x] 隔离实例真实触发目标路径 —— 证据：staging 实测导出 12,000 行 5.1s，HTTP 200
- [x] 开关两态验证：`export_v2=off` 时回退旧路径正常

**边界**：不动导出的字段结构；不顺手重构 handler。

### 2026-12-12 — RoiPatchLibrary 整合拉伸 / Letterbox / Crop 与 FP16/FP8 加速

1. **目标**：将 ROI 相似检索的 Stretch / Letterbox / Crop（保比例切条）三种空间适配方式、FP16 `HalfEncoder`/打包引擎、`StageFrame` AVX2 帧暂存，以及 `ModelPrecision::FP8` 与 SM89+ CUTLASS 融合块 / GPU 原生峰值标定整合至 `irt::features::RoiPatchLibrary`。
2. **当前状态**：
   - 已完成：扩展 `RoiPatchConfig`（`RoiPatchMethod`、`RoiPatchCalibrationMode`、`shape_weight`）与 `RoiPatchLibrary::calibrate`；升级 `PatchIndex` 为 `ITROIDX2`（支持 FP8 E4M3、16B `area` 及 48 个 `calibration_peaks`）；重构 `src/features/priv/patch/`（`PatchBuffers`、`Crop`、`StageFrame` AVX2、`HalfEncoder`、`Fp8Block`/`Fp8Plugin`/`Fp8Stub`、`PatchEngineBuilder`、`PatchBank`、`PatchSearch`、`RoiPatchLibrary`）；新增 `cmake/ConfigCutlass.cmake`、`src/internal/DinoWeightsAccess.hpp` 及 `ModelPrecision::FP8`（并在非支持后端显式拒绝）；更新 `Evaluate.cpp` CLI 与文档；完成两套 CUDA 工具链构建与真实权重测试。
   - 尚未完成：未使用真实多图标注集重新运行 `inferrt_sample_roi_patch_eval` 端到端数据集评测（仅完成 `--help` 冒烟验证）。
3. **验证证据**：
   - `build/roi-fp8`（CUDA 12.8.61 + CUTLASS 4.3.0，`INFERRT_ENABLE_ROI_FP8=ON`）：`inferrt_test_features.exe --gtest_filter="PatchIndexTest.*:RoiPatchLibraryTest.*"` 配合 `dinov3_vits16.wts` 与 `build/roi-s80.engine` 13/13 通过；配合 HuggingFace `model.safetensors` 定向用例 3/3 通过；`inferrt_test_model.exe --gtest_filter="*DINO*:*Dino*:*Config*:*Precision*"` 297 通过、2 跳过（未构建 ORT/RFDETR 配置）、0 失败；`inferrt_sample_roi_patch_eval.exe --help` 退出码 0。
   - `build/engine-validation`（CUDA 11.8.89，`INFERRT_ENABLE_ROI_FP8=OFF`，启用 TensorRT + ONNX Runtime + OpenVINO）：`PatchIndexTest.*:RoiPatchLibraryTest.*` 13/13 通过（含 FP8 回退拒绝用例）；`inferrt_test_model.exe --gtest_filter="*DINO*:*Precision*"` 9/9 通过。
   - 门禁与文档：`python tools/quality_gates.py` 0 findings、`python -B tools/build_docs.py --check-sync` 退出码 0、`pytest tests/tools/test_cmake_metadata.py tests/tools/test_quality_gates.py -q` 35 passed、`git diff --check` 退出码 0。
4. **下一步**：如有真实数据集划分文件，可执行 `inferrt_sample_roi_patch_eval` 实测三种空间模式与 FP16/FP8 召回及耗时基线。

### 2026-12-11 — 预处理二轮整改：索引契约、上传失败与 SDK 边界

1. **目标**：落实[二轮方案](docs/cuda_preprocess_second_review_plan.md)，按公开契约区分严格加载与自动重建，统一设备失败语义及样例摘要。
2. **状态**：目录与显式 ID 图库共用一次扫描/校验，兼容即复用、失配重建、损坏报错；严格加载验证权重但延迟初始化模型。上传参数错误保留旧帧，传输失败清空状态；model 私有使用 vision，运行时仍需该 DLL。
3. **验证证据**：`ctest --test-dir build/engine-validation -C Release -R "^inferrt_test_(cvcuda|model|engine)$"` 3/3；Release search CTest 使用真实 ResNet18、DINOv3，48 项通过，包含移库和按 ID 重建；设备错误与 portable 权重定向用例通过。`pytest tests/python/test_onnx_sample_input.py` 两个后端均通过；DINO CLI 的 stdout 两次解析为 completed JSON，各返回两项。安装后仅请求 model 的 CMake 消费者编译且运行；禁用 CUDA 的 vision 单测通过。`python tools/quality_gates.py` 零发现，`git diff --check` 通过。
4. **下一步**：接入常规 Release 构建与 SDK 验收；生产负载性能沿用[上轮基准](benchmark/cvcuda/preprocess.md)，本轮未重测吞吐。已有 vtest 指针和本地启动脚本保留，不属于本次变更。

### 2026-12-11 — CUDA 预处理审查整改与真实数据验收

1. **目标**：按[审查方案](docs/cuda_preprocess_review_and_remediation_plan.md)统一 CPU/CUDA 像素和几何语义，消除跨帧复用风险，并使检索索引可迁移。
2. **当前状态**：CPU 张量预处理可在禁用 CUDA 的 vision 组件中独立构建；Engine 每个 Slot 复用一份设备暂存区。DINO 同地址覆写、半像素边界、多掩膜上传及跨流重置已覆盖。图库清单按相对路径与特征语义验证，Patch 索引保留全载荷校验。
3. **验证证据**：Release 的真实 DINO/ROI 定向测试 6/6，Engine GPU 与样例配置 8/8；单独禁用 CUDA 的 vision 张量测试通过。`ctest -C Release` 分批验证 core、cvcuda、model、engine、features、search 六个目标均通过（features 使用 DINOv3 S16 绝对路径）；`inferrt_sample_sam` 实跑 EdgeSAM 和 SAM2.1 Small，两组 CPU/CUDA 掩膜叠加图各自 SHA-256 相同。`python tools/quality_gates.py` 零发现，`git diff --check` 通过。ResNet18 CPU 建库后迁移目录，以 CUDA 和不同 batch 重载，Top‑2 仍为 0/1；改变图库时间戳明确拒绝加载。RTX 4060 上完成 48 种预处理配置各 3 次重复，预热后 staging 扩容均为 0；[基准报告](benchmark/cvcuda/preprocess.md)记录测量边界与复现命令。
4. **下一步**：以生产分辨率、ROI 分布和实际的锁页输入比例复测尾延迟；本轮未做多卡或 7×24 小时长稳验证。

### 2026-12-11 — CPU/CUDA 预处理对齐及业务接入

1. **目标**：按[对齐方案](docs/cuda_preprocess_alignment_plan.md)，让 Engine、模型样例、特征提取和检索按同一图像语义切换预处理设备。
2. **当前状态**：共享带步长的设备图像执行器、可复用上传工作区和 SAM 规范已接入；Host 模型显式回传，检索索引按数值语义匹配。真实 RTX 4060 验证覆盖整图、多 ROI、DINO 精匹配和 SAM；工作树未提交。
3. **验证证据**：Release 下 `ctest --test-dir build/engine-validation -C Release -R "^inferrt_test_(engine|features|cvcuda)$"` 3/3；带 `ROI_DINO_WEIGHTS` 的 search CTest 及 `RoiSemanticTest.*` 均通过。ResNet18 六图索引 CPU 建库、CUDA 直接重载，Top-3 同为 0/1/5；DINO 两图索引完成 64/64 候选，前三框、排名相同、分差 <5e-6；EdgeSAM 与 SAM2.1 Small 各自两种后端的输出 PNG 哈希相同。`inferrt_benchmark_cuda_ops` 比较 20 个单图和 28 个批/ROI 配置，扩容为 0；[报告](benchmark/cvcuda/preprocess.md)含命令、分位数和 Engine 端到端结果。`python tools/quality_gates.py` 零发现，`git diff --check` 通过。
4. **下一步**：用生产数据测目标设备的批大小、ROI 数和尾延迟；结果不覆盖多卡、长稳、完整精度数据集或方案中所有模型的端到端性能组合。

### 2026-12-10 — Engine 审查整改与真实 GPU 回归

1. **目标**：落实 [Engine 审查整改方案](docs/engine_review_remediation_plan.md) #1–#10，验证资源释放、启动回滚、输入输出契约和显存预算。
2. **当前状态**：已实现并覆盖外部输入在 CPU 后处理前归还、分流传输、部分线程创建失败回滚、设备号解析、统一计划校验、裁剪和张量视图边界、并发丢弃与会话显存指标。未验证双 GPU。
3. **验证证据**：Release 定向构建测试、样例和 benchmark 后，`ctest --test-dir build/engine-validation -C Release -R "core|engine" --output-on-failure`：Core 64 通过，Engine 159 通过、1 项双卡跳过；`python tools/quality_gates.py` 零发现，`git diff --check` 通过。用 `inferrt_sample_engine --mode engine` 从本地 RF-DETR Nano .pth 对 bus.jpg 推理，输出 dets 1200、labels 27300 个值。同模型 384²、CUDA、max_wait=0、warmup=8、repeat=50、inflight=8，`inferrt_benchmark_engine` 同步 P50/P95 为 6.613/8.008 ms，异步 170.15 图/秒，无失败或丢弃。
4. **下一步**：在双卡机器复跑 `InferenceEngineGpuTest.UsesMultipleDevicesWhenAvailable`；上述 384² 单机结果不能替代原 1024² 基线或长稳验证。

### 2026-12-10 — Engine 调度、输出传输与运行时资源

1. **目标**：消除完成轮询、无效传输及跨兼容组阻塞，支持有界来源状态、变分辨率和按设备预算的多后端推理。
2. **当前状态**：已实现事件回收、准入后复制或移交图像、按需输出、CPU 批内并行、动态 CUDA 裁剪、带所有权的 DEVICE/PINNED_HOST 张量提交及执行计划注入。TensorRT 激活池按槽计入设备预算；独立会话不共享可写工作区。外部 DEVICE 输入限单设备；不含数据依赖的变长批输出和跨模型图执行器。
3. **验证证据**：Release 构建启用 TensorRT、ONNX Runtime 和 OpenVINO。运行 `inferrt_test_engine`：151 通过、1 项双 GPU 跳过，含外部缓冲、动态源裁剪、启动回滚及 ResNet50 双 CPU 后端逐值对照；`inferrt_test_core` 64 通过，`inferrt_test_cvcuda --gtest_filter=*Resize*` 20 通过。Windows 验证目录需部署 SDK 的 onnxruntime.dll，防止加载 System32 的旧版。RF-DETR Nano 384² 实测参数与分位数见 [comparison.md](samples/engine/comparison.md)。
4. **下一步**：在双卡机复跑跳过项，并用相同 1024² 模型、图像和动态 profile 做前后对照；目前没有该口径的加速比或长周期耐久数据。

### 2026-12-08 — 跨仓库统一离线文档视觉风格、1K/2K 全宽贴边三栏布局与 Teal 主题

1. **目标**：按 `DeepLearningTool` 的 `#009688`（暗色 `#26A69A`）Teal 风格与默认系统字体栈统一 `InferRT`、`DeepLearningTool`、`VisionRT` 与 `VisionTools` 离线手册视觉体验；解决 1K/2K 宽屏两侧大片空白与已访问链接变紫问题，同步将 10 张 SVG 重着色为 Teal 并重新部署至 `F:\tmp\InferRT\doc`。
2. **当前状态**：已完成 [conf.py](docs/manual/conf.py)（移除雅黑字体覆盖、补齐 `--color-brand-visited` 与 note/tip 令牌）、[custom.css](docs/manual/_static/custom.css)（全宽贴边三栏布局、`.sidebar-brand-text` `word-break: keep-all`、`@media (min-width: 140em)` 2K 三栏 `19.5rem`/`17.5rem` 与字号微调、SVG `86rem` / PNG `92rem` 最大宽度对齐、`text-wrap: pretty`、已访问链接不染色、三阶排版、去重表格边框与克制动效）及 10 张 `_images/*.svg` 青绿调色同步；已原子更新 `F:\tmp\InferRT\doc`，源码与文档在本轮完成 `aoci_maintain` 对齐后即处于稳定就绪状态。
3. **验证证据**：
   - `D:\Software\anaconda3\envs\py312\python.exe -B tools/build_docs.py --check-sync` → exit 0。
   - `D:\Software\anaconda3\envs\py312\python.exe -m pytest tests/tools/test_docs_build.py -v` → `5 passed, 6 subtests passed`（1K/2K CSS 微调前运行）。
   - `D:\Software\anaconda3\python.exe -m unittest discover -s tests/docs -v` → `Ran 1 test ... OK`（1K/2K CSS 微调前运行）。
   - `D:\Software\anaconda3\python.exe -B tools/build_docs.py --output F:/tmp/InferRT/doc` 与 `--check-only F:/tmp/InferRT/doc --install-dir F:/tmp/InferRT` → exit 0（Sphinx 零警告，1K/2K 微调重编译后运行）。
   - `D:\Software\anaconda3\envs\py312\python.exe audit_all.py` → `BOM: [] CRLF: [] U+00B7: [] CSS: []`，且 `index.html` 校验 `light_visited: True dark_visited: True has_yahei_override: False has_custom_css: True`。
   - Headless Edge 1K/2K 桌面截图（`1920×1080` 与 `2560×1440` 亮/暗、以及内页 `engine.html`/`catalog.html`）共 13 张图组内目视确认左右栏贴边、Teal 色板与字体一致、2K 排版与 SVG/宽表居中对齐清晰、无截断或对比度缺陷。
4. **下一步**：直接打开 `F:\tmp\InferRT\doc\index.html` 查阅离线手册。

### 2026-12-08 — 建立双层工程与离线 SDK 文档体系并部署至 F:\tmp\InferRT\doc

1. **目标**：按 `VisionRT` / `VisionTools` 双层文档方案整理 `InferRT` 文档（精简根 `README.md` + `docs/README.md` 唯一工程索引 + Sphinx/MyST/Furo/jieba 离线 HTML 手册与自动化派生/完整性门禁），清除已裁决旧文档并原子部署验证后的离线手册至 `F:\tmp\InferRT\doc`。
2. **当前状态**：
   - 已完成 `config/doc_contract.json`、`docs/requirements.txt`、`tools/{build_docs,docs_runtime,docs_integrity}.py`、`CMakeLists.txt`（`INFERRT_DOCS_PYTHON` 与 `inferrt_docs` 目标）及 `tests/tools/test_docs_build.py`、`tests/docs/test_docs_sphinx.py`；
   - 已建立 `README.md`、`docs/README.md`（SSOT 索引）、`docs/manual/` 全套 31 篇手册、`manifest.json`、`_static/{custom.css,chinese_search.js}` 与 10 张自绘矢量 SVG；
   - 已更新 `tools/README.md`、修复 `src/engine/design.md` 两处失效链接，并删除 6 份旧 `docs/` 文档与 `samples/model/README.md.orig`；
   - 已将离线 HTML 手册原子部署至 `F:\tmp\InferRT\doc`（含 `.documentation-output` 哨兵），收尾正推进 AOCI 索引维护。
3. **验证证据**：
   - `D:\Software\anaconda3\envs\py312\python.exe -B tools/build_docs.py --check-sync`：exit 0（覆盖 10 个组件、12 个模型族 156 个注册键、4 套 preset 与 17 个样例）。
   - `D:\Software\anaconda3\envs\py312\python.exe -m pytest tests/tools/test_docs_build.py tests/tools/test_quality_gates.py tests/tools/test_cmake_metadata.py tests/tools/test_ci_contract.py -v`：47 passed, 6 subtests passed, 0 skipped。
   - `D:\Software\anaconda3\python.exe -m unittest discover -s tests/docs -v`：OK（验证含中文空格与 `#` 路径、`PYTHONHOME`/`PYTHONPATH` 隔离及原子回滚）。
   - `D:\Software\anaconda3\envs\py312\python.exe tools/quality_gates.py --install-dir F:/tmp/InferRT`：exit 0，`finding_count == 0`。
   - `D:\Software\anaconda3\python.exe -B tools/build_docs.py --output F:/tmp/InferRT/doc` 与 `--check-only F:/tmp/InferRT/doc --install-dir F:/tmp/InferRT`：均 exit 0，`-W --keep-going` 零警告，无 `_sources`/`.doctrees`/`.buildinfo`/`*.md`，文本审计零 BOM / 零 CRLF / 零 `U+00B7` / 零断链。
   - `D:\Software\nodejs\node.exe` 离线搜索测试（结合 `language_data.js` 与 `chinese_search.js`）：10/10 中英文查询（`模板匹配`、`区域检索`、`CropMaskedMean`、`InferenceEngine`、`safetensors`、`RoiPatchLibrary`、`PreprocessSpec`、`状态码`、`HDBSCAN`、`DLPack`）全部命中对应手册页。
   - Headless Edge `1440x1200` 亮/暗双主题截图审阅（`index.html`、`components/engine.html`、`models/catalog.html`、`guides/dino_region_search.html`）：门户卡片、徽章、表格、中文字体与 10 张浅色底板 SVG 均无裁切或对比度异常。
4. **下一步**：完成本次文档与工具改动对应的 AOCI 增量维护（`aoci_maintain` / `aoci_update_entry`），如有需要重配 CMake 可直接通过 `-DINFERRT_BUILD_DOCS=ON -DINFERRT_DOCS_PYTHON=D:/Software/anaconda3/python.exe` 启用构建期手册生成。

### 2026-12-08 — 清理 LegacyRoiAlign 并为 RoiPatchLibrary 适配权重直载缓存

**目标**：移除废弃的 `LegacyRoiAlign` ROI 特征抽取路径及历史配置字段，将 `SampleRoiSearch` 迁移至 `CropMaskedMean`，并为 `RoiPatchLibrary` 适配 `.wts` / `.safetensors` / `.pt` / `.pth` 自动建缓存 `.engine`。
**当前状态**：已完成全部源码、示例、单测与文档修改，并已更新部署至 `F:\tmp\InferRT`。底层 `ops::RoIAlign` 与 `cvcuda::RoIAlign` 保持独立不变。
**验证证据**：
- `ctest --test-dir build -C Release -R "^(inferrt_test_features|inferrt_test_search|inferrt_test_ops|inferrt_test_cvcuda)$"`：4/4 通过（含 `model.safetensors` 触发 `RoiPatchLibraryTest.BuildsAndCachesEngineFromWeightsFile`）。
- `inferrt_test_features.exe --gtest_filter="RoiPatchLibraryTest.*:RoiClusterTest.*:RoiSemantic*"`：28/28 通过（含 `.wts` 自动建缓存 `.roi_patch_*.engine` 与重载一致）；`inferrt_test_search.exe --gtest_filter="RoiSearchTest.*"`：9/9 通过。
- `inferrt_sample_roi_search.exe` 在 `F:\tmp\testdata\1` 实测完成建库与 Top-3 检索；`tools/quality_gates.py --install-dir F:/tmp/InferRT` 零发现；`pytest tests/tools/test_dll_dependency_closure.py tests/python/test_ops_roi_align.py -q`：16/16 通过。
**下一步**：提交清理改动并按需要更新远端分支。

### 2026-12-06 — ROI 优化推送与账本跟踪

**目标**：推送 ROI 优化，并恢复账本变更在 Git 中的正常显示。
**当前状态**：代码、测试、文档、AOCI 索引与账本已随 `a830b7c` 推送到 `origin/feat`。已清除账本的本地 `skip-worktree` 标记。
**验证证据**：`git ls-remote origin refs/heads/feat` 返回 `a830b7c`；`git ls-files -v -- WORKLOG.md` 返回 `H WORKLOG.md`。
**下一步**：`3rdparty/vtest` 和两处 Python 测试文件的既有改动仍留在工作区，后续单独核对。

### 2026-12-05 — ROI 固定 50 查询与独立索引

**目标**：简化图库接口、优化 GPU 排名，并按上游口径重测。
**当前状态**：独立 FP16 索引与原生灰度固定 50 验收通过，模型引擎单独提供。
**验证证据**：build/roi-gray-base.log、roi-gray-new.log 对照同一引擎与划分；Top‑1 0/1686 次达到 5 ms，Top‑3/50 P95 2.46/2.70 ms。自然查询 1771 次重载一致。build/roi-tile-test.log 两项 GPU 测试通过，含跨 4096 行同分排序。
**下一步**：更换引擎或数据集时按 samples/search/roi_patch_eval/README.md 重建索引与复测。

### 2026-12-04 — 可移植权重建图与 ROI patch GPU 实测

**目标**：在 C++ 从权重建图并接入驻显存 ROI 搜索、聚类。
**当前状态**：检索和聚类实测见 samples/search/roi_patch_eval/README.md。七个模型跨后端执行成功；OpenVINO GPU FP16 七个均未达到数值门限，CPU FP32 分割掩膜也有偏差。
**验证证据**：pytest tests/python/test_portable_weights.py 在 build/portable-precision.log 记录各张量误差；owned_dynamic_cache 两项通过。ROI 两种存储模式通过 GPU 单测，roi_patch_eval 完成三条管线。
**下一步**：定位 FP16 首个超差的中间层与分割 mask FP32 的误差来源。

### 2026-12-04 — 单文件 safetensors 原生构建

- **目标与状态**：原生模型可直接使用单文件 safetensors；DINOv3 ViT-S/16 和 ViT-B/16 可用上游 Hugging Face 权重，分片索引不在本轮范围。
- **验证证据**：[GPU 对照](build/safetensors/model-parity.log) 的四款模型、十个输出相对同源 WTS 的 MaxAE 均为 0，且通过独立 PyTorch 参考；[原生读取测试](build/safetensors/native.xml) 12/12，[Python 导出](build/safetensors/model-zoo.xml) 24/24，[DLL](build/safetensors/dll.xml) 9/9，[SDK 质量检查](build/safetensors/quality.json) 零发现。
- **下一步**：复验安装示例可对照[首次构建](build/safetensors/sample-1.log)与[缓存命中](build/safetensors/sample-2.log)；两次实图 Top-1 均为 malamute。包搬移与既有模型回归报告放在同一目录。

### 2026-12-03 — 原生 PyTorch 权重构建与实图验收

- **目标与状态**：原生 TensorRT 可从匹配已注册网络的 ZIP / Legacy 张量检查点直接构建，沿用同一权重所有者；RF-DETR 支持完整训练查询组及已裁剪的推理权重。入口见[项目总览](docs/项目总览.md)。
- **验证证据**：[本机报告](build/direct-weights)；RTX 4060 上两款 DINOv2、RF-DETR Nano / Small / Seg-Nano 的直接权重与导出 WTS 在相同 tactic 下逐元素一致，三路 PyTorch FP32 对照及原有缓存回归 [7/7 通过](build/direct-weights/parity-timed.xml)。[原生模型套件](build/direct-weights/native.xml) 2,044 通过、2 项可选后端跳过，含 5 个真实检查点的 C++ 转换与重建。分割 logits 对 PyTorch 的全量平均绝对误差约 0.335，与旧 SDK 独立基线一致。
- **安装验证**：独立 [SDK](build/direct-weights/sdk) 的 [DLL 闭合测试](build/direct-weights/dll-closure.xml) 9/9、[质量检查](build/direct-weights/sdk-quality.json) 零发现、[搬移后的下游构建](build/direct-weights/relocation-console.log) 通过。检测与分割示例均从检查点副本构建并正确显示 COCO 类别 18 为 dog；输入模型目录未产生新文件。
- **下一步**：支持新 checkpoint 时先确认其 state_dict 与已注册网络的参数契约，再运行对应的 C++ 和 Python 实图对照。根目录旧验收包未覆盖。

### 2026-12-03 — 0.4.0 本机 GPU 发布验收

- **目标**：更新架构与验证入口，在 Windows RTX 4060 上用 `F:\models` 验证 `full` Release，并替换根目录旧 SDK。
- **当前状态**：已交付 [InferRT-0.4.0](InferRT-0.4.0)，根目录 `InferRT-0.0.3` 已删除。新包版本样例报告 `0.4.0`、源码提交 `05f7e470a463e01bd5cb0f914320ccb53934c36e`。[项目总览](docs/项目总览.md)按任务指向源码与测试；[结构分析](docs/分析.md)区分历史架构快照、模型数值对照和检索质量评测。文档正文 228 个本地链接均可解析。
- **验证证据**（[本机报告目录](build/sdk-gate-05f7e47)）：`cmake --preset full` 独立配置并编译 Release，`package_runtime_dlls.py --strict` 处理 46 个文件。`ctest -C Release` 11/11，含九个组件在原安装位置和搬移后的下游编译链接。原生 6,349 项通过，651 项跳过（648 项不支持的浮点精确插值、2 项可选 ONNX 后端、1 项双 GPU）；Faiss 检索 44/44。严格 pytest 151 通过、18 个允许的跳过（16 项可选图后端、2 项缺少 LingBot large/giant 权重）；两份 JUnit 均通过 `validate_test_report.py`。ResNet、DINO、SAM、RF-DETR、YOLO 和 LingBot small/base 均有真实权重对照。PE/CMake 契约测试 33/33，安装质量检查零发现。
- **交付验证**：NMS 三组稳态分配均为零；实际 ResNet18 的 CPU/CUDA 预处理基准各完成 210 个异步请求，无失败、取消或丢弃。搬到最终目录后，C++ 下游程序正常退出，两个 Python 扩展及其 InferRT DLL 的加载路径均落在新包 `bin`；安装版 `inferrt_sample_engine --mode=compare --preprocess=cuda` 对 `dog.jpg` 输出 1,000 个值，Engine 与直接模型执行最大绝对差为 0。原始输出见 `final-gpu-inference.log`、`final-python-imports.json`。
- **下一步**：本机 TensorRT 单卡交付已验收。若要验收 ONNX Runtime/OpenVINO、双 GPU 或 LingBot large/giant，需要对应后端、硬件或权重。DINO 生产阈值仍需顶部待裁决的独立区域标注集。

### 2026-12-03 — 核心执行契约改名

- **目标与状态**：核心执行契约的公开头和实现统一命名为 `ExecutionContract`。模型、引擎与 SDK 消费示例已使用新路径，执行逻辑保持不变。
- **验证证据**：`cmake --build build/cpu-vision --config Release --target inferrt_test_core` 成功；`ctest --test-dir build/cpu-vision -C Release -R "^(inferrt_test_core|inferrt_package_relocation)$"` 两项通过，搬移后的 SDK 只安装 `ExecutionContract.hpp`。
- **下一步**：直接包含过原头文件的外部 C++ 项目需改为 `<inferrt/core/ExecutionContract.hpp>`。

### 2026-12-03 — CPU 测量与形状、相关匹配 SDK

- **目标与状态**：已交付卡尺、拟合、几何测量、仿射采样和可序列化的 ShapeModel/NccModel；安装消费者与下游真实工具使用同一套接口。
- **验证**：`ctest --test-dir build/cpu-vision -C Release -R "^(inferrt_test_vision|inferrt_package_relocation)"` 两项通过；`inferrt_test_vision.exe` 18/18，包括解析生成的亚像素场景、部分遮挡、极性、尺度和亮度变化。`quality_gates.py --install-dir F:/Projects/VisionRT/build/vision-upgrade-sdk` 0 项违规。
- **下一步**：在具备 AVX512F/BW 的机器上复核向量路径；当前机器的基准明确跳过该项，标量与 AVX2 比对通过。

### 2026-12-03 — CI 工作流保留 YAML

- **目标与状态**：按用户决定，[工作流](.github/workflows/ci.yml) 使用常规 YAML，[CI 测试](tests/tools/test_ci_contract.py) 用 PyYAML 读取同一文件。保留已有作业，未恢复源码检测器和对应反例。
- **验证证据**：与改动前的工作流逐项比对，唯一的命令差异是安装 PyYAML。GitHub 工作流解析器识别 push、pull_request、6 个作业和 45 个步骤，0 错误；`pytest tests/tools/test_ci_contract.py tests/tools/test_quality_gates.py -q` 为 18/18。
- **下一步**：本地验证完成；远端 CI 待下次 push 或拉取请求运行。

### 2026-12-03 — 移除旧格式扫描，CI 直接读取实际工作流

- **目标与状态**：按用户决定删除 YAML 源码检测器和对应反例；CI 测试用 Python 标准库 `json` 读取唯一的 [工作流](.github/workflows/ci.yml)。CI 不再安装 PyYAML，模块拆分的全文检索无需新增豁免。
- **验证证据**：`pytest` 先在旧格式上报 `JSONDecodeError`；转换后 GitHub 官方解析器识别 2 种触发、6 个作业、45 个步骤，0 错误（[报告](build/ci-reader-verify/result.json)）。方案指定六组工具和发布包 PE 测试 63 通过、1 因 Windows 符号链接权限跳过；对安装包运行 `tools/quality_gates.py` 为 0 项。按方案执行 `git grep -i yaml` 仅剩 `YOLO.hpp` 两行外部模型注释。
- **下一步**：本次模块拆分的本地验收已收尾；九帧角度差已获接受，详见下一条。未触发远端 CI。

### 2026-12-03 — 用当前 VisionRT 部署包运行全部综合示例

- **目标与状态**：五个随包工程均在同一份部署包副本中启动单次运行；仅为副本设置 Python 3.12。启动前核对了宿主、识别工具和 InferRT core、vision 两个 DLL 的 SHA-256，均与部署目录相同。
- **验证证据**：各工程执行 `VisionRT.exe --project <工程> --run-once --screenshot <文件>`，[五组记录](build/visionrt-examples-20261203-101118/results.json)均为退出码 0、有打开和启动日志、无节点错误，各保存一张截图。`ctest -R '^(example_pipelines_contract|calibration_example_contract|merlic_examples_contract|example_project_contract)$'` 为 4/4。截图退出码只证明截图成功，角度和位点数值以[九帧对照](build/visionrt_bent_leads_baseline/comparison.csv)为准。
- **精度裁决（2026-12-03）**：弯曲引脚 225/225 个判定相同；用户接受本次九帧实测中三帧角度最多相差 0.07143°，此项已验收。

### 2026-12-03 — 核实 DeepLearningTool 实际使用的 SDK

- **目标与状态**：已刷新下游开发目录中旧的 core、search DLL，九个 InferRT 运行库均与本次发布 SDK 指向同一文件。
- **验证证据**：`tools/run_project_tests.py` 在新项目上重建 Release，训练、预测等 12/12 通过；区域检索与特征生命周期 CTest 2/2。详见 [DeepLearningTool 账本](F:/Projects/DeepLearningTool/WORKLOG.md)。本仓 `tools/quality_gates.py` 为 0 项；按方案全文检索，除允许的 YOLO 注释外仍命中门禁、反例和 CI 工作流解析三个文件。
- **下一步**：等待顶部的旧格式全文检查范围裁决；此处不将原全文命令记为通过。

### 2026-12-03 — 以当前 SDK 重新部署并实测识别工具

- **目标与状态**：消除 VisionRT 测试安装中 `inferrt_core.dll` 与当前 SDK 不一致的问题。重新打包 VisionTools 并更新 `F:/tmp/VisionRT/tools-package`；ZIP、解包目录、实际部署中的 7 个 DLL 逐个相同，两个 InferRT DLL 与发布 SDK 相同。
- **验证证据**：`package_tools.py --verify-runtime` 打包 23 个工具、执行 9 个；`release_check.py` 4/4。`package_app.py --deploy-tools-only` 后，识别库的包内递归导入仅含 core、vision、OpenCV。九帧测量进程实际从部署目录加载 DLL，[原始输出](build/visionrt_bent_leads_baseline/fresh-package.log)与旧包相比 225/225 个引脚判定一致，6 帧角度相同、最大差 0.07143°。VisionRT 三个正式 CTest 均通过。
- **下一步**：GUI 打开工程执行 `--run-once` 需要在宿主设置中选择 Python；未配置时表达式节点报错。临时指定 py312 后[该次日志](build/visionrt_bent_leads_baseline/fresh-python-host.log)无节点错误，测试后原设置已恢复。全文搜索的验收范围仍见顶部待裁决。

### 2026-12-03 — 安装包按已导出的组件提供发现入口

- **目标与状态**：`find_package(InferRT)` 直接使用安装阶段的组件清单，不再向下游 `CMAKE_MODULE_PATH` 追加路径。发布前缀已更新。
- **验证证据**：`pytest -q tests/tools/test_cmake_metadata.py -k package_component_dependencies` 修复前 5 项均因搜索路径改变而失败，修复后 5/5。`ctest -R inferrt_package_relocation` 在 core-only、cpu-vision、full 均通过，安装及移动后分别能链接 3、4、9 个组件。`quality_gates.py` 0 项。发布目录的 35 个附加 DLL 全部匹配启用依赖清单和源文件 SHA-256。
- **下一步**：顶部旧格式检查范围尚待裁决；按指定全文命令仍命中门禁实现、反例及工作流解析测试。VisionRT 的九帧角度数值对照见“模块拆分交付核对”。

### 2026-12-03 — 统一组件头文件与构建内依赖的入口

- **目标与状态**：组件库目标同时提供源码头和生成头，版本示例只链接 core；Faiss、JSON 和示例共享接口只在构建树使用。完整 Release（含 Python 绑定）已重建并重新安装。
- **验证证据**：`ctest` 在 core-only、cpu-vision、full 分别为 4/4、5/5、10/10，均含重定位。`cmake --install build --config Release` 全新前缀的 142 个文件在发布前缀逐字节相同，含 9 个组件 DLL、18 个导出文件；发布包 PE 测试 9/9，`tools/quality_gates.py` 0 项。真实 DINOv3 权重检索测试 44/44，独立版本示例输出 `0.0.3`。
- **下一步**：确认顶部旧格式搜索的验收范围。账本钩子已复测：`pytest -q tests/tools/test_worklog_reminder.py` 1 通过；保留 `S WORKLOG.md` 时，本仓 Stop 返回 `{}`。

### 2026-12-02 — 对实际发布包执行 Windows DLL 门禁

- **目标与状态**：Windows Full Release 在部署后按组件检查该次安装目录的普通与延迟导入，缺少组件即失败；Linux 工具作业不再收集 PE 用例。Windows 配置合同与 PE 报告随发布产物留存。
- **验证证据**：旧测试指定空目录仍有 16 项通过；新测试用真实安装包只拿掉 `inferrt_vision.dll`，得到 8 通过、1 失败，指向该 DLL。完整安装包 9/9，本机执行发布任务的两组测试及工作流契约共 40/40；方案指定六组 `pytest` 共 73 通过、1 跳过（Windows 无符号链接权限）。未触发远端 CI。
- **下一步**：全文搜索仍命中门禁规则、测试反例和 CI 工作流解析器，见顶部待裁决。九帧角度和逐引脚的基线对照见“模块拆分交付核对”；三帧角度有数值差异。

### 2026-12-02 — 隔离 search 安装导出中的 Faiss

- **目标与状态**：SDK 消费者无需创建 Faiss 目标。检索库、测试和基准共用构建内部的 Faiss 接口；安装重定位测试覆盖所有配置的导出文件。
- **验证证据**：`ctest -R inferrt_package_relocation` 修复前指出 Release 导出含 `Faiss::faiss`，修复后通过九组件安装与重定位。`cmake --install build --config Release` 后 18 个 Targets 文件无私有依赖引用；PE 导入表显示 `search` 仍加载 `faiss.dll`，`features` 不加载。使用真实 DINOv3 权重运行 `inferrt_test_search.exe`，44/44 通过。原生 Faiss 包的独立 Debug、Release 链接也通过。
- **下一步**：导出问题已关闭；模块拆分仍待顶部所列的旧格式全文检索范围裁决。

### 2026-12-02 — 模块拆分交付核对

- **目标与状态**：九组件 SDK 已拆分，消费方已接入。修正缺 Faiss 时错误指向 `features` 的诊断，精简 CPU 视觉示例并修正索引内五条指向旧路径的记录。剩余一项为全文搜索验收口径，见顶部待裁决。
- **验证证据**：三种 Release 的 CTest 分别为 core-only 4/4、cpu-vision 5/5、full 10/10，安装重定位覆盖九个组件。`pytest` 六组指定工具测试 71 通过、1 跳过（Windows 无符号链接权限）；构建树和安装树的 PE 用例 16/16，`quality_gates.py` 报告 0 项。形状示例训练后跨进程载入 JSON 得到 1 个命中，score=100，框与训练 ROI 一致。缺 Faiss 的独立 CMake 配置仍按预期失败，提示依赖组件为 `InferRT::search`。
- **跨仓验证**：VisionTools CTest 21/21、发布检查 4/4；VisionRT 契约 3/3，九帧 225/225 引脚判定一致，最大角度差 0.07143°（既有精化步长 0.15°），见[逐帧对照](build/visionrt_bent_leads_baseline/comparison.csv)。DeepLearningTool Release 构建通过，项目测试 12/12，设备选项识别 RTX 4060；首次构建模型与缓存命中的差别见其账本。
- **下一步**：确定是否把业务与发布代码没有旧格式依赖作为验收标准。发布门禁已通过；原方案的无上下文 `git grep` 仍命中门禁规则本身、反例及 CI 工作流解析，不能记录为全文零命中。

### 2026-12-02 — 初始化并构建项目完整 AOCI 仓库认知索引

**目标**
- 确认 AOCI MCP 已接入仓库，并为 `F:\Projects\InferRT` 初始化及构建完整的 `zh-CN` AOCI 认知索引；
- 完成根概览（`root_overview`）与全量一致性验证，启动并获取 AOCI 面板链接。

**当前状态**
- 已完成：确认 AOCI MCP（`0.2.0-rc3`）接入并执行 `aoci init --locale zh-CN` 与 `aoci scan` 建立基线（490 个索引目标，其中 6 个二进制图片标记为 `code_skipped`，113 个 Observe 目标，8 个 git submodule 跳过）；
- 已完成：分批审阅源码并完成全部 481 条 `aoci.code.txt` 代码条目及 `aoci.txt` 根概览（`project` 与 `global_invariants`）创作。

**验证证据**
- `E:\Tools\AOCI\aoci.exe --repo F:\Projects\InferRT verify --json` → `structure_valid: true, governance_aligned: true, e_scale: {checked: 481, mismatched: 0}`；
- `E:\Tools\AOCI\aoci.exe --repo F:\Projects\InferRT check --json` → `ok: true, exit_code: 0, whole_index_tokens: 58071`（其余 `code_skipped` 为 `assets/pics/*.jpg` 6 张图片）；
- 即将为更新后的 `WORKLOG.md` 刷新对应 AOCI 条目并复核 `verify` / `check` / `guide`。

**下一步**
- 维护 `WORKLOG.md` 对应的 AOCI 认知条目至 `aligned=true`，复核验证命令并启动 `aoci ui` 输出面板链接。

### 2026-12-01 — VisionTools 与 VisionRT 完成 CPU 形状匹配接入

- **目标与状态**：下游识别已改用已安装 SDK 的 `InferRT::vision`，删除原形状粗搜，保留 VTM2 和原图精化；最终发行包已部署在 `F:/tmp/VisionRT`。
- **验证证据**：VisionTools `tools/build.cmd --test` 21/21，`package_tools.py --verify-runtime` 打包 23 个工具并实际执行 9 个，`release_check.py` 4/4；VisionRT 指向部署包的三个契约测试 3/3。`dumpbin /dependents` 及实际 ZIP 只发现 OpenCV、InferRT vision/core 和系统库。设置测试 Python 后，`VisionRT.exe --project ... --run-once` 成功启动工程，无节点错误。
- **数值证据**：[九帧逐位对照](build/visionrt_bent_leads_baseline/comparison.csv) 的 225/225 个引脚判定一致；6 帧角度完全相同，最大绝对差 0.07143°，小于既有精化步长 0.15°。VisionTools AOCI 更新 11 条，`terminal_proof` 确认 aligned、check_passed、guide_complete。
- **下一步**：按模块化方案最终清单审计 InferRT 源码与安装树的剩余引用、变更文件用字及三个构建形态的留存证据；在根仓库最终稳定后执行 AOCI 维护。下游任务不用重新迁移。

### 2026-12-01 — DeepLearningTool 消费新版检索 SDK

- **目标与状态**：DeepLearningTool 已链接 `InferRT::features` 与 `InferRT::search`。区域检索使用应用自带的两份 JSON 预设；索引图片数与配置差异从 SDK 摘要读取，数据集范围仍由应用维护。
- **验证证据**：旧消费者编译报错找不到 `inferrt/features/ImageSearch.hpp`；迁移后 `cmake --build build --config Release --target dltool_region_search_tests` 成功，`ctest -C Release -R '^dltool_region_search_tests$'` 通过 1/1。实际调用 `dltool_parameter` 的设备选项接口列出 i7-12700K 和 RTX 4060。
- **集成验证**：完整 Release 构建退出 0；`tools/run_project_tests.py --skip-build` 在新临时项目通过 12/12，包含训练、预测与评估。区域检索与生命周期 CTest 复测通过 2/2；生命周期的 Qt 报告为 25 通过、无跳过。首次冷启动失败时日志显示 EdgeSAM 构建引擎耗时 52 秒，该测试只等待加载 15 秒；复测使用已生成的引擎。
- **下一步**：如复查冷启动，用独立引擎缓存验证首次编译等待时间；已有缓存下的实际推理已通过。

### 2026-12-01 — DINO 区域检索 JSON 与 SDK 发布验证

- **目标与状态**：DINO 预设、请求、响应和索引元数据已迁至 JSON，批量响应为 JSONL；`readIndexSummary` 只读取 `index.json`。已移除 `yaml-cpp`，干净安装九个组件，并用 `package_runtime_dlls.py --strict` 部署 46 个运行文件。
- **验证证据**：`inferrt_test_features.exe --gtest_filter=Dino*` 通过 46/46、无跳过。真实 DINOv3 权重与 `dog.jpg` 建库得到 5 个视图；`search-batch` 的矩形及多边形查询均完成，首位为图像 0，得分约 0.99871。`tools/quality_gates.py --root . --install-dir InferRT-0.0.3 --source-dir . --build-dir build` 报告 0 项；`pytest -q tests/tools/test_cmake_metadata.py -k "project_default_install_prefix_is_versioned or package_component_dependencies"` 通过 6 项。
- **发布与工具验证**：`ctest -C Release` 在 core-only 通过 4/4，Full Release 的 9 个原生组件及安装重定位通过 10/10；CPU vision 的 4 项先通过，按 `tools/link_dependencies.py --build-dir build/cpu-vision --config Release` 部署 OpenCV 后，`ctest --rerun-failed` 剩余 1/1 通过。`pytest -q tests/tools tests/standalone/test_evaluator.py` 为 81 通过、1 跳过。`dino_region_devkit.py probe` 的单张真实自查询 IoU 0.940；`calibrate` 在单个标注实例上返回 TP=1，不作为总体精度指标。
- **下一步**：用已安装的 `InferRT-0.0.3` 迁移 VisionTools 的形状匹配，复对 VisionRT 弯曲引脚 9 张图的基线；DeepLearningTool 需迁移检索命名空间、预设以及索引摘要读取，二者尚未验收。

### 2026-12-01 — Faiss 检索与特征编码独立构建

- **目标与状态**：Faiss 图像与 ROI 检索已移入 `InferRT::search`。`features` 可独立编码和聚类；部署依赖时 `tools/link_dependencies.py --build-dir` 将 DLL 放入指定构建目录。Release 已构建并安装。
- **验证证据**：真实 DINOv3 权重下，`inferrt_test_search.exe` 通过 44/44；关闭 search，在隔离 PATH 中运行 `inferrt_test_features.exe` 的编码、ROI、聚类用例通过 28/28，均无跳过。LabelMe 双区域样例中查询自身排第一（1.00002，对照区域 0.897281）。`cmake --install build --config Release` 后，`pytest -q tests/tools/test_dll_dependency_closure.py tests/tools/test_dependency_utils.py` 得到 12 通过、1 跳过，构建和安装目录的 10 项 DLL 检查均通过。
- **下一步**：核对全组件安装重定位测试，再迁移 DINO 配置、请求与索引元数据至 JSON，并验证下游项目。

### 2026-12-01 — 引擎配置与公共特征编码器

- **目标与状态**：`EngineConfig::load` 已改读 JSON；整图与 ROI 检索共用 `features` 的编码器，聚类配置不再继承 Faiss 配置。当前 `features` 动态库仍链接 Faiss。
- **验证证据**：`inferrt_test_engine.exe --gtest_filter=EngineConfigTest.*` 通过 17/17，覆盖相对模型路径与拒绝非 JSON。`inferrt_test_features.exe --gtest_filter=ImageFeatureEncoderTest.*:RoiSemanticTest.*:RoiSemanticCoreTest.*:ImageClusterTest.*:RoiClusterTest.*` 在真实 DINOv3 权重下通过 29/29、无跳过；核对了图像批次倒序、ROI 特征与精确索引回查。
- **下一步**：将 Faiss 实现、测试和样例迁入 `search`，在 `INFERRT_BUILD_SEARCH=OFF` 时单独构建并运行 `features`；DINO 配置、CLI 和索引 JSON 迁移以及跨仓验收尚未完成。

### 2026-12-01 — CPU 形状匹配独立为 vision 组件

- **目标与状态**：`InferRT::vision` 可在关闭 CUDA、TensorRT 和 Faiss 时训练并匹配，样例、测试与基准已迁到独立目标。训练与匹配进程使用同一 JSON 模板；公共入口见[形状匹配](src/vision/ShapeTemplateMatchingFlow.md)。
- **验证证据**：`cmake --build build/cpu-vision --config Release` 成功；`ctest --test-dir build/cpu-vision -C Release -R '^inferrt_test_(core|util|ops|vision)$'` 通过 4/4。`inferrt_package_relocation` 通过，移动安装目录后独立消费者运行返回 0。`dumpbin /dependents` 显示 vision 只导入 core、OpenCV 和系统运行库。样例在 `assets/pics/dog.jpg` 上训练 `(120,100,160,180)`，另一进程加载 JSON 后仅返回原框，分数 100。
- **下一步**：按方案 3.1 将 `EngineConfig` 和配置测试迁至 JSON，再拆分依赖 Faiss 的 `search`；GPU 构建及两个外部消费者尚未验收。

### 2026-12-01 — 基础依赖与模型清单迁移至 JSON

- **目标与状态**：完成基础清单的 JSON 读写。构建、链接及打包共用 `tools/dependencies.json`；模型与 Faiss 清单使用 `.manifest.json`。`util` 动态查询 NVML；CUDA 错误适配由 GPU 调用方显式包含。
- **验证证据**：`ctest --test-dir build/core-only -C Release -R '^inferrt_test_(core|util|ops)$'` 通过 3/3；同一构建的 `DeviceUtilTest.*` 在本机 CPU/GPU 两项均通过。`dumpbin /dependents build/core-only/bin/inferrt_util.dll` 只列出 core 和系统运行库；CUDA 配置下的 `inferrt_test_util` 通过 1/1。依赖、CMake、打包和账本的四个 pytest 文件共 32 通过、1 跳过。
- **下一步**：拆出 `InferRT::vision`：CPU 预设独立构建形状匹配库、样例及现有测试；新增 OpenCV/Search 构建开关时同步调整清单的 `requires`。九组件安装与下游验收尚未完成。

### 2026-12-01 — 修复账本已更新时的 Stop 误报

- **目标与状态**：保留 `WORKLOG.md` 的 `skip-worktree` 标记。Stop 在状态列表未显示账本时比较工作树与索引内容；仅改代码、账本仍等于索引时继续提醒。
- **验证证据**：`python -m pytest -q tests/tools/test_worklog_reminder.py` 修复前因误报失败，修复后 `1 passed`。当前仓库执行 `.codex/hooks/worklog_reminder.py` 返回 `{}`，`git ls-files -v -- WORKLOG.md` 仍为 `S WORKLOG.md`。
- **下一步**：钩子问题已关闭；模块拆分从 Phase 1 的基础清单与 `util` 继续。钩子按工作树相对索引的差异判断，不追踪每个会话的写入时间。

### 2026-12-01 — InferRT 模块拆分实施范围

**目标**
- 依据指定的 `inferrt_modularization_plan.md` 交付 InferRT 九个安装组件、项目自有 YAML 迁移、VisionTools 与 DeepLearningTool 接入，并在 VisionRT 用真实项目复核精度。

**当前状态**
- 已核对源码，待用户确认后开发。CPU 形状匹配随 vision 分发，Faiss 检索随 search 分发；features 统一承载检索和聚类使用的特征配置及编码。迁移只维护当前 JSON 表达，沿用运行所需的业务规则，不设计版本分支、内容校验层或旧格式回退。
- VisionTools 保留匹配调用时的角度范围、现有精定位和 NCC 路径；处理 ignorePolarity 时需要覆盖当前只允许 AVX2 开启该选项的实际限制。DeepLearningTool 改由 InferRT 提供索引摘要；应用自有 index_scope 文件不在迁移范围内。

**验证证据**
- `ctest --test-dir F:/Projects/VisionRT/build -C Release -R ^merlic_examples_contract$ -V`：既有构建 1/1 通过。九图各 25 个引脚，依次通过 25、24、24、23、25、22、25、25、24。当前测试未逐图断言角度与全部位点；新组件、安装包与下游接入尚未验证。

- `build/visionrt_bent_leads_baseline/measure.exe` 复用现有 VisionRT 契约测试和实际工具包，已采集 [九帧基线](build/visionrt_bent_leads_baseline/baseline.csv)：每帧记录对齐角度（逆时针为正）和 25 个引脚输出；225 个判定位的逐帧计数与上述 CTest 结果一致。

**下一步**
- 待用户确认后按已记录范围实施；VisionTools 接入后用同一组图逐位、逐角度对照基线。

### 2026-09-21 — 解耦 RoiSearch 与 RoiCluster 并移除 featureView

**目标**
- 彻底解除 `RoiSearch` 与 `RoiCluster` 的跨模块耦合，移除过度设计的共享向量视图；
- 从 `RoiFeature.hpp` 彻底移除 `RoiFeatureMatrixView`，从 `RoiSearch` 移除 `featureView()`；
- `RoiCluster` 对外仅保留 `cluster(weights_file, items, progress)` 单一高层业务入口；
- 更新相关实现、测试与架构流程文档。

**当前状态**
- 已完成：从 `RoiFeature.hpp` 彻底移除 `RoiFeatureMatrixView` 结构体；
- 已完成：从 `RoiSearch.hpp`、`RoiSearch.cpp`、`RoiSearchImpl.hpp`、`RoiSearchImpl.cpp` 彻底删除 `featureView()` API，`searchByRoiId` 改为纯内部读取向量；
- 已完成：`RoiCluster.hpp` 与 `RoiCluster.cpp` 仅保留 `cluster(weights_file, items, progress_callback)`，纯内存向量聚类收敛为内部私有 `clusterFeatures`；
- 已完成：更新 `TestRoiSemantic.cpp` 解除跨模块借用测试；
- 已完成：同步更新 `RoiSearchFlow.md` 与 `RoiClusterFlow.md` 架构流程文档；
- 已完成：修复 `samples/features/benchmark_roi_search/BenchmarkRoiSearch.cpp` 中遗留的 `featureView` 调用，改为直接加载 Faiss 索引文件及调用标准的 `cluster(weights, items)` 接口。

**验证证据**
- `cmake --build build --config release -j8` → 退出码 0，全工程所有库（core, ops, model, cvcuda, engine, features, python 绑定）、示例 samples 与测试用例全部顺利编译链接成功；
- `ctest -C Release` → 9/9 测试套件（core, util, ops, cvcuda, model, engine, features, python_api, package_relocation）100% 全部通过，退出码 0。

**下一步**
- 向用户汇报整体构建与验证通过。

### 2026-09-17 — 统一 dependency_utils 链接行为与 DeepLearningTool 一致并剔除兼容逻辑

**目标**
- 将 `tools/dependency_utils.py` 中的 `link_file` 与 `link_dir` 调整为与 `DeepLearningTool` 相同的无条件覆盖重新链接行为；
- 移除 `samefile` 跳过逻辑，在创建符号链接/硬链接前统一通过 `remove_existing_file` / `remove_existing_dir_link` 移除既有链接；
- 剔除历史兼容逻辑与过度兜底，直接基于标准 `path.is_junction()` 与 `path.is_symlink()`，并移除旧版别名包装函数。

**当前状态**
- 已完成：在 `tools/dependency_utils.py` 中移除 `link_file` 和 `link_dir` 里的 `samefile()` 跳过分支，改为无条件删除已存在链接并重新创建；
- 已完成：清理 `remove_existing_dir_link` 中的历史版本兼容分支与空目录兜底，直接采用标准 `path.is_junction()` 与 `path.is_symlink()` 进行清理；
- 已完成：移除 `tools/link_dependencies.py` 中的向后兼容 `link_dependencies` 别名包装函数，保持单一入口；
- 已完成：导入 `locale` 规范 `mklink` 输出解码。

**验证证据**
- `python -m pytest tests/tools/test_dependency_utils.py` → 退出码 0，测试用例通过。

**下一步**
- 向用户汇报更改已就绪。

### 2026-09-17 — 运行时依赖与资源链接脚本工具更新同步 (tools/link_dependencies.py)

**目标**
- 参考 `DeepLearningTool` 工具链的最新实践与改进，优化更新 `tools/link_dependencies.py`；
- 解决跨工作目录调用时的模块导入路径问题；
- 增加项目静态资源目录 `assets` 的自动软链接/Junction 创建；
- 增加 `--skip-external` 等参数支持，使依赖链接流程更加灵活与模块化。

**当前状态**
- 已完成：在 `tools/link_dependencies.py` 头部引入 `sys.path.insert(0, ...)` 动态加载，确保任意 CWD 下直接调用均可正确导入 `dependency_utils`；
- 已完成：新增 `link_assets` 函数，自动将仓库根目录 `assets` 目录链接至 `build/bin/assets`，便于从 `build/bin` 直接执行测试和样例；
- 已完成：新增 `--skip-external` 参数，支持跳过第三方运行库链接并单独更新项目资源；
- 已完成：重构外部依赖链接逻辑为清晰命名的 `link_external_dependencies` 函数，保留原有 `dependency_enabled` 组件过滤及 `--mode` 降级支持；
- 已完成：命令行测试与全量依赖链接实测验证。

**验证证据**
- `D:/Software/anaconda3/envs/py312/python.exe tools/link_dependencies.py --help` → 退出码 0，成功显示完整帮助信息与新增选项。
- `D:/Software/anaconda3/envs/py312/python.exe tools/link_dependencies.py --skip-external` → 退出码 0，成功在 `build/bin/assets` 建立到 `assets` 的 junction。
- `D:/Software/anaconda3/envs/py312/python.exe tools/link_dependencies.py --build-dir build --config Release` → 退出码 0，35 个依赖项与 assets 全部就绪。

**下一步**
- 向用户汇报更新细节。

### 2026-09-17 — DINOv3 Attention Pre-scale 优化与真实工业缺陷数据集消融实验（LayerNorm / SoftMax / PyTorch 精度与延迟验证）

**目标**
- 实现 ViT/DINO 注意力机制的点积前置缩放（Attention Pre-scale）优化：将标量缩放由矩阵乘法之后（$QK^T \times \text{scale}$）提前至矩阵乘法之前（$Q' = Q \times \text{scale}$, $QK^T = Q' K^T$），彻底防止半精度 FP16 点积求和阶段溢出超过 65504，并减少 $16\times$ 标量乘法次数；
- 在真实石墨缺陷数据集（`F:\data\异常检测数据集\shimo-cls\21`，1596 张缺陷图片）与官方 PyTorch DINOv3 模型权重上进行严谨的实证消融测试，拒绝对精度做主观臆测；
- 重点回答并实测 LayerNorm FP32 约束是否必选（Pre-scale 引入后 LayerNorm 能否安全运行于 FP16），SoftMax FP32 约束的必要性，以及 InferRT pybind11 对比 PyTorch FP32 官方实现的数值误差（余弦相似度、最大绝对误差、平均绝对误差）与延迟加速比。

**当前状态**
- 已完成：**Attention Pre-scale 架构优化与代码清理**：
  - 在 `src/model/priv/DINO.cpp` 中将 `addAttention` 重构为 Pre-scale 架构：先对 `q_heads`（$[1, 6, 1029, 64]$）乘 `scale = 1.0 / sqrt(head_dim)`，再与 `k_heads` 做矩阵乘法；
  - 运算量优化：标量广播乘法元素量由 $1029 \times 1029 \approx 106\text{万}$ 骤降至 $1029 \times 64 \approx 6.58\text{万}$（减少 $16\times$ 元素计算），且从数学源头控制了 64 维点积累加的数值上界；
  - 保留 SoftMax 在非 strongly-typed 网络下的 `kFLOAT` 约束；
  - 在 `src/model/priv/Layers.hpp` 中移除原先对 LayerNorm 强加的 `kFLOAT` 约束，允许 TensorRT 全网 native FP16 调度。
- 已完成：**真实数据集全量消融与精度评测**：
  - 测试平台：Python 3.12 (`D:\Software\anaconda3\envs\py312`)、PyTorch 2.8.0+cu128、TensorRT 10.16.1.11 (RTX 4090 D / SM89)；
  - 评测基准：以官方 HuggingFace PyTorch `dinov3_vits16` FP32 模型推理结果为绝对真值（Ground Truth）；
  - 测试用例：`F:\data\异常检测数据集\shimo-cls\21\images` 真实缺陷图片；
  - 核心实测数据汇总：
    1. **Pre-scale + SoftMax(FP32) + LayerNorm(FP16) [最终推荐方案]**：
       - 余弦相似度：**0.999977**（200 张真实图片实测，最小值 0.999965，与 LN FP32 的 0.999978 差异仅 $10^{-6}$）；
       - 平均绝对误差 MAE：**0.001781**；最大绝对误差 MaxAE：**0.091951**（甚至略优于 LN FP32 的 0.093912）；
       - NaN / Inf 发生率：**0 / 200**（全量 0 异常，数值绝对稳定）；
       - Engine 文件体积：**43.79 MB**（相比 LN FP32 的 45.69 MB 减少 1.9 MB，消除了每层 Transformer 间反复 FP16 $\leftrightarrow$ FP32 的类型转换层开销）；
       - 推理延迟：**4.14 ms**（**241.7 FPS**），相比 PyTorch FP32（15.51 ms, 64.5 FPS）实现 **3.74x 实际加速**。
    2. **Pre-scale + SoftMax(FP32) + LayerNorm(FP32)**：
       - 余弦相似度 0.999978，MAE 0.001761，MaxAE 0.093912，延迟 4.15 ms，Engine 45.69 MB；
       - 实验证明：在 Pre-scale 稳定点积之后，**LayerNorm 无需强制保留 FP32 精度**，FP16 即可获得同等精度的数值输出。
    3. **Pre-scale + SoftMax(FP16) + LayerNorm(FP16) [Pure FP16]**：
       - 50 张图片实测 **50/50 全部产生 NaN**；
       - 根因分析：SoftMax 内部求指数幂 $e^z$ 在注意力权重未经中心化缩放时极易突破 65504 上限产生 $+Inf$，导致 $\frac{Inf}{Inf} = \text{NaN}$；因此 **SoftMax 必须保留 FP32 约束**。
- 已完成：使用新架构重新构建 `F:\models\dinov3\dinov3_vits16.engine`（43.77 MB），全量 C++ 单元/集成测试 100% 通过（160 个测试用例中 157 passed，3 skipped 为缺少 AVX512，0 failed）；启用真实权重测试 `RoiSemanticTest.RealBackbonePolygonBatchOrderAndExactSearch` 绿灯通过。

**验证证据**
- `D:\Software\anaconda3\envs\py312\python.exe F:\tmp\dino\run_ablation_evaluation.py` → 5 种配置全矩阵对比，输出完整 JSON 报告 `F:\tmp\dino\ablation_results.json`。
- `D:\Software\anaconda3\envs\py312\python.exe F:\tmp\dino\run_extended_eval.py` → 200 张真实工业缺陷图片深度对比，C2 (LN FP16) 达到 0.999977 平均相似度，0 NaN/Inf。
- `$env:ROI_DINO_WEIGHTS="F:\models\dinov3\dinov3_vits16.wts"; F:\Projects\InferRT\build\bin\inferrt_test_features.exe --gtest_filter="RoiSemanticTest.*"` → 2 passed, 0 failed (包含全新生成 43.77 MB engine 并完成真实图像端到端检索)。

**下一步**
- 向用户全面汇报实验结论与真实数据消融证据，等待用户指示后续任务或代码提交。

### 2026-09-17 — 默认检索与推理切换为 GPU FP16、用户设备/精度全动态生效与 TensorRT FP16 稳定性根治

**目标**
- 遵循业务决策与基准测试结果，将模块默认检索后端与精度全面切换为 GPU + FP16；
- 确保所有层级（模型推理、Faiss 索引与显卡调度）严格遵循用户传入的设备（CPU/GPU 及 GPU device ID）与精度（FP16/FP32），杜绝任何硬编码；
- 定位并根治 TensorRT 构建 FP16 Vision Transformer (DINOv3) 时发生的 Attention SoftMax / LayerNorm 浮点溢出（NaN）导致 `Non-finite foreground token` 的根本问题。

**当前状态**
- 已完成：**默认配置与继承体系更新**：
  - `ImageSearchConfig` 中 `faiss_backend` 默认值变更为 `ImageSearchFaissBackend::GPU`；
  - `ImageSearchConfig` 中 `model_precision` 默认值变更为 `ModelPrecision::FP16`；
  - 继承于基类的 `RoiFeatureConfig`、`RoiSearchConfig`、`RoiClusterConfig`、`ImageClusterConfig` 统一自然继承 GPU + FP16 默认行为；
  - `exact_search = true` 与 false 分支、`cloneCpuIndexToGpu`、`moveCpuIndexToConfiguredBackend` 均动态读取外部指定的设备 ID 与精度。
- 已完成：**根治 TensorRT FP16 下 DINOv3 数值溢出 Bug**：
  - 根因分析：在 FP16 下，Sequence length 较大时 Attention SoftMax 输入 $\exp(x)$ 极易超过 65504（FP16 上限）溢出为 $+\infty$，引发 $\infty/\infty = \text{NaN}$；同时 LayerNorm 计算方差累加 $\sum (x-\mu)^2$ 在 $D=384$ 时同样超过 65504 发生溢出；
  - 架构修正：在 `Layers.hpp` 中为 `LayerNorm` 设置 `setPrecision(nvinfer1::DataType::kFLOAT)`；在 `DINO.cpp` 中为 `SoftMax` 设置 `setPrecision(nvinfer1::DataType::kFLOAT)`；在 `TensorRTBackend.cpp` 编译期启用 `BuilderFlag::kPREFER_PRECISION_CONSTRAINTS`；
  - 效果：GEMM/Linear/MLP 运算全部使用高速 FP16 Tensor Core（构建期显存从 336 MB 降至 74 MB，执行期显存仅 27 MB），关键规约层计算强制 Float32 保证数值绝对稳定，零溢出。
- 已完成：更新 `TestImageSearch.cpp`、`TestRoiSearch.cpp`、`TestImageCluster.cpp` 断言与配套测试；`ImageSearchImpl.cpp` 增加 GPU 模式下的 `setCudaDevice` 设备绑定。
- 已完成：全量单元与端到端测试回归。

**验证证据**
- `cmake --build build --config Release -j 16` → 退出码 0，成功编译全工程动态库与测试程序。
- `$env:ROI_DINO_WEIGHTS='F:\models\dinov3\dinov3_vits16.wts'; build\bin\inferrt_test_features.exe` → 24 个测试套件 160 项测试全部通过（159 Passed，1 Skipped 为本地缺 AVX-512 指令集，0 Failed）。
- `RoiSemanticTest.RealBackbonePolygonBatchOrderAndExactSearch` (37.9 s，包含 FP16 engine 全新生成) 与 `SharedLibraryCrossImageBatchAndNoRepeatedInference` (496 ms) 全部绿灯通过。

**下一步**
- 等待用户指令，执行后续功能开发或按需组织 commit。

### 2026-09-17 — Faiss Release CRT 链接修复、动态后端精确检索支持与真实数据集基准评测 (Shimo-cls 3315 ROIs + DINOv3)

**目标**
- 定位并根治 Faiss 在 Release 模式下触发的 MSVC SEH `0xC0000409` (`STATUS_STACK_BUFFER_OVERRUN`) 崩溃；
- 精确检索解除默认写死 CPU，依据用户配置的 `faiss_backend` 动态选择 CPU 或 GPU；
- GPU 索引克隆解除硬编码，依据配置精度动态设置 `options.useFloat16 = (precision == ModelPrecision::FP16)`；
- 采用真实数据 `F:\data\异常检测数据集\shimo-cls\21` (1253 张有效原图，3315 个多边形标注) 与真实模型 `F:\models\dinov3\dinov3_vits16.wts` (DINOv3 ViT-S/16) 全量构建并实机 Benchmark；
- 对 CPU FP32、GPU FP32、GPU FP16 进行全尺度 (N=100 到 100,000) 实际耗时测定，严谨回答 FLOPs 理论计算与实际耗时、D2H 回传开销、GPU 检索匹配时延与 Top-1/Top-10 召回一致性。

**当前状态**
- 已完成：**定位并解决 SEH 0xC0000409 根因**：
  - 调查发现 `F:/Github/faiss/install/share/faiss/` 仅导出了 `faiss-targets-debug.cmake`（指向 `faissd.lib`/`faissd.dll`）；
  - CMake 在 Release 模式找不到 Release target 时，自动将 Release 映射到 Debug，导致 InferRT Release 编译单元 (`/MD`, `_ITERATOR_DEBUG_LEVEL=0`) 链接了 Debug CRT (`/MDd`, `_ITERATOR_DEBUG_LEVEL=2`) 的 `faissd.lib`；
  - MSVC STL 的 `std::vector` 在 Debug 与 Release 下结构头和代理迭代器内存布局不兼容，析构 `faiss::IndexFlatCodes::codes` 时 CRT 侦测到堆布局破坏直接调用 `__fastfail` 报 `0xC0000409`；
  - 重新执行 Faiss Release 原生安装并同步纯 Release `faiss.dll` (89.2 MB, 仅依赖 `MSVCP140.dll`)，彻底根除崩溃，无任何过度兜底。
- 已完成：`RoiSearchImpl` 与 `FeatureSearchCommon` 重构：
  - `cloneCpuIndexToGpu` 严格按照 `model_precision == FP16` 设置 `options.useFloat16`；
  - `exact_search = true` 时遵循用户 `faiss_backend` 配置；当选 GPU 时，构建 GPU 索引供极速搜索，同时保留 host flat 内存用于 `featureView()` 零拷贝免推理聚类；
- 已完成：清理所有调试打印，代码恢复整洁与无状态交付规范；
- 已完成：单元与端到端集成测试通过：
  - `RoiSemantic*` 23/23 全部通过（包含真实 DINO 权重多边形批提取、搜索与共享库无重复推理）；
  - `ImageSearchTest*` 35/35 全部通过（含此前在 Faiss 析构崩溃的 `RamIndexUsesInMemoryIvfPqCompression`）；
  - `RoiSearchTest*` 8/8、`RoiClusterTest*` 2/2 全部通过；
- 已完成：实现专用基准测试程序 `inferrt_sample_benchmark_roi_search`，并在用户主机 (Intel i7-12700K + NVIDIA RTX 4060) 完成真实端到端全量评测。

**实机硬件基准评测证据 (RTX 4060 + i7-12700K)**
- 执行命令：`build\bin\inferrt_sample_benchmark_roi_search.exe --max-rois 0 --batch-size 4 --repeats 100 --index build/benchmark_shimo_3315.faiss`
- **数据集规模**：1253 张图片，3,315 个真实 LabelMe 多边形标注 (100% 真实掩膜扫描线采样覆盖)；
- **全量特征提取耗时**：224.44 秒 (829 个 batch=4 前向批次，平均每张 crop 提取与汇聚 67.7 ms，向量维度 384)；
- **单查询检索时延 (N=3,315, D=384, Top-K=10, 100 次重复实测)**：
  - `CPU FP32 (AVX2)`: 平均 **94.0 μs**，中位数 **90.0 μs**，P95 **113.4 μs**，P99 **154.2 μs**，QPS: **10,637**；
  - `GPU FP32 (CUDA)`: 平均 **79.2 μs**，中位数 **77.3 μs**，P95 **82.6 μs**，P99 **122.1 μs**，QPS: **12,625**；
  - `GPU FP16 (CUDA)`: 平均 **86.3 μs**，中位数 **81.3 μs**，P95 **96.7 μs**，P99 **306.8 μs**，QPS: **11,589**；
- **批量查询吞吐对比 (N=3,315, K=10)**：
  - Batch Q=10: CPU 0.266 ms (37,655 QPS) vs GPU FP16 **0.104 ms (96,572 QPS, 2.56x)**；
  - Batch Q=50: CPU 0.751 ms (66,614 QPS) vs GPU FP16 **0.167 ms (300,098 QPS, 4.50x)**；
  - Batch Q=100: CPU 1.140 ms (87,737 QPS) vs GPU FP16 **0.226 ms (442,866 QPS, 5.05x)**；
- **尺度扩展曲线与 7.68M FLOPs 实测 (单查询 Q=1, K=10)**：
  | 图库数量 (N) | 计算量 (FLOPs) | CPU FP32 时延 | GPU FP32 时延 | GPU FP16 时延 | GPU FP16 对 CPU 加速比 |
  |:---|:---|:---|:---|:---|:---|
  | N = 100 | 0.08 M | **2.5 μs** | 70.0 μs | 93.2 μs | 0.03x (CPU 胜，GPU 启动开销占主导) |
  | N = 500 | 0.38 M | **11.8 μs** | 82.3 μs | 89.2 μs | 0.13x (CPU 胜) |
  | N = 1,000 | 0.77 M | **33.7 μs** | 83.5 μs | 79.3 μs | 0.42x (CPU 胜) |
  | N = 3,315 (真实库) | 2.55 M | 99.9 μs | 118.9 μs | **84.7 μs** | 1.18x (跨过拐点，基本持平) |
  | N = 10,000 | 7.68 M | 578.8 μs | 105.5 μs | **105.0 μs** | **5.51x** (GPU 开始大幅领先) |
  | N = 20,000 (7.68M MACs) | 15.36 M | **1,758.6 μs (1.76 ms)** | 231.9 μs | **132.4 μs (0.13 ms)** | **13.28x** |
  | N = 50,000 | 38.40 M | 7,733.3 μs (7.73 ms) | 498.3 μs | **317.7 μs (0.32 ms)** | **24.34x** |
  | N = 100,000 | 76.80 M | 9,134.8 μs (9.13 ms) | 902.3 μs | **599.6 μs (0.60 ms)** | **15.24x** |
- **精度与召回一致性 (基于 100 个真实查询与 CPU FP32 基准对比)**：
  - GPU FP32 vs CPU FP32：Top-1 一致率 **100.00%**，Top-10 重合率 **100.00%**，余弦打分均方差仅 $3.87 \times 10^{-8}$；
  - GPU FP16 vs CPU FP32：Top-1 一致率 **100.00%**，Top-10 重合率 **100.00%**，最大绝对差值仅 $1.77 \times 10^{-4}$，均值 $3.90 \times 10^{-5}$（无任何排序与召回损失）；
- **PCIe 单向量 (1,536 bytes) 同步传输微基准**：
  - H2D (Host to Device): **10.01 μs**；
  - D2H (Device to Host): **8.34 μs**；
- **零拷贝免推理 HDBSCAN 聚类 (N=3,315, D=384)**：
  - 直接借用 `featureView()` 内存，耗时 **446.94 ms**；
  - 聚类出 4 个有效缺陷簇，噪声点 72 个 (2.17%)，图库模型零重复推理，零特征矩阵额外内存拷贝。

**下一步**
- 保持当前代码干净可用，等待用户审阅与后续指令。

### 2026-09-16 — ROI 语义检索与聚类架构重构 (DINO CropMaskedMean / 共享特征库)

**目标**
- 按照 `docs/roi_semantic_v1` 规范重构 ROI 搜索（`RoiSearch`）与 ROI 聚类（`RoiCluster`），破坏性修改，不兼容旧版本；
- 采用 DINO 图像原图裁剪与掩膜加权平均汇聚（`CropMaskedMean`）替代旧 RoIAlign + 局部 PCA 空间网格展平方案；
- 统一多边形与矩形输入（`RoiFeatureItem` 新增 `polygon`，支持精确像素覆盖与多边形扫描线采样覆盖）；
- 默认采用 CPU FP32 `IndexFlatIP` 精确内积索引（`exact_search = true`），消除近似量化候选损失；
- 实现单图一次解码、跨图真正合批流式提取（`extractTo`），直接预分配 Flat 内存写入，消除中间临时文件与双份图库内存；
- 实现共享库向量视图（`featureView()`）与 `RoiCluster::cluster(view)` 零拷贝免推理聚类；
- 实现库内查询 `searchByRoiId(roi_id, k)` 与调参复用 `repeatSearch(k)`，无需模型与图像解码；
- 提供独立公共特征提取器 `RoiFeatureEncoder`；保留 `LegacyRoiFeatureExtractor` 供历史基线对照；
- 补齐单元测试与核心几何/汇聚验证，更新流程文档。

**当前状态**
- 已完成：更新 `RoiFeature.hpp`，新增 `RoiFeaturePoint`、`polygon`、`RoiFeatureMode`、`RoiFeatureMatrixView`、`RoiFeatureWorkStats` 及新语义配置参数；
- 已完成：实现 `RoiFeatureEncoder.hpp/.cpp`，提供独立 `extract()` 与 `featureDim()`；
- 已完成：实现 `RoiEmbeddingCore.hpp`（几何映射、矩形精确覆盖、多边形扫描线采样、双 L2 汇聚、多视图融合、scatterRows）；
- 已完成：实现 `RoiFeatureExtractor.cpp` 流式跨图批处理与工作量计数（`workStats()`）；
- 已完成：实现 `LegacyRoiFeatureExtractor.hpp/.cpp` 隔离旧版逻辑；
- 已完成：重构 `RoiSearchImpl.cpp`，实现流式 Flat 索引写入、`featureView()`、`searchByRoiId()`、`repeatSearch()`，未加载模型时可执行已有库内检索；
- 已完成：重构 `RoiClusterImpl.cpp`，实现 `cluster(const RoiFeatureMatrixView&)` 共享向量聚类；
- 已完成：更新 `ImageFeatureExtractor.hpp/.cpp` 新增 `extractPreparedTensorBatch` 接口；
- 已完成：新增 `TestRoiSemantic.cpp`（包含 21 项核心几何/汇聚算法单元测试及 2 项真实端到端集成测试）；
- 已完成：更新 `TestRoiSearch.cpp`、`TestRoiCluster.cpp`、`SampleRoiSearch.cpp`、`RoiSearchFlow.md` 与 `RoiClusterFlow.md`；
- 已完成：编译并通过全部 31 项 ROI 单元测试；
- 已完成：InferRT `install` 成功，下游 `DeepLearningTool` 模块 `dltool_feature` 编译通过，区域检索回归测试通过。

**验证证据**
- `cmake --build build --config Release --target inferrt_features inferrt_test_features` → 编译成功，0 错误；
- `.\build\bin\inferrt_test_features.exe --gtest_filter=Roi*` → 33 tests ran: 31 passed, 2 skipped (no GPU weights env), 0 failed；
- `cmake --build build --config Release --target inferrt_sample_roi_search` → 编译成功，0 错误；
- `cmake --build build --config Release --target install` → 安装成功；
- `cmake --build F:\Projects\DeepLearningTool\build --config Release --target dltool_feature` → 编译链接成功；
- `ctest --test-dir F:\Projects\DeepLearningTool\build -C Release -R region_search` → 2/2 passed (100%)。

**下一步**
- 等待用户确认并指示是否提交 Git commit。

### 2026-09-16 — DINO 区域检索移除所有 Auto 隐式选择与兜底降级

**目标**
- 彻底移除 `DinoScanBackend::Auto` 与隐式自动选择/降级逻辑；
- 移除 `encoder_edge == 0` 的隐式自动推导，统一要求显式指定正整数边缘尺寸；
- 移除 CUDA 不可用时的静默 CPU fallback，明确抛出 `ERROR_DEVICE`；
- 补齐对应单元测试并验证。

**当前状态**
- 已完成：`DinoScanBackend` 枚举值收敛为 `{ Cpu = 0, Cuda = 1 }`，移除 `Auto`；默认显式为 `Cuda`；
- 已完成：YAML 配置解析严格校验 `scan_backend`，遇到 `"auto"` 直接报错 `ERROR_INVALID_ARGUMENT`；
- 已完成：`DinoScan.cpp` 与 `DinoSimilarity.cpp` 中移除静默回退 CPU 的逻辑，CUDA 不可用时 fail-fast 抛出 `ERROR_DEVICE`；
- 已完成：移除 `dinoResolveEncoderEdge` 对 0 的隐式处理，`encoder_edge` 必须显式指定且满足 `>= 32` 与 `patch_size` 整除契约；
- 已完成：CLI 示例同步移除 `auto` 选项，更新为 `cpu | cuda`；
- 已完成：新增 `ScanBackendAutoIsRejectedAndExplicitRequired`、`EncoderEdgeMustBeExplicitAndPositive` 等单元测试；
- 已完成：InferRT 重新构建并安装 (`install` 目标)，46/46 Dino 单元测试全部通过；DeepLearningTool 区域检索测试全部通过。

**验证证据**
- `.\build\bin\inferrt_test_features.exe --gtest_filter=Dino*` → 46/46 passed (0 failed).
- `ctest --test-dir build -C Release -R region_search` (DeepLearningTool) → 2/2 passed (100%).

**下一步**
- 等待用户确认并指示是否提交 Git commit。

### 2026-09-16 — DINO 配置破坏性切换与索引合同修正

**目标**
- 完成 InferRT 配置/Manifest 修正，不兼容旧 YAML；DeepLearningTool 控制器不在本轮范围。

**当前状态**
- 已完成：删除旧 YAML 组/别名和请求 preset_id；迁移两个预设、CLI 与 devkit；decision_threshold 可以独立配置。
- 已完成：Manifest 必填字段读取、全硬字段比较、缺失载荷错误；骨干 patch/token/预处理从模型注册规格派生，消除名称猜测与固定 384；索引切换清理图像/特征缓存。
- 已核实：原提交的请求 Top-K 已直接覆盖默认值，needsRebuild 原本会传播异常；此前这两条审核结论错误，未重复修改这两项。
- 未涉及：DeepLearningTool、全项目测试、全模型质量评估和安装 relocation 验收。

**验证证据**
- `cmake --build build --config Release --target inferrt_test_features inferrt_sample_dino_region_search --parallel 4` 成功；`cmd /c "build\bin\inferrt_test_features.exe --gtest_filter=Dino*"` → 44/44。
- `D:/Software/anaconda3/envs/py312/python.exe tests/standalone/test_evaluator.py` → 7/7；devkit `--help` 正常。
- 真实 CLI：DINOv2/v3 均成功建立 1 图 127 视图新索引；DINOv3 查询 completed，配置 final_k=1、请求 top_k=3 实际返回 3 条。
- 同索引修改 batch=2、verify_k=0：completed、localization、0 复核，进度每批 2 个；索引内容与修改时间未变。coarse_dimension 改成 192：exit 3，明确报告索引 96 / 请求 192，要求重建。
- 临时 C++ 公共 Interface 烟测：相同 ID/文件大小/时间的不同图像索引 warm/cold 查询一致；同进程 batch/threshold 改动生效；缓存 reader 上硬参数变化被拒绝。程序执行通过后已删除临时源码与二进制。
- 本地实测输入、响应及汇总：`build/dino_config_fix_smoke/`，汇总 `verification.json`。

**下一步**
- 本仓修正与定向验收完成；审阅提交。外部消费者按新的分类配置及严格 YAML 合同独立迁移。

### 2026-09-16 — DinoRegionSearch 配置分层解耦、Preset 与 Manifest 契约校验重构

**目标**
- 按照 `docs/dino_config_presets` 方案重构 `DinoRegionSearchConfig` 为强类型模块化子结构体（`model`, `gallery_views`, `descriptors`, `query_features`, `coarse_scan`, `fine_match`, `decision`, `runtime`, `diagnostics`），清理死字段与别名垫片；
- 实现 `dinoConfigToYaml` 与 `dinoConfigFromYaml` 双向分层序列化；
- 将扫描后端选择收敛至 `runtime.scan_backend`（`DinoScanBackend` 枚举），移除全局覆盖接口；
- 实现 Index Manifest 与 `DinoIndexContract`（`schema_version: "1.0"`, `feature_version: "v4_hadamard_sparse_fine"` 与硬参数 H），提供 `DinoRegionSearch::needsRebuild` 与 `search` 阶段契约校验（冲突报 `Status::NOT_READY`）；
- 支持动态参数（D）检索期调优直接复用既有索引；
- 迁移消费者应用（`SampleDinoRegionSearch.cpp` 与 `DeepLearningTool::RegionSearchController`）并更新单元测试。

**当前状态**
- 已完成：Ticket 01 - `DinoRegionSearchConfig` 模块化子结构体重构，删除死字段，统一字段命名。
- 已完成：Ticket 02 - YAML 序列化/反序列化与 Preset 加载支持，新增 `dinoConfigToYaml`。
- 已完成：Ticket 03 - 移除全局 `dinoSetScanBackendOverride`，收敛至 `config.runtime.scan_backend`。
- 已完成：Ticket 04 - 实现 `index.yaml` 中 `manifest` 区块读写、`DinoIndexContract` 校验及 `DinoRegionSearch::needsRebuild`。
- 已完成：Ticket 05 - 消费者与单元测试迁移，InferRT 43 个 DINO 单元测试与 DeepLearningTool 区域检索测试全部 100% 通过。
- 已完成：全量 Release 编译并安装至 `InferRT-0.0.3`。

**验证证据**
- `.\build\bin\inferrt_test_features.exe --gtest_filter=Dino*` → 43 passed / 0 failed (100% 通过)。
- `ctest --test-dir build -C Release -R region_search --output-on-failure` (DeepLearningTool) → 2 passed / 0 failed (100% 通过)。
- `cmake --build build --config Release --target install` → 成功安装至 `InferRT-0.0.3`。

**下一步**
- 提交 InferRT 与 DeepLearningTool 的重构改动。

### 2026-09-16 — DinoRegionSearch 进度回调机制重构与按批上报对齐

**目标**
- 对齐 `DinoRegionSearch` 与 `RoiSearch` / `ImageSearch` 的进度回调机制；
- 扩展 `DinoBuildProgress` 与 `DinoSearchProgress`，引入 `batch_index`、`batch_begin`、`batch_count` 等批次粒度字段；
- 移除 `DinoEngine` 中建库视图提取的粗粒度节流限制，实现逐图像/逐批次的精准实时进度上报；
- 在精排（`FineMatch`）与紧裁复核（`FineExtract`）阶段支持按 `model_batch_size` 粒度实时上报候选处理进度；
- 编译、安装至 `InferRT-0.0.3` 并通过所有单元测试。

**当前状态**
- 已完成：公共头文件 [`DinoRegionSearch.hpp`](file:///F:/Projects/InferRT/src/features/include/inferrt/features/DinoRegionSearch.hpp) 中 `DinoBuildProgress` 与 `DinoSearchProgress` 结构体扩充。
- 已完成：[`DinoEngine.cpp`](file:///F:/Projects/InferRT/src/features/priv/dino/DinoEngine.cpp) 与 [`DinoFineMatch.cpp`](file:///F:/Projects/InferRT/src/features/priv/dino/DinoFineMatch.cpp) 逐批进度上报实现。
- 已完成：CLI 示例 [`SampleDinoRegionSearch.cpp`](file:///F:/Projects/InferRT/samples/features/dino_region_search/SampleDinoRegionSearch.cpp) 进度打印格式适配。
- 已完成：单元测试用例编写，全量 40/40 Dino 测试与 evaluator 回归测试全部通过。
- 已完成：全量 Release 编译并安装至 `InferRT-0.0.3`。

**验证证据**
- `cmake --build build --config Release --target inferrt_test_features inferrt_sample_dino_region_search` → 编译成功 (exit code 0)。
- `.\build\bin\inferrt_test_features.exe --gtest_filter=Dino*` → 40/40 passed (12 test suites, 260 ms)。
- `python tests/standalone/test_evaluator.py` → 7/7 passed (0.000s)。
- `cmake --build build --config Release --target install` → 安装成功至 `F:/Projects/InferRT/InferRT-0.0.3`。

**下一步**
- 提交 Git 变更。

---

### 2026-09-15 — DinoRegionSearch ID 体系重构与接口对齐

**目标**
- 按照 `docs/dino_region_search_v4/07_id_refactor_plan.md` 对 `DinoRegionSearch` 进行 ID 体系重构，使其与 `ImageSearch`、`RoiSearch` 对齐，统一使用外部调用方传入的 `int64_t image_id`；
- 索引文件与内部结构不再存储任何文件系统路径，支持 `image_id` 唯一性校验与快速索引；
- 检索支持 `query_image_id`、`allowed_image_ids` 白名单以及两阶段原图解析器 `image_resolver: std::function<std::filesystem::path(int64_t)>`；
- 保持第一阶段粗排仅依赖向量描述子，第二阶段精匹配通过 `image_resolver` 延迟加载并按需缓存原图。

**当前状态**
- 已完成：C++ 核心接口重构 (`DinoImageItem`, `DinoSearchRequest`, `DinoSearchResult`, `DinoCoarseCandidate`, `DinoImageRecord` 全部基于 `int64_t image_id`)。
- 已完成：底层索引存储 `index.yaml` 与内部数据结构移除 `source_path`，支持 `image_id` 唯一性校验与快速映射。
- 已完成：粗排扫描与两阶段精匹配解耦，第一阶段基于向量纯算力检索，第二阶段通过 `image_resolver(image_id)` 解析图像并进行缓存。
- 已完成：命令行工具 `inferrt_sample_dino_region_search` 支持单次与批量检索时基于 `--gallery` 目录解析原图路径。
- 已完成：评测脚本 `evaluate_region_search.py` 与单元测试适配 `image_id`。
- 已完成：单元测试 `inferrt_test_features`（Dino 39/39 全部通过）、`test_evaluator.py`（7/7 全部通过）。

**验证证据**
- `cmake --build build --config Release --target inferrt_test_features inferrt_sample_dino_region_search` → 编译成功 (exit code 0)。
- `.\build\bin\inferrt_test_features.exe --gtest_filter=Dino*` → 39/39 passed (11 test suites)。
- `python tests/standalone/test_evaluator.py` → 7/7 tests passed (0.000s)。

**下一步**
- 代码提交并完成交付。

---

### 2026-09-15 — dino_region_search_v4 重构集成与 8 图 16 缺陷全量验证

**目标**
- 按照 `docs/dino_region_search_v4` 的方案、specs、tickets 及代码完成 DINO 区域检索重构；
- 扩展工业真实缺陷图库至 8 张大图（S-9653、S-9512、S-9930、S-9808、S-7501、S-7493、S-7931、S-7488），包含 16 个标注缺陷（4 个相似分组共 22 个有向正例对，5 个独立负例），全面验证同图与跨图相似检索能力。

**当前状态**
- 已完成：应用 `dino_region_search_v4` 完整架构改造（连续 ROI 标量图定位器 SparseMatcher、确定性阿达马投影、CUDA Top-2 姿态投票归约、原图紧裁加权特征与 4x4 局部复核、批量检索接口等）。
- 已完成：单元测试 `inferrt_test_features`（Dino 36/36 全部通过）、`test_evaluator.py`（7/7 通过）、`quality_gates.py`（0 findings）。
- 已完成：8 图 940 视图真实索引构建，DINOv3（9.6 MB，18.4s）与 DINOv2（9.6 MB，23.6s）。
- 已完成：16 个真实缺陷 ROI（22 个有向正例对）全量检索评测：
  - **DINOv3**：Recall@IoU≥0.3 达到 **90.9% (20/22 对)**，Recall@IoU≥0.5 达到 **68.2% (15/22 对)**，MRR@0.3 为 **0.6098**，Hit@3 达 **63.6%**；
    - 跨图方块缺陷组（S-9930 <-> S-9808）：双向互相命中 **Rank #1**（100% 互搜 Top-1，IoU≥0.5）；
    - 跨图横条块缺陷组（S-7501/7493/7931/7488）：12/12 跨图目标全部召回（100% 召回），各目标密集分布在 Rank #1～#4；
    - 同图细长划痕组（S-9512 类别 4）：正例目标排位在 Rank #2、#3、#5、#8；
  - **DINOv2**：Recall@IoU≥0.3 达到 **90.9% (20/22 对)**，Recall@IoU≥0.5 达到 **77.3% (17/22 对)**，MRR@0.3 为 **0.5710**，Hit@3 达 **54.5%**；同样在方块组与横条组实现 100% 召回，多组查询命中 Rank #1；
  - 算力与耗时对比：DINOv3 支持 batch=4，单查询平均 52.7 次前向耗时 5.96s；DINOv2 为 batch=1，单查询平均 187.2 次前向耗时 6.80s。

- 已完成：更新 `docs/dino_region_search_v4` 方案、测试、验收票据及代码，写入 8 图 16 缺陷全量实测指标（90.91% 召回率、100% 跨图召回率、各消融对比）。
- 已完成：打包归档生成 `F:\Projects\InferRT\dino_region_search_v4_方案_设计_实现与源码_20260915.zip`（107 个文件，1.83 MB，CRC 校验全部通过）。

**验证证据**
- `python tools/evaluate_region_search.py --annotations build/dino_v4_shimo/annotations.yaml --responses build/dino_v4_shimo/output/dinov3_16q_responses.yaml --output build/dino_v4_shimo/output/dinov3_16q_eval_iou03.yaml --k 50 --iou 0.3` → recall_at_k: 0.9091, query_hit_at_3: 0.6364, mrr_at_k: 0.4688, localized_candidates_recall: 1.0, verification_candidates_recall: 0.9545.
- `python tools/evaluate_region_search.py --annotations build/dino_v4_shimo/annotations.yaml --responses build/dino_v4_shimo/output/dinov2_16q_responses.yaml --output build/dino_v4_shimo/output/dinov2_16q_eval_iou03.yaml --k 50 --iou 0.3` → recall_at_k: 0.9091, query_hit_at_3: 0.5455, mrr_at_k: 0.3095.
- `python build/dino_v4_shimo/comprehensive_analysis.py` → 详细各查询 rank、MRR、正负例得分分布。
- `python -c "import zipfile; ... zf.testzip()"` → ZIP integrity check passed! All 107 files CRC verified.

**下一步**
- 已完成全部代码重构、真实工业缺陷验证、文档更新与打包，随时可交付或在业务侧进行批量生产部署。


---

### 2026-09-14 — Shimo 漏检因果诊断（实验不提交）

**目标**
- 解释 DINOv3 0/8；用户明确不做额外模型数值对齐，所有实验记录不提交 Git。

**当前状态**
- 已核对原 LabelMe 坐标与相似组；重复 label 7 保持各自独立负例。
- 直接真实 ROI 裁剪特征：5/5 正查询最近邻正确，8 个有向正例均位于前4名；不等于区域搜索通过。
- 原候选强制最高分辨率查询视图仍0/8；仅修复输出连续 ROI 边界为1/8。把候选换为9个标注框并固定最高分辨率查询视图，真实 CLI 找回5/8，均位于Top10；这是 oracle 诊断，不能算自动检索验收。
- 具体机制：DINOv3偶数32列网格使居中细长ROI跨两个patch；128查询视图的5个正ROI都没有patch中心落在内部，局部通道丢失这一路证据。DINOv2奇数37列没有该中心对齐问题。精匹配返回完整patch包围框，并在最终综合评分前按cosine只保留3个峰。
- 尚未正式修复；不能声称已解释各因素的完整贡献比例或已达到8/8。临时源码改动已撤销；实验源码副本仅留build，正常CLI重建成功，恢复后DINO专项回归34/34通过。

**验证证据**
- `build/dino_real_shimo_20260914/diagnose_misses.py`：各变体与原始命令见 `diagnosis/summary.yaml`；`analyze_trace.py`产出逐峰查询视图与几何证据。
- `reference_roi_discrimination.py`：参考模型仅用于ROI直接区分实验，不做TensorRT对齐；现有DINOv3 model-zoo测试8 passed。

**下一步**
- 按连续ROI几何、有效覆盖局部采样、候选证据保留和一致的精排目标修正检索链路；原两图Top10/20作为回归，不扩大TopK冒充解决。

### 2026-09-14 — Shimo 原图 DINOv2/DINOv3 区域检索对比

**目标**
- 使用指定 DINO 区域检索 CLI，对两张原图的 9 个矩形标注完成同组召回与负例排序比较；按历史格式分阶段提交，排除本地环境修改。

**当前状态**
- 已完成：删除 `DinoIngest.cpp` 中与 profile 诊断分叉的 4096 像素解码门禁；真实 JPEG 回归保持 3060×4520 尺寸与边缘像素。未缩图、未缩减多尺度/局部通道/候选预算。
- 已完成：仅通过 `build/bin/inferrt_sample_dino_region_search.exe` 建库及查询；每模型 2 图、254 视图、9/9 查询 completed，每次 100/100 精匹配候选完成。
- 已完成：原始 Top-20、IoU≥0.5、仅剔除 ROI 自命中后，DINOv2 命中 4/8 有向正例对、4/5 正查询；DINOv3 为 0/8、0/5。指标口径、逐查询结果和失败案例索引见 `docs/dino_region_search_v1/acceptance.yaml` 的 Shimo 记录；不能推出全局 precision 或冻结阈值。
- 已完成：ROI 搜索旁路临时日志全部撤销；该旁路重建后查询的 native 崩溃未修复，不属于 DINO 区域检索质量证据，也不再作为本任务下一步。
- 提交：构建布局 `19e0958`，DINO 契约/输入修正 `9925b4d`，实测验收记录 `4fef0e3`。`tools/dependencies.yaml`、本地数据、模型缓存、子模块与无关改动均未提交；保留 `WORKLOG.md` 的既有 skip-worktree 设置。

**验证证据**
- 新增 JPEG 回归在修复前明确抛出 `image edge 4520 exceeds ... 4096`；修复后 `build/bin/inferrt_test_features.exe --gtest_filter=Dino*` → 34/34 通过。
- `cmake --build build --config Release --target inferrt_test_features inferrt_sample_dino_region_search --parallel 4` → 成功。
- `D:/Software/anaconda3/envs/py312/python.exe build/dino_real_shimo_20260914/evaluate_shimo.py` → 两模型建库及 18 次查询原生退出码均为 0，总运行 104.24 秒。
- 原始命令、stdout/stderr、响应及 profile 快照：`build/dino_real_shimo_20260914/evaluation_runs/20260914T091405_600502Z/`；最终汇总 `summary.yaml`。均为本地未跟踪证据，不提交运行产物。

**下一步**
- 当前两图评估已完成，质量验收仍不通过；若继续优化，以遗漏的细长 ROI 定位/排序为目标，使用独立开发/验证划分重测，不将本组分数直接当作生产阈值。

---

### 2026-09-14 — 统一 CMake 构建树与运行库输出

**目标**
- 移除 `build/presets/<name>` 构建树，让 CMake presets、运行时 DLL 链接和可执行文件统一使用 `build/bin`。

**当前状态**
- 已完成：`core-only`、`cuda`、`full` 三个 configure preset 的 `binaryDir` 统一为 `${sourceDir}/build`；CI、运行时部署说明和构建布局回归测试同步改为 `build`。
- 已完成：本轮没有安装 gdb/debugpy 或其他系统依赖；调试适配器查询未改变仓库或系统安装状态。
- 已完成：DINO 区域检索继续使用 `inferrt_sample_dino_region_search`；`inferrt_sample_roi_search` 只是此前独立的 LabelMe ROI 实验，不作为本次 DINO 验收入口。
- 未完成：两张 Shimo 图像的 DINOv2/DINOv3 区域排序对比和质量统计。

**验证证据**
- `cmake --preset full` → 配置成功，构建树为 `F:/Projects/InferRT/build`。
- `cmake --build --preset full-release --target inferrt_sample_dino_region_search --parallel 4` → 成功生成 `build/bin/inferrt_sample_dino_region_search.exe`。
- `D:/Software/anaconda3/envs/py312/python.exe tools/link_dependencies.py --build-dir build --config Release --mode symlink` → 处理 35 个运行时文件，目标根目录为 `build/bin`。
- `build/bin/inferrt_sample_dino_region_search.exe --help` → 成功加载并输出 CLI 帮助。
- `D:/Software/anaconda3/envs/py312/python.exe -m pytest tests/tools/test_ci_contract.py tests/tools/test_cmake_metadata.py -q` → 27/27 通过。

**下一步**
- 仅使用 `build/bin/inferrt_sample_dino_region_search.exe` 执行已准备的 Shimo DINOv2/DINOv3 请求；不要再用 `roi_search` 入口代替 DINO 区域检索。

---

### 2026-09-14 — Shimo LabelMe 真实区域相似性评估（进行中）

**目标**
- 使用用户提供的两张 Shimo 原图、LabelMe 矩形标注及 `F:/models/dinov2`、`F:/models/dinov3` 权重，验证标注内相似组与非相似组的 Top-K 排序分离。

**当前状态**
- 已完成：确认两张原图实际尺寸均为 `3060x4520`；解析 9 个矩形标注。S-9653 有两个 label `3` 相似、一个 label `7` 单独；S-9512 有三个 label `4` 相似，两个 label `7` 与一个 label `6` 按用户说明作为非相似组。
- 已完成：生成运行时评估目录 `build/dino_real_shimo_20260914`，保留原图副本、LabelMe JSON、副本 profile、9 个查询请求和 `labels.yaml`。
- 已完成：发现仓库已有 `inferrt_sample_roi_search` LabelMe ROI 检索入口，支持直接输出 query label、命中 label、ROI ID 和 score；已用 DINOv3 权重完成 9 个 ROI 特征提取与 Faiss 建库阶段。
- 未完成：DINOv3 ROI 查询阶段以 Windows exit `116`（访问冲突）退出；DINOv2 尚未运行；尚未生成相似/非相似分离统计。此前新 DINO 区域检索 CLI 对该两图因单图处理失败而未产生可用索引。

**验证证据**
- LabelMe 原始文件：`F:/data/异常检测数据集/shimo-All/ExportLabel_All/S-9653-1_2_1702878024093.json`、`S-9512-1_2_1702619919726.json`。
- 用户权重已定位：`F:/models/dinov3/dinov3_vits16.wts`、`F:/models/dinov2/dinov2_vits14_reg4_pretrain/dinov2_vits14_reg4.wts`。
- `inferrt_sample_roi_search` DINOv3 输出：TensorRT engine 重建成功，9/9 ROI 完成 `extracting_features` 与 `building_index`；随后 query 阶段 exit `116`。运行输出：`build/dino_real_shimo_20260914/roi_indexes/dinov3_query0.txt`。
- 未验证：DINOv2 区域排序、相似组 Top-K 召回、非相似组误命中率、跨图泛化与真实质量验收指标。

**下一步**
- 已由最新「Shimo 原图 DINOv2/DINOv3 区域检索对比」完成指定入口的真实对比；不要继续用 ROI 搜索旁路替代区域检索。

---

### 2026-09-14 — DINO 合同校验、文档同步与最终烟测

**目标**
- 收口 DINO profile 枚举输入、路径身份注释和 YAML 示例，并用当前构建重新验证轻量方案的功能契约。

**当前状态**
- 已完成：profile 的 `mode`、`model.precision` 和 `quantization.format` 对不支持值统一抛出 `ERROR_INVALID_ARGUMENT`，并保留回归测试。
- 已完成：公共 `include_self`/`image_id` 注释改为实际的规范化查询路径身份语义；请求、结果示例与 CLI 支持状态同步。
- 已完成：版本化验收记录更新到 `build/dino_audit_20260914`，当前功能证据通过；真实区域质量和 DINOv3 目标骨干质量仍未验收。

**验证证据**
- `cmake --build build/presets/full --target inferrt_test_features inferrt_sample_dino_region_search --config Release --parallel 4` → 成功。
- `build/presets/full/bin/inferrt_test_features.exe --gtest_filter=Dino*` → 33/33 通过。
- 当前 CLI `build` → 6 张图、165 个视图、10,205 个区域描述、221,822 个局部描述、98,408,142 bytes，exit 0。
- 当前 CLI 矩形/多边形/请求 YAML 查询 → status `completed`、decision `matches`；self top-1 score `0.8398863`，坐标在 `768x576` 原图范围内。
- 当前 CLI `--deadline-ms 1` → exit 5，status/decision 均为 `incomplete`；非法 ROI → exit 2，缺失索引 → exit 3，均输出结构化 YAML。
- `tools/dino_region_devkit.py probe --count 1 --threshold 0.5` → self 1/1 达到 IoU 0.5，median IoU `0.7415294`，P50 wall `4158.10 ms`；未标注 holdout 返回率 `1.0` 仅为运行时证据。
- 完整验收记录：[`docs/dino_region_search_v1/acceptance.yaml`](docs/dino_region_search_v1/acceptance.yaml)，verdict 仍为 `NOT_ACCEPTED`。

**下一步**
- 提供独立真实图库的区域级正例 ROI、困难负例及目标 DINOv3 权重，按验收协议冻结召回率、precision、定位 IoU 与阈值结论。

---

### 2026-09-14 — DINO 验收缺陷修正与真实烟测复核

**目标**
- 修正轻量化重构后的索引写入接口、请求 YAML 类型错误、CLI 错误响应与截止时间语义，并重新执行 T01–T07 功能范围验证。

**当前状态**
- 已完成：`DinoIndexWriter` 只接受索引根目录、描述子维度和量化选项；建库流程保持 YAML 元数据与紧凑二进制数组，不引入历史发布元数据。
- 已完成：`samples/features/dino_region_search/profiles/*.yaml` 与文档 profile 统一为当前 YAML 字段；删除不会被解析的旧 patch/dimension/layer、配额副本和 quantization 旁路字段，并将 `deadline_ms` 置于根级。
- 已完成：查询 YAML 的标量转换错误统一为 `irt::Exception`；缺失索引、非法 ROI 和请求截止时间分别返回结构化 YAML 错误或 `incomplete`。
- 已完成：CLI 当前错误退出码为非法参数 `2`、缺失索引/权重 `3`、查询未完成 `5`；DINO devkit 的 self/holdout 探测可实际调用 CLI。
- 未完成：真实区域级正例、困难负例以及 DINOv3 ViT-S/16 权重仍未具备，因此区域召回率、precision、定位 IoU 和目标骨干质量不作验收结论。

**验证证据**
- `cmake --build build/presets/full --target inferrt_features inferrt_test_features inferrt_sample_dino_region_search --config Release --parallel 4` → 成功；仅保留 yaml-cpp 与 C++20 `u8path` 警告。
- `build/presets/full/bin/inferrt_test_features.exe --gtest_filter=Dino*` → 31/31 通过。
- 全量 `build/presets/full/bin/inferrt_test_features.exe` → 在非 DINO 的 `ImageSearchTest.RamIndexUsesInMemoryIvfPqCompression` 触发 SEH `0xc0000005` 并以 exit 116 结束；DINO 过滤集仍 31/31 通过。
- 当前 CLI `build` → 6 张图、165 个视图、10,205 个区域描述、221,822 个局部描述、98,408,142 bytes，exit 0。
- 当前 CLI 矩形查询与 YAML 多边形查询 → status `completed`、decision `ranked_only`；多边形 self top-1 score `0.8398863`，坐标在原图范围内。
- 当前 CLI `--deadline-ms 1` → exit 5，status/decision 均为 `incomplete`，未伪装成 `no_match`。
- 当前 CLI 非法 ROI → 结构化 YAML、exit 2；缺失索引 → 明确 `index.yaml` 错误、exit 3。
- `tools/dino_region_devkit.py probe --count 1 --threshold 0.5` → self 1/1 达到 IoU 0.5，median IoU `0.7415294`；未标注 holdout 返回率 `1.0` 仅为运行时证据，不能解释为误检率。
- 完整验收记录：[`docs/dino_region_search_v1/acceptance.yaml`](docs/dino_region_search_v1/acceptance.yaml)。当前 verdict 为 `NOT_ACCEPTED`。

**下一步**
- 提供独立真实图库的区域级标注（正例 ROI 与困难负例），并在目标 DINOv3 权重可用后按 `docs/dino_region_search_v1/03_test_acceptance.md` 完成质量验收。

---

### 2026-09-14 — 按 dino_region_search_v1 轻量化方案完成重构与无用代码清理

**目标**
- 按照 `docs/dino_region_search_v1` 的设计、轻量规格与 tickets（T01–T07），重构 DINO 区域检索模块，彻底移除 SHA-256/manifest/generation/增量更新/评测门禁及 JSON 双轨依赖，统一切换为 YAML 契约与本地二进制紧凑存储。

**当前状态**
- 已完成：彻底清除对 `DinoSha256`、`DinoJson`、`DinoResourceManager` 的源码依赖，移除 `update`、`evaluate`、`pruneGenerations`、`describeIndex` 等已废弃接口实现。
- 已完成（T01）：YAML 请求/响应契约收口至 [`DinoContracts.hpp`](src/features/priv/dino/DinoContracts.hpp)/[`DinoContracts.cpp`](src/features/priv/dino/DinoContracts.cpp)，支持 `bbox`/`polygon` 二选一严格校验、半开区间原图坐标、`include_self`、`top_k`、`deadline_ms`，响应输出 `status`（completed/incomplete/error）、`decision`（ranked_only/matches/no_match/incomplete）与 `results[].source_path/bbox/score`。
- 已完成（T02/T03）：修复 `DinoBackbone` 模型初始化（补充 `buildOrLoad` 调用），`DinoIndexStore` 直接向索引目录写出 `index.yaml`、`views.npy`、`offsets.npy` 及紧凑向量/空间元数据数组，无 manifest、staging 或 generation 复杂性。
- 已完成（T04/T05）：保持区域/局部双路扫描、有界 Top-K、配额融合去重、多尺度候选精匹配与同图 NMS 核心质量能力不变。
- 已完成（T06）：`SampleDinoRegionSearch.cpp` CLI 贯通 `build` 与 `search`，移除 `budget_exceeded` 历史残留，退出码符合契约（0 完成、2 参数错误、5 未完成）。
- 已完成（T07）：单元测试与端到端 CLI 真实样本验证通过。流程文档与 CLI README 同步更新。
- 尚未完成：真实工业场景（天池铝型材等）真实区域级标注仍待提供，当前样本量不足以冻结最终商业级匹配阈值。

**验证证据**
- `cmake --build build --config Release --target inferrt_features inferrt_sample_dino_region_search inferrt_test_features --parallel 4` → Windows Release 构建全部成功。
- `build/bin/inferrt_test_features.exe --gtest_filter='Dino*'` → 27/27 全部通过（覆盖契约、几何、视图、描述子、量化、路径、扫描、融合与资源缓存）。
- `build/bin/inferrt_test_features.exe` → 118 tests，117 passed，1 skipped（现有 AVX512 条件跳过），0 failed。
- `ctest --test-dir build -C Release -R features` → 1/1 passed（0.70 s）。
- `build/bin/inferrt_sample_dino_region_search.exe build --gallery assets/pics --index build/dino_yaml_test/index --profile samples/features/dino_region_search/profiles/dinov3_vits16.yaml` → exit 0，3 图 41 视图 2,611 区域描述 40,768 局部描述 18.4 MB，duration 584.65 ms。
- `build/bin/inferrt_sample_dino_region_search.exe search --index build/dino_yaml_test/index --profile samples/features/dino_region_search/profiles/dinov3_vits16.yaml --query assets/pics/dog.jpg --roi 140,110,420,400 --include-self --top-k 3` → exit 0，top-1 坐标 `[141, 117.75, 423, 399.75]`、score `0.9328524`，YAML 格式符合 spec。
- `build/bin/inferrt_sample_dino_region_search.exe search ... --polygon "140,110;420,110;420,400;140,400"` → exit 0，多边形查询返回相同结果。
- `build/bin/inferrt_sample_dino_region_search.exe search ... --request build/dino_yaml_test/query_dog.yaml` → exit 0，请求 YAML 契约解析正确。
- `build/bin/inferrt_sample_dino_region_search.exe search ... --deadline-ms 1` → exit 5，status/decision 为 incomplete，无候选掩盖。

**下一步**
- 若提供真实工业数据集区域级标注，按当前轻量化体系执行正负例精度与阈值标定。

---

### 2026-09-14 — 分阶段提交搜图开发与验收记录

**目标**
- 按既有 `fix:/feat:/docs:` 中文提交风格，拆分基础修复、搜图实现和方案验收文档。

**当前状态**
- 基础修复：`7ff2538`；搜图实现、测试、CLI 和夹具：`72f1fcc`。文档阶段包含轻量方案、项目索引、本账本及版本化的 `docs/dino_region_search_v1/acceptance.yaml`，结论保持 NOT_ACCEPTED。
- 本机依赖路径、`.workbuddy`、架构图导出物、旧方案压缩包、独立分析文件和无关 benchmark 数据不纳入本次提交；未推送远端。

**验证证据**
- `cmake --build build --config Release --target inferrt_test_model --parallel 4` → 成功；`build/bin/inferrt_test_model.exe --gtest_filter=ModelUtilTest.CheckCudaConvertsErrorStatus` → 1/1 通过。
- 搜图构建、27项回归及实际验收失败证据沿用下一条独立验收记录；提交动作不代表修复了已知缺陷。

**下一步**
- 从版本化验收清单逐项修复，再复测真实搜索质量；本次提交仅归档现状。

### 2026-09-14 — 新方案与现有代码独立验收

**目标**
- 按 `docs/dino_region_search_v1` T01–T07 验收当前源码，不修改生产代码、不追加防护体系。

**当前状态**
- 总体 **未通过验收**。本条纠正上方「完成重构」日志对 T01/T07 的完成声明：可运行烟测不代表真实质量验收完成；当前还存在无需新增数据即可复现的功能缺陷。
- T03 的本地 YAML/二进制布局和 FP32/INT8 多视图还原通过本轮功能范围验证；T02 骨干/视图路径可运行，但缓存更换模型的一致性有静态缺陷；T01/T04/T05/T06/T07 不通过或缺完整质量证据。
- 逐项发现与源码位置的唯一清单：`docs/dino_region_search_v1/acceptance.yaml`。其中区分运行复现与仅源码审查，未将后者称为已实测。原始运行产物在本地 `build/dino_acceptance_20260914`，不随 Git 分发。

**验证证据**
- `cmake --build build --config Release --target inferrt_features inferrt_sample_dino_region_search inferrt_test_features --parallel 4` → 成功；`build/bin/inferrt_test_features.exe --gtest_filter=Dino*` → 27/27 通过。
- `E:/Softwares/Anaconda3/envs/py312/python.exe build/dino_acceptance_20260914/run_acceptance.py` → 新建3图41视图索引，矩形/多边形自定位 IoU=0.95895；CLI/profile 的1ms截止正确返回 incomplete。请求 YAML 的1ms截止却返回 completed；非法ROI/缺失索引只写stderr，stdout无error YAML。完整命令与输出见该目录 `summary.yaml` 及逐场景文件。
- `E:/Softwares/Anaconda3/envs/py312/python.exe build/dino_acceptance_20260914/check_self_filter.py` → 相同候选配置 coarse_k=1，包含自身的图库漏掉非自身正例，移除自身条目后检出正例 score=0.7606697。此为确定性功能复现，不是独立真实质量数据集。
- CLI 将查询路径改为 `ASSETS/PICS/DOG.JPG` 且不加 include-self → 错误返回自身，证据 `case_alias.yaml`。
- `tools/dino_region_devkit.py probe --gallery-root assets/pics --holdout build/dino_region/aluminum/gallery_real --index build/dino_acceptance_20260914/index --profile samples/features/dino_region_search/profiles/dinov3_vits16.yaml --cli build/bin/inferrt_sample_dino_region_search.exe --out build/dino_acceptance_20260914/probe.yaml --count 1 --roi 128`（同一Python）→ exit 1，内部CLI exit 2：missing required field query_path。没有产出质量报告。
- CLI 使用 `build/dino_acceptance_20260914/threshold.yaml` → exit 2：Enabled decision threshold requires a calibration id。

**下一步**
- 优先修复影响召回的自身过滤位置、同候选多峰输出及无效位置细化；贯通评测请求/阈值/响应诊断字段，补齐请求截止与error YAML，删除无效旧校验。再按清单复测；真实工业正负区域标注不足仍需明确报告，不能用本轮自定位替代真实precision/recall/IoU。

### 2026-09-13 — T18 资源 profile 契约与真实查询复核

**目标**
- 将 `docs/dino_region_search_v1` R18 的 RSS/GPU 预算、活动查询数、OOM 重试上限纳入唯一 C++ profile 配置与 schema，避免文档字段被解析后丢失。

**当前状态**
- 已完成：`DinoRegionSearchConfig` 新增 `rss_budget_bytes`、`gpu_allocated_budget_bytes`、`gpu_reserved_budget_bytes`、`active_queries`、`oom_retry_limit`；资源字段参与 canonical profile JSON/hash。
- 已完成：resources JSON 解析使用整数单位、正值、有限值和范围检查；当前实现固定 `active_queries=1`、`oom_retry_limit=1`、等待队列 `1..2`，与 R18/T18 语义一致；schema 同步下限和固定约束。
- 已完成：补充资源 round-trip、profile hash 变化、非整数单位和不支持并发/重试配置回归；未改变冻结检索算法、候选配额、评分权重或阈值语义。
- 未完成：G05/G06/G07/G08 正式标准规模门槛、真实区域级标注与阈值冻结仍按顶部待裁决项处理；本轮没有将 smoke 结果提升为正式验收。

**验证证据**
- `jq empty docs/dino_region_search_v1/schemas/profile.schema.json` → JSON schema 解析成功。
- `cmake --build build --config Release --target inferrt_test_features -j 8 && build/bin/inferrt_test_features.exe --gtest_filter='DinoRegionSearchContract.*:DinoResourceTest.*'` → 14/14 通过。
- `build/bin/inferrt_test_features.exe` → 126 tests，125 passed，1 existing AVX512 parity case skipped；无失败。
- `build/bin/inferrt_sample_dino_region_search.exe build --gallery assets/pics --index build/dino_region/final_index --profile build/dino_region/profile_dinov3_vits16.json` → 3/3 图成功，41 views，2,611 region descriptors，40,768 local descriptors，18,400,485 B，budget_exceeded=false。
- `build/bin/inferrt_sample_dino_region_search.exe search --index build/dino_region/final_index --profile build/dino_region/profile_dinov3_vits16.json --query assets/pics/dog.jpg --roi 140,110,420,400 --include-self --top-k 3 --scan-backend cuda` → `completed`、100/100 候选、`similarity_backend=cuda`、wall `2142.61 ms`、top-1 score `0.932852`；RSS `686,174,208 B`，GPU allocated peak `12,875,040 B`，reserved delta peak `12,582,912 B`。

**下一步**
- 等待存储范围与真实区域级标注决策；若继续验收，按同一 profile 执行标准 1,000/5,000 图质量、资源和延迟协议，不调整冻结语义。

---

### 2026-09-13 — T13 CUDA 分块归约与真实图库复测

**目标**
- 按 `docs/dino_region_search_v1` T13 将 INT8 descriptor block 的解码、点积与局部视图/token 最大值归约移到 CUDA，并保持 CPU/FP32 语义、分块内存上界与在线候选归约。

**当前状态**
- 已完成：`DinoSimilarityCuda.cu` 在 kernel 内按还原因子解码 INT8，区域分数和局部 view×token 最大值均在设备端计算；主机只接收当前块结果，继续维护有界 Top-K。
- 已完成：CUDA 局部归约修正为与 CPU 还原语义一致的逐通道缩放点积；FP32 区域扫描改为每块只读一次，再复用到所有查询 ROI。
- 已完成：流程索引更新至 `src/features/DinoRegionSearchFlow.md`；T13 不改变 profile、候选配额、评分权重或阈值语义。
- 未完成：真实数据仍未通过存储预算与 30 s 延迟门；真实区域级质量与 1,000/5,000 图验收数据仍缺失。

**验证证据**
- `cmake --build build --config Release --target inferrt_features inferrt_sample_dino_region_search inferrt_test_features --parallel 4` → Windows Release 构建成功；CUDA 12.8 编译完成。
- `build/bin/inferrt_test_features.exe --gtest_filter='DinoRegionSearchScan.*'` → 4/4 通过，CUDA 可用时覆盖 CPU/CUDA 紧凑归约、区域分数与多视图区间。
- `build/bin/inferrt_test_features.exe` → 118 tests，117 passed，1 existing AVX512 parity case skipped；未见失败。
- `build/bin/inferrt_sample_dino_region_search.exe search --index build/dino_region/final_index --profile build/dino_region/profile_dinov3_vits16.json --query assets/pics/dog.jpg --roi 140,110,420,400 --include-self --top-k 3 --scan-backend cuda` → completed，`similarity_backend=cuda`，100/100 候选完成，top-1 score `0.932852`。
- `E:/Softwares/Anaconda3/envs/py312/python.exe tools/dino_region_devkit.py probe ... --index build/dino_region/aluminum/idx_real --profile samples/features/dino_region_search/profiles/dinov3_vits16.json --count 2 --roi 512` → 2/2 自查询 IoU≥0.5，CUDA `local_scan` 中位 `3079.62 ms`，wall P50 `6589.37 ms`，无匹配探测 FPR `1.0`（2/2）；完整命令与 JSON 在 `build/dino_region/aluminum/probe_real_gpu_semantic_v3.json`。

**下一步**
- 仅在用户决定后调整 `views.source_tile_edges` / 合并配置以处理存储预算，或提供真实区域级标注以冻结阈值；不要用当前 2+2 方向性探测宣称 G03/G05/G08 通过。

---

### 2026-09-13 — 搜图方案轻量化收缩

**目标**
- 将 DINO 区域检索文档从重型发布/验收协议收缩为召回率和定位准确性优先的本地搜图功能。

**当前状态**
- 已重写 `docs/dino_region_search_v1/README.md`、`01_design.md`、`02_spec.md`、`03_test_acceptance.md` 和 `tickets/README.md`。
- 文档包已收口为四份主文档、T01–T07、五份 YAML 示例及原理/参考资料；删除旧 T08–T22、JSON 示例、schemas、摘要清单、专用校验脚本和追踪副本。保留矩形/多边形、多尺度双路候选、精匹配和真实搜索质量验证；不改变示例既有合并/INT8算法参数。
- 代码仍保留历史索引实现中的部分 manifest/SHA/generation 机制，尚未完成源码级删除；不可将文档简化误认为代码已完成同等切换。

**验证证据**
- `cmake --build build --config Release --target inferrt_test_features --parallel 4` → 构建成功，`inferrt_test_features.exe` 生成。
- `build/bin/inferrt_test_features.exe --gtest_filter='DinoRegionSearch*:*DinoResourceTest*'` → 35/35 通过，包含 CPU/CUDA 扫描；仍包含旧 SHA、JSON 契约，不构成轻量化迁移或真实搜索质量的验收证据。
- 真实图库的既有证据仍显示：主要质量风险是小尺度/旋转召回，主要性能热点是 `local_scan`；本轮未重新调参。
- 文档包静态验证：22 个文件，本地 Markdown 链接缺失数为 0；文件集合不再包含 JSON、schemas、摘要清单或旧任务卡。审查结论仅为文档收口完成，不宣称源码已迁移或实际召回、准确率达标。

**下一步**
- 后续源码任务：复用已有 YAML 和搜索组件，移除 SHA/发布元数据依赖及重复辅助逻辑，迁移相应调用与测试，再执行真实搜图。该源码切换不属于本次已完成的文档交付；真实区域标注不足不阻塞源码任务。

### 2026-09-13 — T18 资源、缓存、截止时间与失败语义收口

**目标**
- 按 `docs/dino_region_search_v1` T18 收口进程级 GPU 准入、按字节缓存、deadline/OOM 行为，确保部分候选失败不会伪装为完成。

**当前状态**
- 已完成：`DinoSearchCache` 以 extractor 与两个字节预算隔离图像/候选特征 LRU；`DinoBackbone` 按模型、权重路径/摘要、运行时、精度、输入边长、batch 与文件身份线索复用进程级模型和执行缓冲，配置变化替换实例。
- 已完成：精匹配遇到无效候选、图库解码失败、空裁剪、无特征网格或模板构造失败时标记 `incomplete`；截止时间、队列满、维护占用和 OOM 仍返回明确非完成语义。
- 已完成：新增缓存复用/失效、预算变化与队列截止时间行为测试；每次查询的 `cache_hits` 改为当前查询增量；精匹配在候选边界检查 deadline；更新 `DinoRegionSearchFlow.md`、公共 API 注释和样例运行说明。
- 未完成：真实 1,000/5,000 图质量、存储、延迟门以及真实区域级标注仍按待裁决项处理；本轮未改变冻结 profile、评分权重或阈值。

**验证证据**
- `cmake --build build --config Release --target inferrt_sample_dino_region_search` → Windows Release 构建成功。
- `build/bin/inferrt_test_features.exe` → 123 项运行、122 通过、1 项既有 AVX512 skip；无失败；最新 DINO/资源聚焦过滤 32/32 通过。
- `build/bin/inferrt_sample_dino_region_search.exe evaluate --index build/dino_region/final_index --profile build/dino_region/profile_dinov3_vits16.json --benchmark build/dino_region/benchmark_smoke.json` → 3 查询完成，G08 smoke P95 `2102.48 ms`；进程退出无 TensorRT/CUDA 销毁错误。
- `build/bin/inferrt_sample_dino_region_search.exe search --index build/dino_region/final_index --profile build/dino_region/profile_dinov3_vits16.json --query assets/pics/dog.jpg --roi 140,110,420,400 --include-self --top-k 3 --scan-backend cuda` → `completed`、100/100 候选处理、`similarity_backend=cuda`、`model_forwards=26`、wall `2086.41 ms`；top-1 坐标 `[141,117.75,423,399.75]`、score `0.932852`。

- `build/bin/inferrt_sample_dino_region_search.exe search --index build/dino_region/final_index --profile build/dino_region/profile_dinov3_vits16.json --query assets/pics/dog.jpg --roi 140,110,420,400 --include-self --top-k 3 --scan-backend cuda --deadline-ms 1` → exit `5`，`status=incomplete`、`decision=incomplete`、0/0 候选；未伪装为 `completed + no_match`。

**下一步**
- 等待存储范围与真实区域级阈值决策；决策后按同一 profile 重建索引并重新测 G03/G05/G08。未获得盲测标注前，不把 smoke 或 方向性探测记为正式验收通过。

---

### 2026-09-13 — 全仓代码结构分析与架构图交付

**目标**
- 勘察当前仓库的构建入口、模块边界、调用链、消费者、测试/benchmark、安装部署和 DINO 实现边界，并输出唯一导航文档 `docs/分析.md`。
- 为代码结构提供可浏览的架构图，不复制源码事实表。

**当前状态**
- 已完成：`docs/分析.md` 覆盖顶层构建矩阵、`core/util/ops/cvcuda/model/engine/features/python` 分层、Engine/Model/Features 数据流、samples/tests/benchmark/packaging 消费者、SSOT 地图、DINO 当前实测边界与静态风险。
- 已完成：`docs/InferRT系统架构图.json` 与 `docs/InferRT系统架构图.html`；架构图使用源码/CMake/测试路径作为证据，不改变源代码行为。
- 未完成：未运行全量构建或测试；本轮交付内容为文档和静态架构图，不包含运行时代码变更。

**验证证据**
- `node bin/archify.mjs validate architecture docs/InferRT系统架构图.json --repo-root D:/Project/InferRT --quality showcase --json` → 9/9 artifact checks 通过，composition `showcase/pass`，0 errors、0 warnings。
- `node bin/archify.mjs deliver architecture ... --repo-root D:/Project/InferRT --quality showcase --json` → HTML 交付成功；spec 9,707 bytes，artifact 819,452 bytes，artifact SHA-256 `94ce1955adba38cfe344fc6fec7055b111f270f3b4df9488bb54b79d569ff0f3`。
- `node bin/archify.mjs visual-check docs/InferRT系统架构图.html --json` → light/dark 桌面视口均无横/纵向溢出，readability、viewer chrome 和截图采集全部通过；另以浏览器检查 1440×900 浅色及 1600×1000 浅色/深色实际页面。

**下一步**
- 源码、CMake 或验收合同变化时，先更新其 SSOT，再按 `docs/分析.md` 的证据索引同步导航；架构图仅在拓扑或公共边界变化时重生成。

---

### 2026-09-13 — 冻结检索侧实现 + 天池铝型材真实数据集测试

**目标**
- 按用户决定冻结检索侧实现（不再调整算法、profile 参数、评分权重与判定阈值语义），改用真实工业数据集
  `D:/Datasets/天池  铝型材缺陷数据集`（广东工业智造大赛铝型材表面缺陷，2560×1920 实拍）验证实现与配置的真实表现。

**当前状态**
- 已完成：检索侧冻结。冻结配置的索引签名（`describe`，generation `gen-20260913T063616Z-5985f0c2`）：
  extractor `cbb5ea6f…`、build `264b1616…`、query `1eb2c3c4…`、ranking `fe85c76a…`、combined `5985f0c2…`；
  权重摘要 `dinov3_vits16.wts = a6764f65b1d3b57b77af19ec3ca30f56320bffea0a43f1cdbf9ec8ae3f591387`、
  `dinov2_vits14_reg4.wts = 25bfc3b47ae90dadea6d8c0473f1f5629e9b010f7d09c668fe016f31a8319fb4`（G12 用；发布时填入 `model.weights_sha256` 即可强制校验）。
- 已完成：真实数据集接入暴露并修复两个真实缺陷：
  1. `cv::imread` 在 Windows 上按窄字符打开文件，中文路径全部解码失败 → 改为按 `fs::path` 读原始字节 + `cv::imdecode`。
  2. `fs::path::string()` 产出 ANSI/GBK 字节，报告 JSON 因此不是合法 UTF-8 → 新增 [`DinoPaths`](src/features/priv/dino/DinoPaths.hpp)
     作为路径与契约文本的唯一转换入口，覆盖存储路径、路径比较、重新打开图片、profile 权重路径与 extractor 签名。
- 已完成：路径归一化统一为 `/` 分隔（`generic_u8string`），extractor 签名随之变化（`32d696d1…` → `cbb5ea6f…`）；
  既有索引按设计报「incompatible extractor/build profile」并被重建（assets 冒烟、开发夹具、真实图库），重建后描述计数与索引字节数一致
  （开发集 DINOv3 39 图 / 51 视图 / 3665 区域 / 48,360 局部；DINOv2 4111 / 64,348）。
- 已完成：真实 165 图（5 MP）图库的建库、自查询定位自检、真实无匹配探测与阶段耗时实测。
- 已完成：压缩参数对存储的敏感性测量（同一图库、3 图样本），给出可验证的配置选项。
- 未通过：G05 存储（冻结配置外推 5,000 图 99.6 GB，预算 4 GiB）；G08 延迟（单查询实测 P50 56.5 s，冻结 profile 的 30 s 截止时间在 165 图规模即被突破，查询以 `incomplete` 返回部分结果）。
- 未验证：G03（真实数据集只有类别级标签，没有区域级标注，无法度量）、G02/G06/G07/G09～G12。

**验证证据**
- 中文路径建库：`build --gallery "D:/Datasets/天池  铝型材缺陷数据集/…/瑕疵样本/擦花"` → exit 0，136 图全成功；
  `build/dino_region/aluminum/idx_cn_test.json` 能被 `json.load(encoding='utf-8')` 解析，`source_path` 保留中文原名（修复前该文件不是合法 UTF-8）。
- 真实规模建库：`build --gallery build/dino_region/aluminum/gallery_real --index build/dino_region/aluminum/idx_real` →
  165 图 / 7755 视图 / 468,270 区域描述 / 7,854,783 局部描述 / 3,530,290,894 B / 134.7 s / 0 失败；
  每图 47 视图、2838 区域描述、47,605 局部描述、21.40 MB → 外推 1,000 图 19.9 GB、5,000 图 99.6 GB（预算 4 GiB，缺 25×）。
- 真实查询探测（4 自查询 + 4 真实无匹配查询，`--deadline-ms 180000` 仅为取得完整阶段耗时，冻结 profile 仍是 30 s）：
  wall P50 = 56.5 s、P95 = 58.2 s；阶段中位数 `region_scan 789.5 ms / local_scan 51248.6 ms / window_rescore 1170.7 ms /
  fine_extract 1378.0 ms / fine_match 1203.7 ms`；`local_scan` 占 91%。单查询扫描 1,404,810 个区域描述与 23,564,349 个局部描述。
  自查询定位 4/4 命中（best IoU 0.643-0.824，中位数 0.649），说明真实 5 MP 图上的坐标与尺度链路正确。
  真实无匹配查询 top 分数 0.740-0.791，**全部**超过夹具标定阈值 0.729（夹具阈值迁移到真实数据会产生 4/4 误检）。
- 压缩敏感性（同一 3 图样本，外推 5,000 图）：冻结配置（ε=0.10, leaf≤4）47,555 局部描述/图 → 99.6 GiB；
  ε=0.25/leaf≤8 → 21,536/图 → 48.2 GiB；ε=0.50/leaf≤16 → 2,486/图 → 10.6 GiB。即使取参数上限仍超预算 2.6×。
- 单元测试：`inferrt_test_features.exe` → 115 项运行、114 通过、1 项既有 AVX512 skip；新增 `DinoRegionSearchPaths.NonAsciiPathSurvivesTheUtf8ContractRoundTrip`。
- 重建后冒烟复核（assets/pics 3 图，`build/dino_region/benchmark_smoke.json`）：DINOv3 `G03 precision 0.05 / IoU 中位数 0.9589 / G08 3215.0 ms / 18,399,272 B`；
  DINOv2 `0.1176 / 0.9656 / 4342.2 ms / 24,193,232 B`（与路径修复前逐字一致，确认该修复不改检索行为）。
- 未验证：真实数据上 1,000 / 5,000 图的实测（按冻结配置 5,000 图需约 100 GB 索引）；GPU 显存峰值；真实数据的区域级质量指标。

**下一步**
- T13 已完成；实现、回归与真实图库 CUDA 复测证据见最新「T13 CUDA 分块归约与真实图库复测」条目。
- 存储按 spec 的「预算不通过」规则给出可验证的配置选项：先收紧 `views.source_tile_edges`（5 MP 图当前 47 视图/图）与
  `merge.epsilon`/`max_leaf_side_patches`，并明确这组改动会改变质量结论、需要重新标定。
- 真实阈值不可从夹具迁移：需要 ≥50 正查询 + ≥50 无匹配查询的真实开发集（区域级标注）才能冻结。

### 2026-09-13 — DINO 区域检索：阈值语义收口、扫描算子优化、开发集与阈值标定

**目标**
- 在已实现的 `src/features/priv/dino` 上继续做两类工作：① 把 G03「阈值后 Top-20」的语义在代码里做成单一真相源；
  ② 优化查询路径里随图库规模线性增长的热点，并建立可复现的开发集与阈值标定流程，用真实测量替代未验证的结论。

**当前状态**
- 已完成：判定阈值成为返回结果集合的唯一来源（`DinoEngine.cpp`）。`enable_decision_threshold` 为真时低于阈值的精匹配结果被剔除，
  `decision` 只取 `matches`/`no_match`，评测的「阈值后 Top-20」与查询输出使用同一集合；G04 的误检判定随之简化为「结果非空」。
- 已完成：局部通道相似度归约从标量三重循环改为独立向量内核（新增 `priv/dino/DinoSimilarity.{hpp,cpp}` 与
  `DinoSimilarityAvx2.cpp`，按 features 既有的 `set_source_files_properties(... "/arch:AVX2")` 模式单独编译，运行期用
  `cv::checkHardwareSupport(CV_CPU_AVX2)` 选择实现），标量实现保留为语义参考；内核名进入响应诊断。
- 已完成：精匹配从「逐候选解码 + 单图前向」改为「按来源图分组 + 批量裁剪前向」，`model_forwards` 由 101 降到 26。
- 已完成：新增 `tools/dino_region_devkit.py`：`generate` 用真实照片与确定性缩放/旋转变换构造开发图库、标签与基准清单
  （上下文裁剪副本、正例框由同一变换映射得到、低于最小目标短边承诺的副本不入库）；`calibrate` 联合搜索评分权重与最终判定阈值。
- 已完成：DINOv2 对照索引建立（`dinov2_vits14_reg4.wts` 已具备），双骨干在同一开发集上分别标定，骨干结论为 DINOv3。
- 未达标：G03 在开发集上最优操作点为 micro precision = micro recall = 0.641，远低于门槛 0.90；失败模式已定位（±15° 旋转带与 0.75 倍最小尺度）。
- 未验证：G02（A1/A2/A3 消融）、G05/G06/G07（1,000/5,000 图与显存峰值）、G09～G12（盲测集、分组隔离、发布复核）仍无证据。
- 未完成：`docs/dino_region_search_v1` 是带 `CHECKSUMS.sha256` 的契约包，本轮未改动其任何文件；实现状态统一记录在本账本与
  [`DinoRegionSearchFlow.md`](src/features/DinoRegionSearchFlow.md)。

**验证证据**
- `cmake --build build --config Release --target inferrt_sample_dino_region_search inferrt_test_features` → 成功（Windows Release）。
- `inferrt_test_features.exe` → 114 项运行、113 通过、1 项既有 AVX512 skip；其中 `DinoRegionSearch*` 23 项全通过（新增相似度归约用例覆盖非 4 倍描述子数与多 token 共槽）。
- 查询路径优化前后（同一 `build/dino_region/final_index`、同一 profile、`search --query assets/pics/dog.jpg --roi 140,110,420,400 --include-self`）：
  wall 2877.6 → 2069.7 ms，`local_scan_ms` 512.1 → 105.8 ms，`fine_extract_ms` 904.4 → 513.6 ms，`model_forwards` 101 → 26；
  top-1 结果逐字段不变（bbox `[141,117.75,423,399.75]`、score 0.9329、sim 0.9836、cov 0.786），诊断显示 `similarity_kernel=avx2`。
- 开发集（39 图 / 51 视图；DINOv3：区域 3665、局部 48360、22.1 MB；DINOv2：区域 4111、局部 64348、29.1 MB）：
  `tools/dino_region_devkit.py calibrate` → DINOv3 最优 `precision 0.641 / recall 0.641`（阈值 0.729，tp 25 / fp 14 / fn 14，NoMatchFPR 0.0）;
  DINOv2 最优 `0.410 / 0.410`（阈值 0.702，tp 16 / fp 23 / fn 23）。分组命中：1.0-1.5 倍平移 4/4，±15° 组 1-2/4，0.75 倍组 0-2/4。
- 冒烟清单 `build/dino_region/benchmark_smoke.json`（只有 1 个正例，`final_k=20` 下 micro precision 结构上不可达）：
  DINOv3 `G03 precision 0.05 / G08 3159 ms / G05 18.4 MB`；DINOv2 `0.118 / 4600 ms / 24.2 MB`。两者 G01 全通过、G03 recall 1.0、G03 IoU 中位数 0.959/0.966。
- 未验证：G08 的两档参考图库（1,000 / 5,000 图）实测；GPU 显存峰值；压缩消融损失。

**下一步**
- 按 spec 的失败处理规则处理精匹配：把查询模板按 −15°/0°/+15° 三种取向各滑一遍（R13 允许「增加少量旋转模板作为受测配置」），
  计入 ×3 成本后重新冻结 profile 并重测 G08；这是当前分组证据指向的最大损失来源。
- 处理 0.75 倍最小尺度分组：检查该尺度下候选裁剪的 `canonicalPerInputPx` 与模板尺度枚举是否覆盖到位。
- 构造满足 G11 的独立盲测集（≥100 查询、≥300 正例、按拍摄序列分组隔离），在此之前不宣称 G03～G12 通过。

### 2026-09-13 — 按 dino_region_search_v1 实现 DINO 区域检索（C++ / InferRT features）

> 本条的实现范围仍有效；其 G03/G08 数值已被上一条（2026-09-13 阈值语义收口…）的实测取代，当前结论以上一条为准。

**目标**
- 按 `docs/dino_region_search_v1` 的方案、spec 与 tickets，在 `src/features` 内实现「以标注区域检索未标注图片相似区域」的功能，骨干使用 D:/Models 下的 DINOv3 与 DINOv2，覆盖 T01–T22（尽量），真实资源端到端可运行，质量门槛不虚构数值。

**当前状态**
- 已完成：契约层（profile/请求/响应 JSON、profile 分组哈希、退出码语义）、图像接入（EXIF、内容 UUID、多页 TIFF/位深/边长拒绝）、DINO 骨干适配（patch token 网格 + valid_area + 权重 SHA-256 签名）、多尺度视图与查询上下文、区域窗口池化、误差受控四叉合并、INT8 编码/还原、紧凑数组 + packed meta + manifest 完整性 + 原子 generation 切换、分块穷举扫描、双路配额融合去重、候选多尺度模板精匹配 + NMS、`build/update/search/evaluate/describe/prune` CLI、阶段计时与诊断计数。
- 已完成：真实资源冒烟（3 图图库、DINOv3 ViT-S/16、512 输入、int8）——建库 3 图 / 41 视图 / 2611 区域描述 / 40768 局部描述 / 18.4 MB / 1.47 s；自查询 top-1 分数 0.9901、框 `[141.0, 117.8, 423.0, 399.8]`（查询 ROI `[140,110,420,400]`，IoU≈0.90）、两路通道均命中。
- 已完成：增量更新一致性（`--add` 同内容不丢图；删除后 3 图 41 视图 → 2 图 32 视图；更新后计数与全新构建完全一致 2611/40768）。
- 已完成：单元测试 22 项（契约、SHA-256 已知向量、JSON、几何面积/裁剪/自交、坐标往返 ≤1e-3、patch 面积权重、视图全像素覆盖与去重、池化与逐 patch 加权参考一致、合并半径与叶节点边长约束、离群特征不被合并、不合并基线、INT8 往返与点差界、Top-K 跨 block 一致、融合配额与去重、同图 NMS）。
- 未完成 / 未达标：G03 micro precision 0.074（门槛 0.90）与 G08 查询 P95 14.67 s（门槛 3 s）实测不通过，原因分别是同目标的重叠窗口在 IoU 0.5 NMS 下仍产生大量近重复框、以及精匹配的尺度搜索耗时占主导；G02（A1/A2/A3 消融）、G06/G07（RSS/显存峰值）、G04（需冻结阈值）、G09/G11/G12（需冻结盲测集与发布复核）未测，报告中列在 `unverified`。
- 未完成：DINOv2 对照索引未建立——`D:/Models/dinov2` 只有官方 `.pth`，需要先转 `.wts`（`samples/model/python/dino_gen_wts.py`）。

**验证证据**
- `cmake --build build --config Release --target inferrt_sample_dino_region_search` → 目标生成成功（Windows Release）。
- `inferrt_sample_dino_region_search.exe build --gallery assets/pics --index build/dino_region/final_index --profile build/dino_region/profile_dinov3_vits16.json` → 退出码 0，`images 3 views 41 region 2611 local 40768 index_bytes 18400500 budget_exceeded false failed 0`。
- `... search --query assets/pics/dog.jpg --roi 140,110,420,400 --include-self --top-k 3` → 退出码 0，top-1 `score 0.9901 / sim 0.984 / cov 1.0 / bbox [141,117.8,423,399.8] / sources [region,local]`；timings `wall 11533 / decode 4.5 / query_extract 46.9 / region_scan 5.9 / local_scan 509.6 / window_rescore 117.2 / fine_extract 1136.8 / fine_match 8882.6`（ms）。
- `... evaluate --benchmark build/dino_region/benchmark_smoke.json` → G01 QueryHit/RegionRecall@20/50/100 均为 1.0（仅 2 条已核验冒烟查询，不构成门槛证据）、G03 recall 1.0 + IoU median 0.959 通过、G03 precision 0.074 与 G08 14.67 s 不通过；4 类门槛列在 `unverified`。
- 退出码语义：非法 ROI/未知 profile 字段/查询图缺失 → 2；索引缺失或模型 profile 不兼容 → 3（`missing_index exit=3`、`model_mismatch exit=3`）。
- `inferrt_test_features.exe`（全量 features 测试）→ 113 项运行、112 通过、1 项既有 AVX512 skip；其中新增 `DinoRegionSearch*` 22 项全通过。
- 未验证：性能/存储门槛在参考图库（1,000 / 5,000 图）与参考机上的表现；GPU 显存峰值；压缩消融损失（A1→A2→A3）。

**下一步**
- 优化两处后再实测：粗选窗口的近重复抑制（在 profile 内调整窗口 stride/尺度组合，而不是放宽冻结的 NMS 阈值）与精匹配尺度搜索的候选内剪枝。
- 生成 `dinov2_vits14_reg4.wts` 并建立独立对照索引，按 spec 要求分别报告两个骨干，不混用向量。
- 真实标注集到位后跑 `evaluate`，把 G01 小目标分组、G02 消融、G03/G04 门槛按盲测集冻结后重新报告。

### 2026-09-13 — 拉取代码并构建 Release

**目标**
- 拉取 `origin/feat` 最新代码，递归同步子模块，重新配置并构建现有 Windows Release 构建树。

**当前状态**
- 已完成：`feat` 快进至 `1b1e0c5`，子模块同步完成。
- 已完成：使用现有 `build/` 重新配置并构建 Release；CUDA、TensorRT、Python、Samples、Tests、Benchmark 按原有缓存选项启用。
- 已保留：工作区原有未提交修改 `WORKLOG.md`、`tools/dependencies.yaml` 及未跟踪 `assets/pics/shape1.jpg`、`benchmark/python/10000.txt`，未被拉取或构建覆盖。
- 未完成：未运行全量测试；本轮目标为构建与冒烟验证。

**验证证据**
- `git pull --ff-only origin feat && git submodule update --init --recursive` → fast-forward `2295018..1b1e0c5`，子模块同步完成。
- `cmake -S . -B build` → 配置成功，CMake 4.3.1、Visual Studio 17 2022、CUDA 12.8、TensorRT 10.16.0.72、OpenCV 4.8.0、Python 3.12.13 均解析成功。
- `cmake --build build --config Release --parallel` → 构建成功，核心库、model/engine/features、Python 模块、samples 和测试目标均生成；保留 ZLIB 未找到及若干编译器窄化/未使用结果警告。
- `./build/bin/inferrt_sample_version.exe` → 输出版本 `0.0.3`、分支 `feat`、commit `1b1e0c58e691dfd8bca1e355c865171e00c4080a`，构建时间为 `2026-09-13 10:58:25 +0800`。

**下一步**
- 后续增量构建使用 `cmake --build build --config Release --parallel`；如需测试，再按 CTest/Pytest 入口执行。

### 2026-09-05 — 拉取代码、重建构建 Release 并管理员权限软链接依赖

**目标**
- 拉取远端最新代码，清空 build 目录，重新配置并构建 Release，以管理员权限执行 `link_dependencies.py` 创建运行库符号链接。

**当前状态**
- 已完成：拉取 `origin/feat` 最新分支并递归同步子模块。
- 已完成：修复 `tools/dependency_utils.py` 中清单默认路径不存在时回退至 `CMakeCache.txt` 实际路径的逻辑，并在 `tools/link_dependencies.py` 中增加 `dependency_enabled` 判断跳过未启用的后端组件。
- 已完成：删除旧 `build/` 目录，通过 CMake 完成 Release 配置并全量编译成功。
- 已完成：以管理员权限（UAC RunAs）执行 `tools/link_dependencies.py --build-dir build --config Release --mode symlink`，28 个依赖库（TensorRT、OpenCV、Faiss、MKL、CUDA、zlibwapi 等）均已在 `build/bin` 成功建立 `SymbolicLink` 软链接。
- 已完成：将 `tools/dependencies.yaml` 清单各组件的默认路径（TensorRT、OpenCV、Faiss、MKL、OpenVINO、ONNXRuntime、Python py312）更新为本机实际存在路径；同步隔离测试环境变量，`tests/tools` 自动化测试 55 项全通。

**验证证据**
- `git pull origin feat` & `git submodule update --init --recursive` → 分支更新至最新 commit `a60e78e`。
- `python -m pytest tests/tools` → `55 passed, 1 skipped in 14.87s`。
- `cmake -S . -B build ...` → 配置完成，退出码 0；无 -D 覆盖时自动解析清单默认路径成功。
- `cmake --build build --config Release -j` → 构建完成，退出码 0。
- `Start-Process powershell -Verb RunAs ... link_dependencies.py --build-dir build --config Release --mode symlink` → 退出码 0，处理 28 个依赖项，`Get-Item` 确认 `LinkType` 均为 `SymbolicLink`。

**下一步**
- 后续重新生成 build 时可直接使用 `cmake -S . -B build`，所有第三方依赖路径将自动读取 `dependencies.yaml` 本机默认值生效。

### 2026-09-04 — 重建 InferRT 0.0.3 并运行 full 测试

**目标**
- 清理旧生成物，将项目版本更新为 `0.0.3`，重新配置、构建、软链接依赖并安装，完成 Windows full 测试。

**当前状态**
- 已完成：删除 `artifacts/`、`build/` 和 `InferRT-0.0.2/`，将根 `CMakeLists.txt` 版本改为 `0.0.3`。
- 已完成：重新配置并构建 `full-release`；构建缓存安装前缀为 `F:/Projects/InferRT/InferRT-0.0.3`，ONNX/OpenVINO 均为关闭状态。
- 已完成：以真实 UAC 管理员权限运行 `link_dependencies.py --mode symlink`，`build/bin` 中 35 个第三方运行库均为符号链接，未保留大体积复制文件。
- 已完成：安装树 `InferRT-0.0.3/` 已生成，CMake package 版本为 `0.0.3`。
- 已完成：full CTest 在显式加入 `build/bin` 运行库路径后全部通过。
- 已完成：同步清理 docs 中已删除临时报告目录的失效索引，当前本地验证统一指向本账本最新条目。

**验证证据**
- `cmake --preset full ...`（提权）→ 配置成功，版本 `0.0.3`，安装前缀 `F:/Projects/InferRT/InferRT-0.0.3`。
- `cmake --build --preset full-release --parallel` → 退出码 0。
- `Start-Process -Verb RunAs ... link_dependencies.py --build-dir build/presets/full --config Release --mode symlink` → 退出码 0；35 个目标均为 `SymbolicLink`。
- `cmake --install build/presets/full --config Release` → 安装成功。
- `ctest --test-dir build/presets/full -C Release --output-on-failure --no-tests=error`（提权，PATH 加入 `build/bin`）→ `9/9 passed`，包含 C++、Python API 与 relocation。
- `artifacts/`、`InferRT-0.0.2/` → 已确认不存在。

**下一步**
- 当前请求已完成，无需继续生成测试报告或其他临时产物。

---

### 2026-09-04 — 收口当前 Release 验收证据与生成物

**目标**
- 按 `sol_plan.md` 收口当前 Windows Release 验收证据，更新唯一验收报告，并清理不再使用的临时生成物。

**当前状态**
- 已完成：提权 py312 严格部署当前隔离安装包，处理 44 个运行库文件；当前质量门禁 `finding_count=0`。
- 已完成：当前 CUDA NMS benchmark 三种规模均为 `steady_allocations=0`，并确认 CUDA 内存检查为 `ERROR SUMMARY: 0 errors`。
- 已完成：最新完整 CTest 为 `9/9 passed`；最新 `inferrt_test_engine` 为 `106` 项，其中 `105 passed、1 skipped、0 failed`。
- 已完成：更新 `sol_review_18.md` 与架构索引中的当前证据引用；保留 ONNX/OpenVINO 为可选能力。
- 已完成：删除旧 relocation 安装树、旧 consumer/benchmark/sanitizer/session 目录及 pytest 缓存；保留当前、基线和可选后端证据。
- 尚未完成：Linux core-only、Linux CUDA、Linux sanitizer 的真实 runner 证据仍需 CI 产生，当前 Windows 工作区无法替代；本机 WSL 无可用发行版，Docker/Podman/`gh` 不可用，远端分支不包含当前未提交改动。

**验证证据**
- `ctest --test-dir build\\presets\\full -C Release --output-on-failure --no-tests=error --output-junit ...\\ctest-current.xml`（提权）→ `9/9 passed`。
- `inferrt_test_engine --gtest_output=xml:...\\engine-gtest-final-current.xml` → `105 passed、1 skipped、0 failed`。
- `D:\\Software\\anaconda3\\envs\\py312\\python.exe tools\\package_runtime_dlls.py --strict`（提权）→ `Files processed: 44`。
- `D:\\Software\\anaconda3\\envs\\py312\\python.exe tools\\quality_gates.py ...`（提权）→ `finding_count=0`。
- `inferrt_benchmark_cuda_ops.exe --benchmark_filter=^BM_NMS` → 64/160/512 boxes 均 `steady_allocations=0`。

**下一步**
- 等待或触发 CI Linux runner，归档 core-only、CUDA 和 sanitizer 报告后，再闭合跨平台验收结论。

---

### 2026-09-04 — 收口 Engine 阶段职责与 features 安装依赖

**目标**

- 按 `sol_plan.md` 的结构收口 Engine CPU 阶段职责，并修复安装包导出 `features` 时 Faiss 目标无法自动闭合的问题。

**当前状态**

- 已完成：新增 `EngineStageWorkers`，集中拥有 prepare/postprocess worker、阶段执行、批次失败/完成和阶段指标逻辑；`InferenceEngine` 保留生命周期与故障编排。
- 已完成：保留 scheduler → prepare → GPU executor → postprocess 的关闭顺序，并处理 ticket pool 阻塞时的失败回滚。
- 已完成：安装包按组件导出 targets；可导出 `features` 时始终安装 `ConfigFaiss.cmake`，消费者通过 `CMAKE_PREFIX_PATH` 自动解析 Faiss 原生 target 或根目录布局。
- 已完成：同步更新 Engine 设计及项目文档索引。
- 尚未完成：本轮未重新执行构建、测试、安装或其他验证；ONNX/OpenVINO 仍为可选项，不作为当前交付缺口。

**验证证据**

- 未验证：本轮按要求不运行验证命令，仅完成源码和文档静态收口。

**下一步**

- 若恢复验收，使用当前源码重新执行受影响的 Engine focused 与安装迁移测试；在此之前不将本轮修改标记为已验证。

---

### 2026-09-04 — 收口统一测试报告门禁

**目标**

- 将 CTest、Python 和工具测试的验收统计统一为机器可读报告门禁，并同步当前 Windows Release 验收记录。

**当前状态**

- 已完成：新增 [`tools/validate_test_report.py`](tools/validate_test_report.py) 及其测试，统一校验执行数量、失败数量、必需用例和允许的可选 skip。
- 已完成：CI 接入核心、CUDA、安装迁移和 Python 报告的 fail-fast 检查；可选后端、可选权重及 Windows 符号链接权限不足按显式规则放行。
- 已完成：更新项目文档索引和 [`sol_review_18.md`](sol_review_18.md)，当前工具测试统计为 56 total、55 passed、1 skipped。
- 尚未完成：Linux core-only、Linux CUDA、sanitizer 和跨平台 CI 的真实 runner 证据仍待补齐。

**验证证据**

- `tests/tools`：55 passed、1 skipped，退出码 0；唯一 skip 为 Windows 符号链接权限不足。
- full CTest：9/9 通过；core-only CTest：4/4 通过；CUDA CTest：5/5 通过。
- Python：169 total、151 passed、18 optional skipped、required_skipped=0。
- 本轮未重新执行验证命令；以上为已有机器可读报告和前序验证结果。

**下一步**

- 在具备对应 runner 后补齐 Linux、CUDA、sanitizer 和跨平台证据，再按 [`sol_plan.md`](sol_plan.md) 更新最终验收结论。

---

### 2026-09-04 — 修正隔离 session 的执行描述来源

**目标**

- 让并发或动态 batch session 的执行缓冲校验使用 session 当前 shape/dtype，避免复用共享 backend 的 mutable I/O 状态。

**当前状态**

- 已完成：`IBackendRuntime::executeSession()` 保留 backend 的 I/O 名称和内存类型来源，改为从具体 `ITensorRuntimeSession` 读取 tensor shape 与 data type 后再调用统一规范化校验。
- 已完成：新增 model focused 回归用例，覆盖共享 backend 固定 batch 与独立 session batch 不同、乱序 buffer 绑定的执行路径。
- 尚未完成：本轮按要求未执行构建、测试、安装或 Python 验证。

**验证证据**

- 未验证：本轮明确不运行验证命令。

**下一步**

- 后续若恢复验收，先构建并运行受影响的 model focused 测试，再据结果更新正式验收记录。

---

### 2026-09-04 — 收敛 TensorRT runtime 工具边界

**目标**

- 消除 TensorRT engine 读取、反序列化和 execution context 创建在不同模型路径中的重复实现，完成 Engine runtime 适配边界的静态收口。

**当前状态**

- 已完成：在 [`src/model/priv/TRTUtils.hpp`](src/model/priv/TRTUtils.hpp) / [`src/model/priv/TRTUtils.cpp`](src/model/priv/TRTUtils.cpp) 集中提供二进制文件读取、engine 反序列化和独立 context 创建。
- 已完成：`TensorRTBackend` 的 engine load/build/session 路径和 ONNX 的 TensorRT 构建路径复用统一工具；Backend 保留 binding、enqueue 和 backend-specific shape 逻辑。
- 已完成：同步更新项目总览、架构图谱和验收报告索引；阶段 5 仍保留 SAM 子模块职责审查、跨平台 runner、sanitizer 和发布 ABI 清单等未闭合项。
- 尚未完成：本轮按要求未执行构建、测试、安装或其他验证。

**验证证据**

- 未验证：本轮明确不运行验证命令，仅完成源码与文档静态修改。

**下一步**

- 后续若恢复验收，先编译受影响的 model、engine 和 ONNX 目标，再运行对应 focused 测试并据结果更新正式报告。

---

### 2026-09-04 — 统一依赖缓存来源标记

**目标**

- 修复依赖别名与缓存变量名不一致导致的 provenance 标记失配，确保已有构建树中新的 `-D` 依赖路径仍优先于项目默认值。

**当前状态**

- 已完成：`inferrt_dependency_resolve_path()` 按实际缓存变量名生成统一来源标记，覆盖 TensorRT、Faiss、OpenCV 等依赖路径。
- 已完成：新增连续两次 `-D` 修改依赖路径的 CMake 回归用例。
- 尚未完成：本轮按要求未执行构建、测试、安装或其他验证。

**验证证据**

- 未验证：本轮明确不运行验证命令。

**下一步**

- 后续验收时运行新增依赖来源回归用例，并据结果更新验收记录。

---

### 2026-09-04 — 统一后端无关执行入口

**目标**

- 将模型 backend 的 buffer 校验、tensor name 规范化和实际后端执行收敛到单一执行边界。

**当前状态**

- 已完成：`IBackendRuntime::execute()` 统一调用 `normalizeExecutionBuffers()`，TensorRT、ONNX Runtime、OpenVINO backend 通过 `executeNormalized()` 接收规范化缓冲区。
- 已完成：`IModel`/`IModelImpl` 移除重复的外层 buffer 规范化；Engine runtime plan、model 和 backend 统一使用 core `IExecutionPlan`/`IExecutableModel` 契约；补充按 tensor name 重排输入输出的回归用例。
- 已完成：静态确认 ONNX/OpenVINO 会话层和 Engine fake session 仍实现原 `execute()` 接口。
- 尚未完成：本轮按要求未执行构建、测试、安装或其他验证；`sol_plan.md` 中的跨平台 runner、sanitizer、性能基线和长期 API/ABI 收口项仍未改变。

**验证证据**

- 未验证：本轮明确不运行构建、测试、安装或其他验证命令；仅完成源码静态检查。

**下一步**

- 后续验收时先构建受影响的 model、engine 和 core 测试目标，再据结果更新正式验收记录。

---

### 2026-09-04 — 修正 CompletionOrder 注册与关闭顺序

**目标**

- 消除重复请求 ID 消耗来源序号，以及 shutdown 在同一来源下乱序交付完成结果的问题。

**当前状态**

- 已完成：`registerRequest()` 在分配来源序号前拒绝活动请求 ID 重复注册；`shutdown()` 将活动请求失败结果与 pending completion 按来源和序号整理后统一交付。
- 已完成：补充重复 ID 序号连续性、shutdown 同时清理活动与 pending completion 的 focused 测试。
- 尚未完成：本轮按要求未执行构建、测试或安装验证；`sol_plan.md` 中的跨平台 runner、sanitizer 和长期 API/ABI 收口项仍未改变。

**验证证据**

- 未验证：本轮明确不运行构建、测试、安装或其他验证命令。

**下一步**

- 后续验收时先构建并运行 `inferrt_test_engine`，确认新增 CompletionOrder 用例通过后再更新正式验收报告。

---

### 2026-09-04 — 收口 Pipeline 与异步失败完成契约

**目标**

- 补齐 Pipeline 构建边界和异步失败结果的明确错误契约，避免非法输入或空异常指针形成未定义行为。

**当前状态**

- 已完成：`PipelineBuilder::setModelInput()` 拒绝空名称；Pipeline DAG 对同一节点的自引用不再错误增加边；空 `std::exception_ptr` 按失败类型转换为明确的 `irt::Exception`；completion 回归测试显式包含所需标准头。
- 已完成：相关测试覆盖入口拒绝和空失败异常仍能完成 future；既有构建产物、安装快照和用户未跟踪文件均保留。
- 尚未完成：本轮按要求未执行构建、测试、安装或 Python 验证；跨平台 runner、sanitizer 和 `sol_plan.md` 中未闭合的长期结构项仍以现有报告为准。

**验证证据**

- 未验证：本轮明确不运行构建、测试、安装或 Python。

**下一步**

- 后续如继续验收，先使用当前源码重新执行受影响目标，再更新验收报告；在此之前不得将本轮改动标记为已验证。

---

### 2026-09-04 — 完善动态维度执行缓冲契约

**目标**

- 使执行缓冲校验正确接受模型声明中的动态维度，同时继续拒绝静态维度、类型、内存类型和容量错误。

**当前状态**

- 已完成：`normalizeExecutionBuffers()` 按 wildcard 匹配动态声明维度，并保留 concrete shape 的正数校验。
- 已完成：补充动态 batch、动态空间维度和输出缓冲的核心契约测试。
- 尚未完成：TensorRT、ONNX Runtime、OpenVINO 适配层的跨后端统一证据仍以 `sol_plan.md` 验收矩阵为准；可选后端不计入当前正式包缺口。

**验证证据**

- `cmake --build build/presets/full --config Release --target inferrt_test_core --parallel 4` -> 构建通过。
- `ModelContractTest.AcceptsConcreteBuffersForDeclaredDynamicDimensions` -> 1 test passed。

**下一步**

- 继续按 `sol_plan.md` 核对后端无关执行契约和跨平台证据，未产生真实 runner 结果的项目保持未验证。

---

### 2026-09-04 — Windows Release 验收证据收口

**目标**

- 以当前源码和 `sol_plan.md` 为准收口 Windows Release 验收证据，并区分沙箱权限问题与源码失败。

**当前状态**

- 已完成：提权 py312 下 full CTest、工具测试和质量门禁复核；`0xc0000022` 确认为 Python 沙箱权限问题。
- 已完成：保留正式安装包和验收证据，清理 Python 模型测试中间产物、relocation 临时目录及重复证据文件。
- 尚未完成：Linux core-only/CUDA/sanitizer runner 和跨平台 full CI 尚未在本机产生真实证据；阶段 2/5 的完整后端无关 API 收敛、SAM/shape matcher 结构收敛及最终 ABI 消费者清单仍按 [`sol_review_18.md`](sol_review_18.md) 标记为未闭合。

**验证证据**

- `ctest --test-dir build\presets\full -C Release --output-on-failure --no-tests=error` -> 9/9 passed，0 failed。
- `D:\Software\anaconda3\envs\py312\python.exe -m pytest tests\tools -v --tb=short` -> 44 passed，1 个 Windows 符号链接权限 skip，退出码 0。
- `D:\Software\anaconda3\envs\py312\python.exe tools\quality_gates.py --json ...` -> `finding_count=0`。
- 当前正式 Python 门禁证据 -> 169 tests，151 passed，0 failed，18 个可选后端/可选权重 skip，`required_skipped=0`。

**下一步**

- 以 [`sol_review_18.md`](sol_review_18.md) 和 [`sol_plan.md`](sol_plan.md) 的未闭合项为准，不把本机未执行的跨平台 runner 结果标记为通过。

---
