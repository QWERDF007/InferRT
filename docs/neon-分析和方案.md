# InferRT 1.0 重构符合性综合审查与可落地执行方案

> **文档定位**：本文整合前期《6.3-分析》审查记录（已整合归档至本文，提交 `7165792...e23cdc2` 的审查与实测复现）、Neon 源码级交叉复核，以及面向接手执行 Agent 的 **WP1–WP6 可立即上手实施方案**。所有源码路径、行号、类型签名与测试入口均已对照当前工作树核实，执行 Agent 可按本文逐包实施、验证并记录至根 [WORKLOG.md](../WORKLOG.md)。
>
> **综合结论**：当前代码（版本 `0.4.0`）的架构方向、模块分层、原生 OpenCV/NumPy 接口与 `AGENTS.md`/Stop Hook 治理**基本符合** [重构方案.md](重构方案.md)，但**尚未通过 M0–M4 全部验收门槛，严禁现阶段删除旧底层类或升级版本号至 `1.0.0`**。共定位 **13 项待整改缺口**（1 项 P0、9 项 P1、3 项 P2），按 **WP1 → WP2 → WP3 → WP4 → WP5 → WP6** 顺序推进：
> - **WP1（`GAP-01`，P0）**：✅ **已闭环并通过红→绿与细节收口复测**（2026-12-15）：包含取消原文案保留与 Python `ValueError` 收窄断言，已重编 `build/full` 并通过 C++/Python 全量复验。
> - **WP2（`GAP-02/03/06/11/12`，P1）**：✅ **已闭环并通过双预设红→绿与 drain 排空收口复测**（2026-12-15）：`TaskStream::close()` 已统一为与 `ImageStream::close()` 一致的排空语义，已重编 `build/full` 与 `build/cpu-search` 并通过 C++/Python 复验。
> - **WP3（`GAP-10`，P1）**：✅ **已闭环并通过 `cpu-search` / `full` 双预设与独立安装复测**（2026-12-15）：Python 流式接口（`.stream()`、`FeatureStream`、`TaskStream`）、统一 `Encoder.load()`、后端开关标志、`.pyi` 存根及 `inferrt-benchmark` 安装已脱离 `INFERRT_BUILD_TENSORRT` 门控。
> - **WP4（`GAP-04/05/09`，P1/P2）**：✅ **已闭环并通过单测、真机模型与 C++ 基准复测**（2026-12-15）：已修复 `tools/benchmark_suites.py` 顺序依赖与仅查首项的 Parity 伪通过、空检测与 `--warmup 0` 崩溃、`cuda-ops-cpp` 折叠与伪误差、`gallery-cpu/gpu` 自查召回、`features` 合成/数据集失真，以及 Windows `peak_rss_mb` 截断与资源/精度解耦字段。
> - **WP5（`GAP-08/13`，P2）**：✅ **已闭环并通过 `cpu-search` / `full` 双预设与真机模型复测**（2026-12-15）：新增零第三方依赖 `irt::ExecutionSummary` 与 `formatExecutionSummary()`，`Detector`/`Classifier`/`InstanceSegmenter`/`ImageFeatureEncoder` 及 Python 暴露 `execution_summary` / `explain()`，`Task::explain()` 升级为四阶段 `[detect]`/`[crop]`/`[encode]`/`[search]` 诊断格式，并完成 `tools/benchmark_suites.py` 真值接入。
> - **WP6（`GAP-07`，P1）**：✅ **已闭环（M0–M4 Windows 单卡全绿，`1.0.0` 暂缓维持 `0.4.0`）**（2026-12-15）：已在 [architecture-review.md](architecture-review.md#ch7) §7 建账 `P0-1..P2-26` 共 95 项逐号闭环台账与 §7.1 放行总检（92 项 `代码修复`、3 项 `延后M5(0.4.0兼容期)`；M0–M4 91 项全部 `Passed`、`Open = 0`），完成 6 预设全量 CTest、8 组无并发 `inferrt-benchmark` 与两处条件测试漂移修复；因门禁 5（Linux CI / 多 GPU）与门禁 6（下游应用迁移与回滚演练）未满足，维持 `CMakeLists.txt` 版本 `0.4.0` 与旧底层类兼容窗口。
> - **RF1–RF6 收口修复（P0/P1，2026-12-16）**：✅ **已在 Windows 单卡闭环**（详见 [0.4.0-收口修复方案.md](0.4.0-收口修复方案.md)、[0.4.0-移除冗余摘要双检方案.md](0.4.0-移除冗余摘要双检方案.md) 与 [WORKLOG.md](../WORKLOG.md)）：完成 `TaskStream::close()` `CloseCoordinator` 并发收口（RF1）、已按新方案撤销加载期二次 `fileChecksum` 防替换校验（保留缓存/签名/懒加载所需的单次内容摘要）、`features` `batch_consistency_verified` 与恒置 `False` 的 `retrieval_quality_verified` 拆清（RF3）、`RoiFeatureEncoder::executionSummary()` / `benchmark_retrieval.py` 消除 `"unknown"` / `Task::explain()` `[encode]` `transfer=`（RF4）、Benchmark CLI 默认 `--output` 与文档可执行命令及断链清理（RF5），以及单卡 `index`/`features` 横向补跑与加速口径诚实校准（RF6）；仍维持 `0.4.0`，Linux CI/多卡与下游迁移/回滚继续留待门禁 5–6。

---

## 0. 执行 Agent 速览与硬性红线

接手实施的 Agent 开始前必须遵守以下工程约束（与 [AGENTS.md](../AGENTS.md) 保持一致）：

1. **环境固定**：
   - Python 解释器：`D:/Software/anaconda3/envs/py312/python.exe`（与 `build/full/CMakeCache.txt` 一致）。
   - 已有隔离构建目录：`build/core-only`、`build/cpu-vision`、`build/cpu-ort`、`build/cpu-openvino`、`build/cpu-search`、`build/full`（按 [CMakePresets.json](../CMakePresets.json) 管理，禁止共享同一构建目录）。
   - 本机实测模型参考：`F:/models/yolov8/yolov8n/yolov8n.engine`、`F:/models/dinov3/dinov3_vits16.wts`、`D:/Models`（严禁原地修改模型或 `assets/数据/` 原始标注资产）。
2. **TDD 红→绿纪律**：每个 WP 必须**先通过公开接口或回归测试复现失败**，留存失败证据后再改生产代码并复测通过。禁止用“捕获异常但不检查是否抛出”的弱断言糊弄测试。
3. **公共头与依赖红线**：
   - `src/core`、`src/ops` 保持纯 CPU、零 OpenCV/CUDA 依赖；
   - 公共头禁止泄漏 `NvInfer`、`priv/`、`faiss/` 或 ISA 头文件；
   - 每次修改 C++ 公共头或 CMake 后必须跑 `tools/quality_gates.py` 与 `tools/build_docs.py --check-sync`。
4. **范围与版本红线**：
   - 本轮（WP1–WP6）**保持 `CMakeLists.txt` 版本为 `0.4.0`**，**不删除** `ShapeModel` / `NccModel` / `MetrologyModel` / `RoiSearch` / `ImageSearch` / 旧 `cvcuda::IOperator`；
   - 禁止新建 `PROGRESS.md` / `STATUS.md` 等第二份进度文件；每完成一个 WP 且改动了非 `.md` 文件时，将目标、状态、实测命令证据和下一步按最新在前追加到根目录 [WORKLOG.md](../WORKLOG.md)。
   - 未运行的平台（如 Linux）或因环境缺失跳过的测试必须单列为 `Skipped-Env` / `未验证`，**禁止计作通过**。
   - 若环境存在 AOCI 服务则在全部受管对象稳定后执行一次收尾维护；若无 AOCI 服务或 `.mcp.json`，在 `WORKLOG.md` 如实注明未维护索引。

---

## 1. 综合审查背景与阶段符合性评估

### 1.1 审查范围、提交映射与口径（整合自 `6.3-分析.md`）

以 [重构方案.md](重构方案.md) 为验收依据，对照 [architecture-review.md](architecture-review.md)（95 项审查意见）与 [WORKLOG.md](../WORKLOG.md)。核心变更审查基线为 `7165792...e23cdc2`（共 11 个提交，涉及 263 个文件，新增 12,721 行、删除 3,621 行，并结合 Neon 对当前工作树的源码直读复核）：

- **口径区分**：
  - **6.3 实测**：在 `6.3-分析.md` 审查中于 Windows Release + py312 + RTX 4060 真实执行并观察到的结果；
  - **源码核实**：本次与 `6.3-分析.md` 通过直接阅读源码调用链确认的实现与缺陷；
  - **历史账本记录**：来自 `WORKLOG.md` 2026-12-15 及此前条目（含四预设 CTest 通过、完整构建 C++ 6,542 passed / 680 skipped、Python 319 passed / 53 skipped、CPU `RoIAlign` 9.58–9.80x 加速、Python CUDA `NMS()` 1.19x / `alloc_delta=0`、`PyModel.infer` 1.24x / `alloc_delta=0`、安装重定位及运行库闭包），跳过项不计通过，不能替代完整发布矩阵。
- 未跟踪资产 `assets/数据/形状匹配/` 与 `启动mcp.bat` 不纳入代码提交范围。

| 提交 | 主要变化 | 审查判断 |
| --- | --- | --- |
| `9d79d34` | `RawBytes`、错误检查、内部缓存工具 | 符合基础数据契约方向 |
| `6af798a` | `RoIAlign`、AVX2 内核隔离、公共头收口 | 符合性能与依赖边界要求 |
| `6797ea9` | 量具失败观测、几何数值校验、粗层掩膜 | 符合独立测量结果设计 |
| `87e97c2` | 半开 `Rect2f`、CPU/GPU 会话、用户域模型缓存 | 符合原生数据契约 |
| `c2209f2` | `RegionGallery`、共享刚体模板、LRU | **存在 P0：严格构建在抛错前已发布部分新代** |
| `d85f991` | `ImageGallery`、`RoiGallery`、索引载荷校验 | 符合统一图库方向；需补 `Snapshot` 句柄供组合任务固定版本 |
| `1ce0dbd` | CPU Engine、独立 `InferRT::task` | 分层合理；**存在并发 `close()` UB、取消误报、拒收前 clone 与未固定快照** |
| `c56fd13` | Python 扩展拆分、DLPack、设备暂存复用 | 复用方向正确；**Python 侧流式接口与基准安装仍被 `INFERRT_BUILD_TENSORRT` 门控** |
| `bdd1e17` | 构建打包门禁、8 组 `inferrt-benchmark` | **存在多处伪通过、空检测/零预热崩溃及指标口径失真** |
| `4638013` | 手册、迁移、回滚契约 | 符合交付方向，仍需 Linux 与真实下游实操验证 |
| `e23cdc2` | AOCI 索引与基线同步 | 已提交，无 AOCI 服务时未独立核验 |

### 1.2 M0–M5 与治理维度符合性总表

| 阶段 / 维度 | 方案核心要求 | 当前已有成果 | 尚需满足的阻断门槛 | 当前判定 |
| --- | --- | --- | --- | --- |
| **M0 基线与可靠性（28 项）** | 消除崩溃、错误复用、半成品发布与调度/数值缺陷，95 项逐号留证 | 分代存储、内容校验、NHWC/RawBytes 拆分、大量数值/缓存修复与回归已落地；WP1（`GAP-01`）与 WP2（`GAP-02/03/11`）已闭环 | **已补充 95 项逐号闭环台账（Windows 单卡全绿；Linux `check_disk_full`/`check_ext4_recovery` 待门禁 5）** | **已闭环（Windows 单卡；Linux 待门禁 5）** |
| **M1 原生图像与传统视觉（10 项）** | `cv::Mat`/`np.ndarray` 原生输入、模板/量具独立结果、纯 CPU 消费与真实基准 | `vision.hpp` 落地全部定位/量具/`Inspection`；纯 CPU 视觉与 `inferrt-benchmark` 已独立安装包外消费 | **已补充 `P0-15`/`P1-*` 锚点及 50 查询（716 对）`match` 洁净基准归档** | **已闭环** |
| **M2 模型能力与统一执行（18 项）** | 统一执行与强类型任务，同步/批量/异步与跨语言输出一致 | `Detector`/`Classifier`/`InstanceSegmenter`/`Encoder`/`Segmenter`/`Task` 与 CPU `engine`/`task` 已落地；WP2–WP5 完成契约、`.stream()` 与 `ExecutionSummary` 收口 | **已逐号核销并归档；双 GPU `UsesMultipleDevicesWhenAvailable` 在单卡环境跳过** | **已闭环（单卡全绿；双 GPU 待门禁 5）** |
| **M3 图库、缓存与构建（17 项）** | 不可变快照、失败保旧代、A/B/A 独立查询、无 CUDA 消费 CPU 检索 | `FlatGalleryStore` 统一 `ImageGallery`/`RoiGallery`、`IndexGeneration` 分代、六预设配置与重定位、Sphinx 手册与质量门禁均已通过 | **已逐号核销；Linux CI 预设待门禁 5 执行** | **已闭环（Windows 全绿；Linux CI 待门禁 5）** |
| **M4 性能与开发者交付（18 项）** | 8 组基准、同条件优化对照、执行计划解释、诊断与资源监测 | 视觉重放、`RoiEncoder::trace`、WP4 基准修复及 WP5 四阶段 `Task::explain()` / `execution_summary` 已落地 | **已归档无并发 8 组 `inferrt-benchmark` 洁净基线（全部 `failures == {}`）** | **已闭环** |
| **M5 清理与正式发布（4 项）** | 删旧入口、下游迁移、Linux/多卡/重定位/回滚演练、升版 `1.0.0` | 已清理 `P2-21` 死 CMake/头文件，在 `public_contracts.md` 固化 `0.4.0` 迁移与回滚契约 | 仍为 `0.4.0`，旧底层类（`P2-4`/`P2-5`/`P2-25`）未删；门禁 5（Linux/多 GPU）与门禁 6（真实下游去兼容迁移与回滚）未完成 | **明确延期（阻塞 `1.0.0`，维持 `0.4.0`）** |
| **第六章 Agent 规则与 Hook** | 重构 `AGENTS.md`、`-z` 解析、仅认根 `WORKLOG.md`、纯 `.md` 豁免 | `AGENTS.md`（151 行）与 `.codex/hooks/worklog_reminder.py`（101 行）已完整落地 | 仅需维持测试回归 | **已达标** |

### 1.3 `6.3-分析.md` 实测复现记录（基准对照基线）

环境：Windows Release、`build/full`、`D:/Software/anaconda3/envs/py312/python.exe`、RTX 4060、本机 `F:/models/yolov8/yolov8n/yolov8n.engine`。

```powershell
$python = 'D:/Software/anaconda3/envs/py312/python.exe'
$out = Join-Path $env:TEMP ([guid]::NewGuid().ToString())
& $python -B -m pytest -p no:cacheprovider -q tests/tools/test_benchmark_suites.py

& $python -B tools/inferrt-benchmark runtime `
  --inferrt-build-dir build/full --task detector --model yolov8n `
  --weights F:/models/yolov8/yolov8n/yolov8n.engine `
  --methods batch,direct --batch-size 1 --warmup 1 --repeats 1 --output $out
Get-Content (Join-Path $out 'runtime.json')

& $python -B tools/inferrt-benchmark image `
  --inferrt-build-dir build/full --methods inferrt-integral `
  --warmup 0 --repeats 1 --output $out
Get-Content (Join-Path $out 'image.json')
```

实测观察（WP4 实施前必先复现的红灯基线）：
- `tests/tools/test_benchmark_suites.py`：`6 passed`，未覆盖下面两项故障；
- `runtime`：`batch` 无参考输出却报 `parity_ok=true`、`max_abs_diff=0.0`；`direct` 对空检测数组报 `zero-size array to reduction operation maximum which has no identity`，退出码 `1`；
- `image`：`inferrt-integral` 在 `--warmup 0` 报 `cannot access local variable 'got' where it is not associated with a value`。

---

## 2. 统一缺陷与缺口总账（`GAP-01` ~ `GAP-13`）

| 编号 | 级别 | 来源 | 精确源码位置 | 问题描述与方案违背点 | 归属 WP | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| **GAP-01** | **P0** | 6.3 + Neon 核实 | `src/features/priv/dino/DinoEngine.cpp:427,483-487`<br>`src/features/priv/dino/DinoIndexStore.cpp:615`<br>`src/features/RegionGallery.cpp:42-45` | `RegionGallery::build` 混合有效与损坏图重建时，先调用 `writer.finish()` → `generation_->publish()` 切换活动代指针，随后才检查 `ready_with_errors` 并抛异常，违背“重建失败保留可用旧代”（方案 §3.5 / L381）。 | **WP1** | **已闭环** |
| **GAP-02** | **P1** | 6.3 + Neon 核实 | `src/task/TaskStream.cpp:133-154`<br>`src/python/PyImageStream.hpp:56` | `TaskStream::close()` 在互斥区内设 `closed=true`，但第二并发调用者见 `worker.joinable()` 仍会穿出并在锁外与第一调用者同时调 `stream.close()` 与 `worker.join()`，触发 UB；Python `close()` 释放 GIL 放大该竞态。 | **WP2** | **已闭环** |
| **GAP-03** | **P1** | 6.3 + Neon 核实 | `tests/task/TestTask.cpp:351-374` | 取消和截止时间测试忽略 `cancel()` 返回值且 `try { req.result(); } catch (...)` 无失败断言，请求正常返回也会静默通过。 | **WP2** | **已闭环** |
| **GAP-04** | **P1** | 6.3 + Neon 核实 | `tools/benchmark_suites.py`、`tests/tools/test_benchmark_suites.py` | `run_runtime` 仅在 `direct` 建 `ref_output`，先跑 `batch`/`stream` 伪报 `parity_ok=True`；`batch`/`stream` 仅比 `encoder` 首项，忽略 `classifier`/`detector`；空检测 `np.max` 崩溃；`engine-cpp` 退出 0 即硬填 `parity_ok=True`。 | **WP4** | **已闭环**（2026-12-15，顺序无关基准、全样本 Parity、空检测判空、`engine-cpp` 标 `not_verified`） |
| **GAP-05** | **P1** | 6.3 + Neon 核实 | `tools/benchmark_suites.py`、`tests/tools/test_benchmark_suites.py` | `gallery-cpu/gpu` 用首图查自己充当 `recall_at_k`；`features` 仅随机图缺真实检索质量与一致性；`cuda-ops-cpp` 硬填 `max_abs_error=0.0` 并混聚不同 op 耗时；`compute_precision` 混入 runtime/backend/explain 字符串；缺显存/锁页内存/分配统计。 | **WP4** | **已闭环**（2026-12-15，WP4 完成多查询/数据集/拆项与解耦字段；WP5 已将 `execution_summary` 真实设备/精度/workspace 接入 `run_runtime` 与 `run_features`） |
| **GAP-06** | **P1** | 6.3 + Neon 核实 | `src/task/TaskStream.cpp:112-118`<br>`src/task/Task.cpp:134`<br>`src/search/priv/FlatGalleryCore.hpp:224` | 组合请求 `submit()` 时未固定图库快照，直到 `retrieve()` 才调 `active.load()`，检测期间换库会改变在途请求所用版本（方案 §3.5 / L381）。 | **WP2** | **已闭环** |
| **GAP-07** | **P1** | 6.3 + Neon 核实 | `docs/architecture-review.md` §7<br>`WORKLOG.md` | 95 项审计缺乏逐编号（`P0-1..P2-26`）的处置方式、回归用例锚点与实测状态核销台账（方案 §5 / L486）。 | **WP6** | **Closed（已建 95 项逐号台账 + §7.1 总检；`1.0.0` 暂缓）** |
| **GAP-08** | **P2** | 6.3 + Neon 核实 | `src/task/Task.cpp`、`tests/task/TestTask.cpp`、`tests/python/test_detector.py` | `Task::explain()` 仅输出检测输入尺寸、编码器名/特征/运行时/最大批及 `flat IP top_k`，缺少实际设备、执行精度、数据传输、缓存复用依据、工作区需求与资源预算（方案 §2.6 / L254）。 | **WP5** | **已闭环**（2026-12-15，输出 `[detect]`/`[crop]`/`[encode]`/`[search]` 四阶段摘要及真实精度/设备/传输/缓存/工作区/图库后端信息） |
| **GAP-09** | **P2** | 6.3 + Neon 核实 | `tools/benchmark_suites.py`、`tests/tools/test_benchmark_suites.py` | `run_image` 中 `inferrt-integral` 仅在预热循环内赋值 `got`，`--warmup 0` 时计算 `max_err` 抛出 `UnboundLocalError`。 | **WP4** | **已闭环**（2026-12-15，预热前计算核验并记录 `accuracy_verified`） |
| **GAP-10** | **P1** | **Neon 新增** | `src/python/CMakeLists.txt`<br>`src/python/PyImageTasks.hpp`<br>`src/python/PyEncoder.cpp`<br>`src/python/PyRoiGallery.cpp`<br>`src/python/__init__.py.in` | C++ `inferrt_engine`/`inferrt_task` 已脱离 TRT/CUDA 支持纯 CPU 构建，但 Python 层所有 `.stream()`、`TaskStream`、统一 `Encoder.load()` 签名及 `inferrt-benchmark` 安装仍被 `INFERRT_BUILD_TENSORRT` 门控，导致纯 CPU Python 与 C++ 能力分裂（违背方案 §2.6 / M1 / M2 / M3）。 | **WP3** | **已闭环** |
| **GAP-11** | **P1** | **Neon 新增** | `src/task/TaskStream.cpp:40-44,104-112,133-154` | ① `submit()` 在检查 `closed` 与 `max_inflight` 前即执行 `image.clone()`，背压/关闭拒收时白耗整帧拷贝；② `TaskRequest::cancel()` 对已完成请求首次调用仍误返 `true`；③ `close()` 对已入队未检索条目的排空语义未对齐 `ImageStream::close()`。 | **WP2** | **已闭环** |
| **GAP-12** | **P1** | **Neon 新增** | `src/search/include/inferrt/search/RoiGallery.hpp`<br>`src/search/include/inferrt/search/ImageGallery.hpp`<br>`src/search/priv/FlatGalleryCore.hpp` | `FlatGalleryStore` 内部已有不可变原子快照 `std::shared_ptr<const FlatGallerySnapshot>`，但 `RoiGallery`/`ImageGallery` 未公开只读 `Snapshot` 句柄及绑定快照的 `searchBatch`，阻断 `GAP-06` 的干净实现。 | **WP2** | **已闭环** |
| **GAP-13** | **P2** | **Neon 新增** | `ExecutionContract.hpp`、`Detector.hpp`、`Classifier.hpp`、`InstanceSegmenter.hpp`、`ImageFeatureEncoder.hpp`、`ImageSession.hpp`、`PyExecutionSummary.hpp` | `Detector`/`Classifier`/`InstanceSegmenter` 仅暴露 `inputSize()`，未暴露运行设备、请求/实测精度、预处理域、缓存来源与会话工作区字节（`ImagePlan::caps.session_device_memory_bytes` 已有），直接制约 `Task::explain()`（`GAP-08`）与基准精度真实采集（`GAP-05`）。 | **WP5** | **已闭环**（2026-12-15，C++ 公开 `executionSummary()`/`explain()`，Python 暴露 `execution_summary`/`explain()`，并与 `benchmark_suites.py` 联动） |

---

## 3. WP1–WP6 可立即上手的详细执行方案

---

### WP1（P0）：修复 DINO 严格建库失败提前发布，守住“失败保旧代”底线 【状态：✅ 已闭环】

> **核查记录（2026-12-15）**：`DinoOperationControl::allow_partial_failures`、`DinoEngine.cpp` 三重守卫（含 `INVALID_OPERATION` 取消原文案保留）、`RegionGallery::Impl::create` 严格模式、C++ 合成/真权重单测（52 passed / 2 env-skipped）与 `ctest inferrt_test_features`（1/1 passed）及 Python 跨进程回归（`test_dino_gallery.py` 6 passed / 0 skipped，含 `pytest.raises(ValueError)` 收窄断言）、手册更新与门禁均已重编复验通过。

- **对应缺口**：`GAP-01`（方案 §3.5 / M0 / M3）。
- **涉及文件**：
  - 修改：`src/features/include/inferrt/features/DinoRegionSearch.hpp`、`src/features/priv/dino/DinoEngine.cpp`、`src/features/RegionGallery.cpp`
  - 新增测试：`tests/features/TestDinoRegionSearch.cpp`、`tests/python/test_dino_gallery.py`
  - 禁止改动：`src/features/priv/dino/DinoIndexStore.cpp` 的 `CURRENT` 原子切换协议本身（`writer.abort()` 已通过 `generation_.reset()` 释放未发布暂存）；禁止改动 `samples/features/dino_region_search/SampleDinoRegionSearch.cpp` 既有的容忍部分坏图行为。

#### 3.1.1 精确设计与契约

1. **在 `DinoOperationControl` 增加显式失败策略字段**（`src/features/include/inferrt/features/DinoRegionSearch.hpp:35`）：
   ```cpp
   struct DinoOperationControl
   {
       std::function<bool()> cancelled{};
       /// true: 保留旧静态建库行为，跳过单图解码/参数错误并继续发布其余图片（report.ready_with_errors=true）；
       /// false: 严格事务模式，任一图片失败立即 abort 且绝不调用 publish()，保持旧代不变。
       bool                  allow_partial_failures{true};
   };
   ```
   > **为什么默认 `true`**：保持现有静态 `DinoRegionSearch::build` 与 `inferrt_sample_dino_region_search` CLI 的默认容错语义不被意外破坏，同时让 `RegionGallery::build` 显式要求 `allow_partial_failures = false`。

2. **在 `dinoBuildItemsWithViewExtractor` 提前截断并守卫 `writer.finish()`**（`src/features/priv/dino/DinoEngine.cpp`）：
   - 在单图 `catch (const irt::Exception &error)`（约第 420–430 行）：
     ```cpp
     catch (const irt::Exception &error)
     {
         const bool recoverable_input = (error.code() == irt::Status::ERROR_INVALID_ARGUMENT
                                         || error.code() == irt::Status::ERROR_NOT_IMPLEMENTED);
         if (!recoverable_input || !control.allow_partial_failures)
         {
             writer.abort();
             throw irt::Exception(error.code(), "Failed to index gallery image '%s' (id=%lld): %s",
                                  dinoPathToUtf8(item.image_path).c_str(),
                                  static_cast<long long>(item.image_id), error.what());
         }
         report.failed_files.push_back(dinoPathToUtf8(fs::absolute(item.image_path).lexically_normal()));
         report.messages.push_back(std::string("failed: ") + dinoPathToUtf8(item.image_path.filename()) + " -> "
                                   + error.what());
     }
     ```
   - 在 `writer.finish()` 之前（约第 480 行前）增加二次防线：
     ```cpp
     if (!control.allow_partial_failures && !report.failed_files.empty())
     {
         writer.abort();
         throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                              "Aborting strict gallery build: %zu failed images", report.failed_files.size());
     }
     ```
   - **关键不变量**：当 `allow_partial_failures == false` 且存在任意坏图时，`writer.finish()` 与 `generation_->publish()` **绝对不可达**。

3. **清理 `RegionGallery::Impl::create` 的事后抛错**（`src/features/RegionGallery.cpp:36-46`）：
   ```cpp
   if (rebuild)
   {
       std::vector<DinoImageItem> items;
       items.reserve(impl->images.size());
       for (const auto &[id, path] : impl->images)
           items.push_back({id, path});
       DinoOperationControl control;
       control.allow_partial_failures = false;
       (void)DinoRegionSearch::build(items, config, index_dir, {}, control);
   }
   ```
   删除原先误导性的 `if (report.ready_with_errors) throw Exception(..., "Published partial gallery ...")`。

#### 3.1.2 TDD 实施与验证

1. **先写红灯测试**：
   - C++（`tests/features/TestDinoRegionSearch.cpp`）：新增 `StrictBuildFailurePreservesPreviousPublishedGeneration`：
     - 使用临时目录 `index_dir` 与 `dinoBuildItemsWithViewExtractor`（提供轻量合成 view extractor，无需真实权重即可单测，再补一个真权重测试），先用 2 张合法图构建 G1，读取 `CURRENT` 指向与 `DinoIndexReader` 的 `images()`（断言 2 张图）。
     - 构造混合列表 `[合法图1, 不存在/损坏字节图2]`，设置 `control.allow_partial_failures = false` 调用构建，断言抛出 `irt::Exception`。
     - 重新用 `DinoIndexReader(index_dir)` 打开，断言 `CURRENT` 文件内容与 G1 字节一致、`images()` 仍为原 2 张图、无遗留损坏活动代。
     - 对照验证 `allow_partial_failures = true` 时仍可发布 1 张图且 `report.ready_with_errors == true`。
   - Python 集成（`tests/python/test_dino_gallery.py`）：新增 `test_region_gallery_failed_rebuild_preserves_previous_generation_across_process`：
     - 用 `shape2.jpg` + `bus.jpg` 构建 `index`（G1），记录 `CURRENT` 内容与一次 `find()` 基准结果。
     - 创建损坏图片 `corrupt.jpg`（写入随机无效字节），调用 `irt.RegionGallery.build(weights, profile, {1: shape2, 2: corrupt}, index)`，断言抛出异常。
     - 启动独立 `subprocess.run([sys.executable, ...])` 新进程调用 `irt.RegionGallery.open(weights, profile, {1: shape2, 2: bus}, index)`，断言 `CURRENT` 未变、条目与基准 `find()` 结果完全一致。
2. **验证命令**：
   ```powershell
   cmake --build build/full --config Release --target inferrt_features inferrt_test_features inferrt_model_py
   & build/full/bin/inferrt_test_features.exe --gtest_filter="*DinoRegion*StrictBuild*:*DinoRegion*"
   & 'D:/Software/anaconda3/envs/py312/python.exe' -B -m pytest tests/python/test_dino_gallery.py --inferrt-build-dir=build/full --inferrt-strict-skips -v
   ```
3. **DoD**：红灯先复现旧代码“抛错后 `CURRENT` 已指向新代”；修复后 C++ 与跨进程 Python 测试全绿；`quality_gates.py` 0 findings。

---

### WP2（P1）：修复 `TaskStream` 并发关闭、取消状态机、准入克隆与组合请求快照固定 【状态：✅ 已闭环】

> **核查记录（2026-12-15）**：`RoiGallery`/`ImageGallery` `Snapshot` 句柄、`Task` 提交期快照固定与同代微批、`CloseState` 唯一关闭者、`RequestLifecycle` 原子取消机、`ReserveGuard` 先准入后锁外克隆均已落地。
> **复核修正（排空竞态，已复测全绿）**：初版按旧说明在 `stop_requested` 置位后将队列中未开始 `retrieve()` 的条目直接以 `INVALID_OPERATION` 失败，这与 `InferenceEngine::shutdown()` / `ImageStream::close()` 的排空（drain）契约以及 `with task.stream(): req = stream.submit(img)` 用法存在线程调度竞态。修正为**排空所有已接受且未取消、未超时的请求**并收紧 C++/Python 断言后，已重编并实测通过 `build/full` CTest（`inferrt_test_features/search/engine/task` 4/4 passed）、`build/cpu-search`（`inferrt_test_task.exe` 7/7 passed，CTest 1/1 passed）及 Python 回归（19 passed / 0 failed / 0 skipped）。

- **对应缺口**：`GAP-02`、`GAP-03`、`GAP-06`、`GAP-11`、`GAP-12`（方案 §2.6 / §3.3 / §3.5 / M0 / M2 / M3）。
- **涉及文件**：
  - 修改：`src/search/priv/FlatGalleryCore.hpp`、`src/search/include/inferrt/search/RoiGallery.hpp`、`src/search/priv/RoiSearchImpl.cpp`、`src/search/include/inferrt/search/ImageGallery.hpp`、`src/search/ImageGallery.cpp`
  - 修改：`src/task/include/inferrt/task/Task.hpp`、`src/task/Task.cpp`、`src/task/TaskStream.cpp`
  - 修改测试：`tests/task/TestTask.cpp`、`tests/search/TestRoiSearch.cpp`（或新增快照测试）、`tests/python/` 流式测试

#### 3.2.1 精确设计与契约

##### A. 图库不可变 `Snapshot` 句柄（`GAP-12`）

1. **`FlatGalleryCore.hpp`**：
   - 将 `searchBatch` 拆成两层：
     ```cpp
     template<class Result>
     std::vector<std::vector<Result>> searchBatchOnSnapshot(
         const std::shared_ptr<const FlatGallerySnapshot> &snap,
         std::span<const cv::Mat> samples, int top_k) const
     {
         if (!snap || top_k <= 0)
             throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected valid gallery snapshot and positive top_k");
         std::vector<std::vector<Result>> results;
         if (samples.empty())
             return results;
         auto rows = encoder->extractBatch(samples);
         if (rows.size() != checkedSizeMul(samples.size(), size_t(snap->flat.d), "Gallery batch")
             || !std::all_of(rows.begin(), rows.end(), [](float x) { return std::isfinite(x); }))
             throw Exception(Status::INVALID_OPERATION, "Invalid query batch");
         results.reserve(samples.size());
         for (size_t i = 0; i < samples.size(); ++i)
             results.push_back(toSearchResults<Result>(snap->search(rows.data() + i * snap->flat.d, top_k)));
         return results;
     }
     ```
   - 现有 `searchBatch(samples, top_k)` 直接委托 `searchBatchOnSnapshot(active.load(), samples, top_k)`。

2. **`RoiGallery.hpp` 与 `ImageGallery.hpp`**（严格保持 ABI 与公共头洁净，不暴露 `faiss` 或 `priv` 类型）：
   ```cpp
   class INFERRT_SEARCH_API RoiGallery
   {
   public:
       class Snapshot
       {
           friend class RoiGallery;
           std::shared_ptr<const void> data_;
           size_t                      size_{0};
           const void                 *owner_{nullptr};
       public:
           Snapshot() = default;
           [[nodiscard]] size_t      size() const noexcept { return size_; }
           [[nodiscard]] bool        empty() const noexcept { return size_ == 0U; }
           [[nodiscard]] const void *generationId() const noexcept { return data_.get(); }
       };
       ...
       [[nodiscard]] Snapshot snapshot() const noexcept;
       std::vector<std::vector<RoiSearchResult>> searchBatch(
           const Snapshot &snapshot, std::span<const cv::Mat> samples, int top_k = 5) const;
   };
   ```
   - `searchBatch(const Snapshot&, ...)` 必须校验 `snapshot.owner_ == impl_.get()` 且 `snapshot.data_ != nullptr`，防止误传其他图库的快照，再 `std::static_pointer_cast<const priv::FlatGallerySnapshot>(snapshot.data_)` 执行检索。
   - `ImageGallery` 保持完全对称的 `Snapshot`、`snapshot()` 与 `searchBatch(const Snapshot&, ...)`。

3. **`Task.hpp` & `Task.cpp`**（`GAP-06`）：
   - 在 `Task` 增加：
     ```cpp
     [[nodiscard]] search::RoiGallery::Snapshot gallerySnapshot() const;
     std::vector<Result> retrieve(std::span<const cv::Mat> frames, std::vector<Detections> detections,
                                  const search::RoiGallery::Snapshot &snapshot) const;
     ```
   - `Task::runBatch(frames)` 在入口即执行 `auto snap = gallerySnapshot();`，然后 `return retrieve(frames, state_->detector->detectBatch(frames), snap);`（同步批处理整批固定同一快照）。
   - 旧重载 `Task::retrieve(frames, detections)` 转发至 `retrieve(frames, std::move(detections), gallerySnapshot())`。

##### B. `TaskStream` 并发关闭、原子取消、先准入后克隆与快照微批（`GAP-02`, `GAP-03`, `GAP-11`）

1. **`TaskRequest::State` 原子终态机**（消除 `cancel()` 对已完成请求误返 `true` 且保证每请求严格只交付一次）：
   ```cpp
   enum class RequestLifecycle : uint8_t
   {
       Active    = 0,
       Cancelled = 1,
       Completed = 2,
   };

   struct TaskRequest::State
   {
       engine::ImageRequest<Detections>      detection;
       std::shared_future<Task::Result>      future;
       std::shared_ptr<std::atomic<uint8_t>> lifecycle;
   };

   bool TaskRequest::cancel() const
   {
       uint8_t expected = static_cast<uint8_t>(RequestLifecycle::Active);
       if (!state_->lifecycle->compare_exchange_strong(
               expected, static_cast<uint8_t>(RequestLifecycle::Cancelled), std::memory_order_acq_rel))
       {
           return false; // 已完成或已被取消，绝不误报 true
       }
       (void)state_->detection.cancel();
       return true;
   }
   ```
   - `workerLoop` 交付辅助函数：
     ```cpp
     static void completeValue(WorkItem &item, Task::Result &&value) noexcept
     {
         uint8_t expected = static_cast<uint8_t>(RequestLifecycle::Active);
         if (item.lifecycle->compare_exchange_strong(
                 expected, static_cast<uint8_t>(RequestLifecycle::Completed), std::memory_order_acq_rel))
         {
             try { item.promise.set_value(std::move(value)); } catch (...) {}
             return;
         }
         failItem(item, std::make_exception_ptr(Exception(Status::INVALID_OPERATION, "Task cancelled")));
     }

     static void failItem(WorkItem &item, std::exception_ptr ex) noexcept
     {
         uint8_t expected = static_cast<uint8_t>(RequestLifecycle::Active);
         (void)item.lifecycle->compare_exchange_strong(
             expected, static_cast<uint8_t>(RequestLifecycle::Completed), std::memory_order_acq_rel);
         try { item.promise.set_exception(std::move(ex)); } catch (...) {}
     }
     ```
   - 说明：若检测阶段因取消/超时抛错进入 `catch`，`failItem` 把 `lifecycle` 从 `Active` 置为 `Completed`（若原本已被 `cancel()` 置为 `Cancelled` 则保持 `Cancelled`），此后任何晚到的 `cancel()` 都返回 `false`。

2. **`submit()` 先准入、锁快照、后克隆**（`GAP-06`, `GAP-11`）：
   ```cpp
   // 1. 参数校验（无锁无分配）
   if (image.empty() || image.dims != 2 || image.type() != CV_8UC3) ...
   if (deadline.count() < 0 || ...) ...

   // 2. 加锁准入预占 + 锁定提交期图库快照
   search::RoiGallery::Snapshot snapshot;
   {
       std::lock_guard lock(mutex);
       if (close_state != CloseState::Open)
           throw Exception(Status::INVALID_OPERATION, "Task stream is closed");
       std::erase_if(inflight, [](const TaskRequest &r) { return r.done(); });
       if (inflight.size() + reserved_inflight >= limit)
           throw Exception(Status::NOT_READY, "Task stream reached max_inflight");
       ++reserved_inflight;
       snapshot = task.gallerySnapshot();
   }
   struct ReserveGuard {
       Impl *self;
       bool  active{true};
       ~ReserveGuard() {
           if (active) {
               std::lock_guard lock(self->mutex);
               --self->reserved_inflight;
           }
       }
   } guard{this};

   // 3. 锁外执行深拷贝（不阻塞并发读取与关闭）
   auto frame = std::make_shared<const cv::Mat>(image.clone());
   auto lifecycle = std::make_shared<std::atomic<uint8_t>>(static_cast<uint8_t>(RequestLifecycle::Active));
   auto work = std::make_shared<WorkItem>();
   work->frame     = std::move(frame);
   work->lifecycle = lifecycle;
   work->snapshot  = std::move(snapshot);
   work->start     = std::chrono::steady_clock::now();
   work->deadline  = deadline;
   auto future     = work->promise.get_future().share();

   // 4. 再次加锁复核关闭状态并入队
   std::lock_guard lock(mutex);
   if (close_state != CloseState::Open)
       throw Exception(Status::INVALID_OPERATION, "Task stream is closed");
   auto detection = stream.submit(*work->frame, deadline);
   work->detection.emplace(detection);
   auto request = TaskRequest(std::make_shared<TaskRequest::State>(
       std::move(detection), std::move(future), std::move(lifecycle)));
   work_queue.push_back(std::move(work));
   inflight.push_back(request);
   --reserved_inflight;
   guard.active = false;
   cv.notify_one();
   return request;
   ```
   > **注意**：`WorkItem` 需持有 `search::RoiGallery::Snapshot snapshot;`。`workerLoop` 微批合批循环（原 `TaskStream.cpp:278`）增加同代条件：
   > `work_queue.front()->snapshot.generationId() == items.front()->snapshot.generationId()`，并且 `task.retrieve(frames, std::move(dets), batch_snapshot)` 传入该批共同的快照！

3. **唯一关闭者模式（消除并发 `close()` UB）**（`GAP-02`）：
   ```cpp
   enum class CloseState : uint8_t { Open, Closing, Closed };
   // 成员：CloseState close_state{CloseState::Open}; std::condition_variable close_cv;

   void close()
   {
       {
           std::unique_lock lock(mutex);
           if (close_state == CloseState::Closed)
               return;
           if (close_state == CloseState::Closing)
           {
               if (worker.get_id() == std::this_thread::get_id())
                   return;
               close_cv.wait(lock, [this] { return close_state == CloseState::Closed; });
               return;
           }
           if (worker.get_id() == std::this_thread::get_id())
               throw Exception(Status::INVALID_OPERATION, "Cannot close TaskStream from its own worker thread");
           close_state = CloseState::Closing;
       }
       // 仅唯一关闭者执行到此处
       stream.close();
       {
           std::lock_guard lock(mutex);
           stop_requested = true;
       }
       cv.notify_all();
       if (worker.joinable())
           worker.join();
       {
           std::lock_guard lock(mutex);
           inflight.clear();
           close_state = CloseState::Closed;
       }
       close_cv.notify_all();
   }
   ```
   - 同时明确关闭排空（drain）语义并在 `TaskStream.hpp` 注释声明：与 `InferenceEngine::shutdown()` / `ImageStream::close()` 保持一致，`close()` 停止接收新提交并等待 `stream.close()` 排空检测，随后 `workerLoop` 继续排空 `work_queue` 中所有已接受且未取消、未超时的待检索条目直至队列为空再退出（已取消项按 `INVALID_OPERATION` 交付，已超时项按 `NOT_READY` 交付），避免 `with task.stream(): req = stream.submit(img)` 出现线程调度竞态，保证每请求严格完成一次。

#### 3.2.2 TDD 实施与验证

在 `tests/task/TestTask.cpp` 新增并**先运行复现红灯**的 4 组确定性测试（并删除或重构原 351–374 行的弱断言）：

1. **`ConcurrentCloseFromMultipleThreadsIsSafeAndDeterministic`**：
   - 启动 `TaskStream(task, {.max_inflight = 8, .batch_size = 2})`，提交 6 个请求；
   - 使用 `std::latch start_latch(4)` 让 4 个线程同时调用 `stream.close()`（外层循环 15 次以增大并发碰撞概率）；
   - 断言全部 4 线程安全返回、`!stream.is_open()`、每个请求调用 `result()` 要么返回合法结果要么抛出 `irt::Exception`（无 `broken_promise`、无挂死）、关闭后提交必抛 `Status::INVALID_OPERATION`。
2. **`CancelAndDeadlineSemanticsAreDeterministic`**：
   - **完成先于取消**：提交 1 帧，等待 `r.result()` 成功后调用 `EXPECT_FALSE(r.cancel())`（当前代码会返回 `true` → 必红！）。
   - **取消先于完成**：创建 `max_inflight = 4, batch_size = 4, batch_wait = 500ms` 的流，提交 1 帧（在 `batch_wait` 窗口内被挂起）立即 `EXPECT_TRUE(r.cancel())`，二次调用 `EXPECT_FALSE(r.cancel())`，断言 `EXPECT_THROW((void)r.result(), irt::Exception)` 且错误码为 `Status::INVALID_OPERATION`（禁止允许正常返回）。
   - **截止时间先到**：提交带 `deadline = 1ms` 的请求（利用 `batch_wait = 200ms` 或饱和队列保证超时必触发），断言 `EXPECT_THROW((void)r.result(), irt::Exception)` 且错误码严格等于 `Status::NOT_READY`。
3. **`SubmitPinsGallerySnapshotAgainstConcurrentReload`**：
   - 创建图库 A（仅含红图 ID=101），保存到 `dir_a`；创建图库 B（仅含红图 ID=202，与红图同内容但 ID 不同），保存到 `dir_b`。
   - 加载 `dir_a` 启动 `TaskStream(task, {.max_inflight = 4, .batch_size = 4, .batch_wait = 150ms})`；
   - 提交 `req_a = stream.submit(red)`，紧接着在 `batch_wait` 窗口内调用 `gallery->load(dir_b)`，再提交 `req_b = stream.submit(red)`；
   - 断言 `req_a.result()[0].hits[0].roi_id == 101`（旧快照 A），`req_b.result()[0].hits[0].roi_id == 202`（新快照 B），且二者不跨代合批！
4. **`BackpressureRejectsWithoutHoldingOrCorruptingQueue`**：
   - `max_inflight = 1, batch_wait = 200ms`，提交第 1 帧后立即提交第 2 帧，断言抛 `Status::NOT_READY`；第 1 帧完成后再次提交第 3 帧成功（验证 `reserved_inflight` 无泄漏）。

**验证命令**：
```powershell
cmake --build build/cpu-search --config Release --target inferrt_search inferrt_task inferrt_test_task
& build/cpu-search/bin/inferrt_test_task.exe
cmake --build build/full --config Release --target inferrt_search inferrt_task inferrt_test_task inferrt_search_py
& build/full/bin/inferrt_test_task.exe
```
（并额外启动独立 Python 子进程验证多线程并发 `stream.close()` 后退出码严格为 `0`。）

---

### WP3（P1）：解除 Python 层对 `INFERRT_BUILD_TENSORRT` 的残留绑定，统一 CPU/GPU 契约 【状态：✅ 已闭环】

> **核查记录（2026-12-15）**：`src/python/CMakeLists.txt` 已以 `INFERRT_PYTHON_HAS_ENGINE` / `INFERRT_PYTHON_HAS_TASK` 与 `PYTHON_STREAMS` / `PYTHON_TASK_STREAM` 解耦流式绑定与 `inferrt-benchmark` 安装；`PyImageStream.hpp` 与 `PyImageTasks.hpp` 已抽出 `bindEngineStreamTypes()` / `bindBackendFlags()` 供 `inferrt_model_py` 与 `inferrt_image_py` 共享；`PyEncoder.cpp` 已合并 `Encoder.load()` 签名并同 `PyRoiGallery.cpp` 改用 `INFERRT_PYTHON_HAS_TASK` 门控；`_engine.pyi` 已与 `_streams.pyi` 分离 TRT 专有类；同时补齐 `tests/packaging/component_consumer/cpu_search.cpp` 对 `<inferrt/search/RoiGallery.hpp>` 的缺失包含。已在 `build/cpu-search`（CTest `13/13` 含 `inferrt_package_relocation`）、独立安装 `D:/tmp-inferrt-cpu-search`（严格 DLL 部署 `23` 文件、`inferrt-benchmark ops`、安装态 `test_image_stream.py` `9/9 passed`）与 `build/full`（`test_image_stream.py` + `test_classifier.py` `13/13`、`test_detector.py` `2/2`、`test_encoder.py` `8/8`、`tests/tools/` `55 passed`、`quality_gates.py` 0 findings、`build_docs.py --check-sync` 退出 0）全部验证通过。

- **对应缺口**：`GAP-10`（方案 §2.6 / M1 / M2 / M3）。
- **涉及文件**：
  - 修改：`src/python/CMakeLists.txt`、`src/python/__init__.py.in`、`src/python/PyImageTasks.cpp`、`src/python/PyImageTasks.hpp`、`src/python/PyEncoder.cpp`、`src/python/PyRoiGallery.cpp`、`src/python/_streams.pyi`、`src/python/_image_tasks.pyi`、`src/python/_task_stream.pyi`、`src/python/InferRTModelPybind.cpp`
  - 明确**不改**：`RegionMatcher` 仍维持 `#if INFERRT_BUILD_TENSORRT`（因为 `src/features/CMakeLists.txt:1-12` 在非 TRT 下不编译 `RegionMatcher.cpp` / `DinoFineMatch.cpp`），避免引入未定义符号链接失败。

#### 3.3.1 精确设计与契约

1. **`src/python/CMakeLists.txt` 解耦开关**：
   - 独立安装基准 CLI（不再藏在 `INFERRT_BUILD_TENSORRT` 内）：
     ```cmake
     set(benchmark_tools "${PROJECT_SOURCE_DIR}/tools")
     install(PROGRAMS "${benchmark_tools}/inferrt-benchmark" DESTINATION ${CMAKE_INSTALL_BINDIR})
     install(FILES "${benchmark_tools}/benchmark_match.py"
                   "${benchmark_tools}/benchmark_retrieval.py"
                   "${benchmark_tools}/benchmark_suites.py"
                   "${benchmark_tools}/evaluate_region_search.py"
             DESTINATION ${CMAKE_INSTALL_BINDIR})
     if(WIN32)
         install(PROGRAMS "${benchmark_tools}/inferrt-benchmark.cmd" DESTINATION ${CMAKE_INSTALL_BINDIR})
     endif()
     ```
   - 统一编译宏与包初始化变量：
     - 新增 `PYTHON_STREAMS`（`True` 当 `TARGET inferrt_engine`）、`PYTHON_TASK_STREAM`（`True` 当 `TARGET inferrt_task AND TARGET inferrt_search`）。
     - 在 `inferrt_model_py` 与 `inferrt_image_py` 上，只要 `TARGET inferrt_engine` 即附加 `target_compile_definitions(... PRIVATE INFERRT_PYTHON_HAS_ENGINE=1)`，只要 `TARGET inferrt_task` 即附加 `INFERRT_PYTHON_HAS_TASK=1`，并安装 `_streams.pyi`。
     - 在 `inferrt_search_py` 上，只要 `TARGET inferrt_task` 即附加 `INFERRT_PYTHON_HAS_TASK=1` 并安装 `_task_stream.pyi`（不再要求 `INFERRT_BUILD_TENSORRT`）。
2. **`src/python/PyImageTasks.cpp`**：
   - 当 `INFERRT_PYTHON_HAS_ENGINE` 为 1 时，调用共享注册函数注册 `EngineMetrics`、`ClassificationStream`/`ClassificationRequest`、`DetectionStream`/`DetectionRequest`、`InstanceStream`/`InstanceRequest`（将 `InferRTModelPybind.cpp:1553-1565` 的注册抽出为 `PyImageStream.hpp` 中的 `bindEngineStreamTypes(py::module_ &m)` 供 `inferrt_model_py` 与 `inferrt_image_py` 复用，杜绝重复代码）。
   - 同时导出模块标志 `tensorrt_enabled`、`onnxruntime_enabled`、`openvino_enabled`（目前 `inferrt_image_py` 缺少这三个属性，`benchmark_suites.py:_sdk_info()` 在 CPU 包下读不到）。
3. **`src/python/PyImageTasks.hpp`、`PyEncoder.cpp`、`PyRoiGallery.cpp`**：
   - `PyImageTasks.hpp` 中 4 处 `#if INFERRT_BUILD_TENSORRT` 改为 `#if INFERRT_PYTHON_HAS_ENGINE`。
   - `PyEncoder.cpp` 中 `FeatureStream` 与 `Encoder.stream()` 从 `#if INFERRT_BUILD_TENSORRT` 改为 `#if INFERRT_PYTHON_HAS_TASK`；`RegionMatcher` 保持 `#if INFERRT_BUILD_TENSORRT`。
   - 合并 `PyEncoder.cpp:99-115` 的两套 `Encoder.load()` 绑定：
     - 统一签名：`weights, *, model, feature="", runtime=defaultFeatureRuntime().toString(), max_batch=1, preprocess="cpu", precision=defaultPrecision`（TRT 构建默认 `FP16`，非 TRT 构建默认 `FP32`）；不再因有无 TRT 丢失 `preprocess` / `precision` 关键字参数。
   - `PyRoiGallery.cpp` 中 3 处 `#if INFERRT_BUILD_TENSORRT` 改为 `#if INFERRT_PYTHON_HAS_TASK`。
4. **`src/python/__init__.py.in` & `.pyi` 存根**：
   - 更新 `if @PYTHON_STREAMS@:` 与 `if @PYTHON_TASK_STREAM@:` 的类型提示导入，将 `_streams.pyi` 中 TRT 专有类（`RegionGallery`/`PatchGallery`）与通用流类分离，确保 CPU 包下静态类型检查无误导。

#### 3.3.2 验证命令

```powershell
# 1. 验证纯 CPU ORT + Faiss CPU 预设构建与测试
cmake --preset cpu-search
cmake --build --preset cpu-search-release --parallel
ctest --test-dir build/cpu-search -C Release --output-on-failure

# 2. 独立安装并运行 Python 流式 + 基准 CLI 验证
cmake --install build/cpu-search --config Release --prefix D:/tmp-inferrt-cpu-search
& 'D:/Software/anaconda3/envs/py312/python.exe' tools/package_runtime_dlls.py --build-dir build/cpu-search --install-dir D:/tmp-inferrt-cpu-search --config Release --strict
& 'D:/Software/anaconda3/envs/py312/python.exe' -B D:/tmp-inferrt-cpu-search/bin/inferrt-benchmark ops --output D:/tmp-inferrt-cpu-search/bench --repeats 2 --warmup 1

# 3. 回归 full 预设与质量门禁
cmake --build --preset full-release --parallel
& 'D:/Software/anaconda3/envs/py312/python.exe' tools/quality_gates.py --install-dir D:/tmp-inferrt-cpu-search
& 'D:/Software/anaconda3/envs/py312/python.exe' -B tools/build_docs.py --check-sync
```
- **DoD**：`cpu-search` 安装包内 Python 可直接调用 `Detector.stream()`、`Encoder.stream()`、`Task.stream()` 并正常退出，且 `inferrt-benchmark` 可直接运行；`full` 构建与 `quality_gates.py` 无回归。

---

### ✅ WP4（P1/P2）：修复 `benchmark_suites.py` 伪通过、崩溃与口径失真（已闭环，2026-12-15）

> 复验状态：`tests/tools/test_benchmark_suites.py` 新增 8 条 TDD 用例先红后绿（14/14 通过），`tests/tools/` 全量 126 通过（1 跳过：`test_copy_mode_replaces_existing_symlink`，Windows 符号链接权限跳过）；真实模型 `yolov8n.engine`、`dinov3_vits16.wts`（`runtime`、`features` 合成/数据集、`index`）、`inferrt_benchmark_engine.exe`、`inferrt_benchmark_cuda_ops.exe`、`inferrt-integral --warmup 0`、`metrology` 及重装后的 `D:/tmp-inferrt-cpu-search` 安装态 CLI 均已实测通过。另外顺带修复 64 位 Windows 上 `peak_rss_mb()` 的 `ctypes` 指针截断问题，确保真实进程 RSS 正常采集。

- **对应缺口**：`GAP-04`、`GAP-05`、`GAP-09`（方案 §4.2–4.3 / M2 / M4）。
- **涉及文件**：
  - 修改：`tools/benchmark_suites.py`、`tests/tools/test_benchmark_suites.py`

#### 3.4.1 精确设计与契约

1. **统一资源与精度上报字段**（`write_report` 与全部 6 个 `run_*` 函数）：
   - 新增辅助函数 `peak_vram_mb(device_id: int = 0) -> float | None`（优先尝试 `nvidia-smi` 或 `torch.cuda.max_memory_allocated()` 若已加载 CUDA，无 GPU 返回 `None`；注明采集口径 `vram_scope`）。
   - 所有 method 条目统一分离以下字段，**严禁把设备/运行时/explain 字符串填入 `compute_precision`**：
     - `device`: 如 `"cpu"` / `"cuda:0"` / `"tensorrt:0"`
     - `requested_precision`: 如 `"FP32"` / `"FP16"` / `"FP8"` / `"PQ8"` / `"U8"`
     - `compute_precision`: 可实证时填实际精度，不可证明时填 `"unverified"`
     - `timing_boundary`: 如 `"host_e2e"` / `"device_dlpack"` / `"cpp_google_benchmark"`
     - `peak_rss_mb`: `peak_rss_mb()`
     - `peak_vram_mb`: `float | None`
     - `pinned_memory_mb`: `float | None`（若无底层统计显式填 `None`，不伪填 0）
     - `steady_allocations`: `int | None`

2. **修复 `run_runtime`（`tools/benchmark_suites.py:680-825`）**：
   - **独立建立参考输出（与 `--methods` 顺序无关）**：
     - 在进入 `for method in methods:` 前，只要 `methods` 包含 `direct`/`batch`/`stream` 任一者，先加载一次 `ref_obj, _ = _load_task()`，对 `frame` 做 1 次预热并取 `ref_raw = ref_obj(frame)` 建立规范化参考输出 `ref_norm`（释放 `ref_obj` 后再测各方法）。
   - **强类型全字段比较函数 `_compare_outputs(task: str, ref: Any, cur: Any, atol=5e-3, rtol=1e-3) -> tuple[bool, float | None, str | None]`**：
     - `encoder`：比形状 + `max_abs_diff = float(np.max(np.abs(a - b)))`（非空校验）+ `np.allclose`。
     - `classifier`：比长度 + 每个元素 `class_id` 相同 + `logit` 与 `score` 的最大绝对差。
     - `detector`：
       - 若 `len(ref) == 0 and len(cur) == 0`：返回 `(True, 0.0, None)`（**彻底修复空检测 `np.max` 崩溃**）。
       - 若 `len(ref) != len(cur)`：返回 `(False, None, f"count mismatch: ref={len(ref)}, cur={len(cur)}")`。
       - 按 `(class_id, -score, box)` 稳定排序后逐框核对 `class_id` 一致，计算 `score` 与 4 维 `box` 坐标最大绝对差（`box` 容差如 `1.0 px` 或与 `atol` 分列，记录 `max_score_diff` 和 `max_box_diff`）。
   - **全样本覆盖**：
     - `batch` 与 `stream` 必须遍历 `batch_res` / `outs` 的**全部 `args.batch_size` 个元素**逐一与 `ref_norm` 比对（不再仅限 `encoder` 和索引 `[0]`）。
   - **禁止伪通过**：
     - 新增 `parity_status: Literal["passed", "failed", "not_verified"]` 与 `parity_ok: bool | None`、`parity_reason: str | None`。
     - `engine-cpp` 子进程未导出与 Python 同输入输出数据时，必须设置 `parity_status = "not_verified"`、`parity_ok = None`、`parity_reason = "cpp_engine_cli does not export comparable outputs"`，并从 `p.stdout` 解析真实的延迟/吞吐（解析不到则写入 `failures["engine-cpp"]` 或明确标 `None`）。

3. **修复 `run_image`（`tools/benchmark_suites.py:560-675`）**：
   - **`inferrt-integral` 零预热修复**：
     ```python
     ref = cv2.integral(gray, sdepth=cv2.CV_64F)
     got_check = sdk.integral(gray, copy=False)
     max_err = float(np.max(np.abs(got_check - ref)))
     for _ in range(args.warmup):
         _ = sdk.integral(gray, copy=False)
     for _ in range(args.repeats):
         t0 = time.perf_counter()
         _ = sdk.integral(gray, copy=False)
         times.append((time.perf_counter() - t0) * 1000.0)
     ```
   - **`cuda-ops-cpp` 按条目拆分报告**：
     - 不再把 `benches` 全部压成一条 `cuda-ops-cpp` 记录；改为为每条 Google Benchmark 输出独立记录 `f"cuda-ops-cpp::{b['name']}"`，各自记录真实 `real_time`（换算 ms）、`steady_allocations`，并将 `max_abs_error` 置 `None`、`accuracy_verified = False`（不伪填 `0.0`）。

4. **修复 `run_index`（`tools/benchmark_suites.py:265-305`）**：
   - `gallery-cpu` / `gallery-gpu`：
     - 用合成图（或可选 `--dataset` 目录真实图）构建图库后，使用 `enc.batch(gallery_frames)` 拿到全部库向量 `db_vecs`，再用 `enc.batch(query_frames)`（至少 `min(16, len(gallery_frames))` 条独立查询，含库内与新噪声查询）拿到查询向量 `q_vecs`，用 NumPy 计算 `q_vecs @ db_vecs.T` 的精确 Top-K ID 集合作为真值 `gt`；
     - 计时测 `gallery.search(q_vec, top_k=k)`（与 `gallery.encode` 分开计或明确分列 `encode_p50_ms` / `search_p50_ms`），按多查询平均计算真实 `recall_at_k`；
     - `compute_precision` 填 `"FP32"`（Faiss `IndexFlatIP` 精确内积），`device` 填 `"cuda:0"` 或 `"cpu"`。

5. **修复 `run_features`（`tools/benchmark_suites.py:330-425`）**：
   - 新增可选参数 `--dataset <dir>`（默认 `None`）：
     - 未传 `--dataset` 时在报告中显式标注 `data_kind: "synthetic_throughput_only"`、`retrieval_quality_verified: False`；
     - 传入 `--dataset` 时加载真实图片，额外计算模型间余弦一致性/自检一致性（同图单张 vs 批处理 `max_abs_diff`），避免把随机噪点吞吐当成特征质量验收。

#### 3.4.2 TDD 实施与验证

在 `tests/tools/test_benchmark_suites.py` 新增以下**先红后绿**用例（纯 Python + monkeypatch 假任务即可在任意机器运行，再加真模型复跑）：
1. `test_runtime_order_independent_and_detects_parity_drift`：传入 `--methods batch,direct`，注入偏差 `0.1` 到 `batch` 返回值，断言 `batch` 必报 `parity_ok is False`、`parity_status == "failed"`。
2. `test_runtime_handles_empty_detections_without_crash`：假 `Detector` 返回 `[]`，`--methods batch,direct` 退出码 `0`，双方 `parity_ok is True`、`max_abs_diff == 0.0`。
3. `test_runtime_engine_cpp_marks_parity_not_verified`：断言 `engine-cpp` 绝不硬填 `parity_ok == True`。
4. `test_image_integral_zero_warmup_succeeds`：运行 `inferrt-benchmark image --methods inferrt-integral --warmup 0 --repeats 1`，退出码 `0` 且 `max_abs_error == 0.0`。
5. `test_index_gallery_computes_exact_reference_recall`：校验 `gallery-cpu` 使用多查询相对精确内积计算 `recall_at_k`，且 `compute_precision` 不等于 `"cpu"`/`"gpu"`。

**验证命令**：
```powershell
& 'D:/Software/anaconda3/envs/py312/python.exe' -B -m pytest -p no:cacheprovider -v tests/tools/test_benchmark_suites.py
# 再用 6.3 原始两条复现命令复测 YOLOv8n 与 inferrt-integral --warmup 0，确认全部退出 0
```

---

### ✅ WP5（P2）：补全任务内省 `ExecutionSummary` 与 `Task::explain()` 诊断输出（已闭环，2026-12-15）

> 复验状态：`build/cpu-search` 全量重编与 CTest（13/13 通过）及 `D:/tmp-inferrt-cpu-search` 独立安装校验（`test_classifier.py -k external_graph` 5/5 通过）均已通过；`build/full` 重编、`inferrt_test_core` / `inferrt_test_task` / `inferrt_test_model` / `inferrt_test_features` 全部通过，`test_classifier.py -k external_graph`（5/5）、`test_detection_gallery_task`（YOLOv8n + DINOv3 真模型 `Task.explain()` 与 `execution_summary`）、`dinov3_vits16 FP32`（`verified_precision="FP32"`、`workspace_bytes=4702720`）、`inferrt-benchmark features/runtime`（直接读取 `execution_summary`）以及 `tests/tools/` 相关单测与静态门禁均通过。

- **对应缺口**：`GAP-08`、`GAP-13`（方案 §2.6 / §3.6 / M2 / M4）。
- **涉及文件**：
  - 修改：`src/core/include/inferrt/core/ExecutionContract.hpp`、`src/model/priv/ImageSession.hpp`、`src/model/priv/ImageSession.cpp`（若实现在 `Detector.cpp`/`ImageSession.cpp`，需先 `search_project_files` 定位 `ImageSession::ImageSession`）、`src/model/include/inferrt/model/Detector.hpp`、`src/model/include/inferrt/model/Classifier.hpp`、`src/model/include/inferrt/model/InstanceSegmenter.hpp`、`src/model/Detector.cpp`、`src/model/Classifier.cpp`、`src/features/include/inferrt/features/ImageFeatureEncoder.hpp`、`src/features/ImageFeatureEncoder.cpp`、`src/task/Task.cpp`、`src/python/PyImageTasks.hpp`、`src/python/PyEncoder.cpp`、`tools/benchmark_suites.py`

#### 3.5.1 精确设计与契约

1. **在 `ExecutionContract.hpp` 定义零第三方依赖的 `ExecutionSummary`**：
   ```cpp
   struct ExecutionSummary
   {
       std::string           model_name;
       std::string           runtime;              // e.g. "tensorrt:0", "onnxruntime:cpu"
       std::string           device;               // e.g. "cuda:0", "cpu"
       std::string           requested_precision;  // "FP32" / "FP16" / "FP8" / "default"
       std::string           verified_precision;   // 后端可证实时填实际精度，否则 "unverified"
       std::string           preprocess_backend;   // "cpu" / "cuda"
       std::string           input_memory;         // "host" / "device"
       int                   input_width{0};
       int                   input_height{0};
       int                   max_batch{0};
       std::string           cache_identity;       // 引擎/权重来源或内容摘要前缀
       std::optional<size_t> workspace_bytes{};    // 来自 IExecutionPlan::capabilities().session_device_memory_bytes
   };
   ```
2. **在 `ImageSession` 填充 `ExecutionSummary`**：
   - `ImageSession` 构造完成时已经持有 `config`（`runtime`、`model`、`max_batch`、`precision`、`strict_precision`）、`plan_`（含 `input_ports`、`caps.session_device_memory_bytes`、`device_id`）、`runtime_`、`size_` 及输入 `path`。
   - 直接生成 `ExecutionSummary` 并通过 `Detector::executionSummary() const`、`Classifier::executionSummary() const`、`InstanceSegmenter::executionSummary() const` 和 `ImageFeatureEncoder::executionSummary() const` 公开（同时提供简洁单行 `explain() const`）。
3. **升级 `Task::explain()`**（`src/task/Task.cpp:93-101`）：
   - 按 4 阶段输出可读且键值规整的诊断说明：
     ```text
     [detect] model=<...> runtime=<...> device=<...> precision=<req>/<verified> input=<WxH> max_batch=<N> preprocess=<cpu|cuda> transfer=<host->device|host> cache=<...> workspace=<bytes|unknown>
     [crop] format=BGR clamp=half_open_bounds
     [encode] model=<...> feature=<...> runtime=<...> device=<...> precision=<req>/<verified> input=<WxH> max_batch=<N> preprocess=<cpu|cuda> repr=<digest_prefix> workspace=<bytes|unknown>
     [search] index=flat_ip backend=<cpu|gpu> gallery_items=<size> top_k=<k>
     ```
4. **Python 与基准联动**：
   - 为 Python `Detector` / `Classifier` / `InstanceSegmenter` / `Encoder` 暴露只读属性 `execution_summary`（返回 `dict`）与方法 `explain() -> str`。
   - `tools/benchmark_suites.py` 的 `run_runtime` 与 `run_features` 直接读取 `task_obj.execution_summary` 填充 `device`、`requested_precision`、`compute_precision`、`workspace_bytes`，彻底消除占位字符串。

#### 3.5.2 验证命令

- 在 `tests/task/TestTask.cpp` 断言 `task.explain()` 包含 `[detect]`、`[crop]`、`[encode]`、`[search]`、真实 `runtime=`、`device=`、`precision=`、`workspace=`、`gallery_items=`；
- 在 `tests/python/` 验证 `detector.execution_summary` 字段类型与值非空且合法。

---

### WP6（P1）：建立 95 项审计逐号闭环台账与 `1.0.0` 发布总检（✅ 已闭环，维持 `0.4.0`）

- **对应缺口**：`GAP-07`（方案 §5 / L486、§7 最终验收）。
- **涉及文件**：
  - 修改：`docs/architecture-review.md`（末尾追加 `## 7　95 项逐号闭环核销台账`，严格遵守 `AGENTS.md` 不新建第二份进度文档的规定）
  - 修改：`WORKLOG.md`（汇总最终核销统计与未验证平台清单）

#### 3.6.1 95 项逐号台账格式规范

在 `docs/architecture-review.md` 末尾新增完整 95 行表格（严禁合并行或省略编号，按 `P0-1..P0-28`、`P1-1..P1-41`、`P2-1..P2-26` 顺序排列）：

```markdown
| 编号 | 计划阶段 | 处置结论 | 实现与回归测试锚点 | 实测状态 | 备注 / 残余边界 |
| --- | --- | --- | --- | --- | --- |
| P0-1 | M0 | 代码修复 | `PatchEngineBuilder.cpp` / `TestRoiPatchLibrary.*` | Passed | 4 组回归实测通过 |
| P0-5 | M0 | 代码修复 | `IndexGeneration.cpp` / `DinoEngine.cpp` / `StrictBuildFailurePreservesPreviousPublishedGeneration` | Passed | WP1 修复后闭环 |
| ... | ... | ... | ... | ... | ... |
```

- **合法 `处置结论` 枚举**：`代码修复` | `明确拒绝` | `反证关闭` | `延后M5(0.4.0兼容期)`。
- **合法 `实测状态` 枚举**：`Passed`（有具体可执行测试且实测通过）| `Skipped-Env`（因缺少 Linux / 双 GPU / 未装后端跳过，不计入通过）| `Open`（尚未修复或无回归用例）。
- **铁律**：M0–M4 对应的 91 项中只要存在任一 `Open`，即不得宣称 M0–M4 闭环。

#### 3.6.2 `1.0.0`（破坏性 M5）硬性放行总检清单

只有以下 **6 条全部打勾**后，才允许进入破坏性 M5（删除旧底层类 `ShapeModel`/`NccModel`/`MetrologyModel`/`RoiSearch`/`ImageSearch`/旧 `cvcuda::IOperator`、升级 `CMakeLists.txt` 至 `1.0.0`）：

- [x] **门禁 1（WP1–WP5 全绿）**：全部 13 项 `GAP-01..GAP-13` 修复并合入，对应新增 TDD 测试在隔离构建与安装态全部通过（含本轮修复两处条件测试漂移后复测通过）。
- [x] **门禁 2（95 项零 `Open`）**：[architecture-review.md §7](architecture-review.md#ch7) 附表中 M0–M4 的 91 项全部为 `Passed`（`Open = 0`；3 项 `Open` 均为延后 M5 清理项 `P2-4`/`P2-5`/`P2-25`），无口头汇总替代证据。
- [x] **门禁 3（多预设干净安装与重定位）**：`core-only`、`cpu-vision`、`cpu-ort`、`cpu-openvino`、`cpu-search`、`full` 六预设独立安装、`package_runtime_dlls.py --strict`、`verify_relocation.cmake`、`test_dll_dependency_closure.py`、`quality_gates.py`、`build_docs.py --check-sync`、`test_docs_sphinx.py`、`tests/tools/`（除 Windows 符号链接权限用例 `WinError 1314` 跳过 1 条）与 MSVC standalone `test_retrieval_core`（207 项）全部通过。
- [x] **门禁 4（8 组洁净基准归档）**：在无并行负载的洁净环境下运行全部 8 组 `inferrt-benchmark`（含 50 查询真实 `match` 716 对、`retrieval` 50 查询 716 对、`features` `dinov3_vits16` 及 CPU/CUDA 对照），全部 `failures == {}` 且无伪通过字段。
- [ ] **门禁 5（平台与多设备）**：Linux CI（含 `core-only-linux`、`cuda-linux`、`check_disk_full.sh`、`check_ext4_recovery.sh`）与双 GPU（本机单卡 RTX 4060 下 `UsesMultipleDevicesWhenAvailable` `Skipped`）尚未在目标硬件完成，阻断升版 `1.0.0`。
- [ ] **门禁 6（真实下游迁移与回滚演练）**：`VisionTools`、`VisionRT`、`DeepLearningTool` 在独立工作区验证脱离旧底层接口并完成 0.4.0 旧索引/旧 SDK 回滚演练尚未执行，阻断升版 `1.0.0`。

---

## 4. 执行顺序与依赖关系总图

| 执行次序 | 工作包 | 当前状态 | 前置依赖 | 预计影响范围 | 完成后即可验收的独立价值 |
| --- | --- | --- | --- | --- | --- |
| **Step 1** | **WP1（P0）** | ✅ 已闭环 | 无 | `features`（3 文件 + 2 测试） | 彻底堵住图库失败重建污染旧代的数据破坏漏洞 |
| **Step 2** | **WP2（P1）** | ✅ 已闭环 | 无 | `search` + `task`（8 文件 + 3 测试） | 消除多线程 `close` UB、取消误报、背压拷贝、排空竞态与在途请求跨代混用 |
| **Step 3** | **WP3（P1）** | ✅ 已闭环 | 无 | `python` + CMake（13 文件） | 打通无 CUDA/TRT 的 Python 流式接口与 `inferrt-benchmark` 安装消费 |
| **Step 4** | **WP4（P1/P2）** | ✅ 已闭环 | 无 | `tools/benchmark_suites.py` + `tests/tools/test_benchmark_suites.py` | 消除基准伪通过与崩溃，恢复 M2/M4 验收数据可信度 |
| **Step 5** | **WP5（P2）** | ✅ 已闭环 | 无 | `core` + `model` + `features` + `search` + `task` + `python` + `benchmark_suites.py` | 补齐四阶段 `Task::explain()` 与真实精度/设备/工作区内省 |
| **Step 6** | **WP6（P1）** | ✅ **已闭环（维持 `0.4.0`）** | WP1–WP5 全部完成 | `docs/architecture-review.md` + `WORKLOG.md` + 2 处条件测试修复 | 完成 95 项逐号闭环审计、全矩阵复测与 8 组洁净基准；因门禁 5–6 未满足裁决暂缓 `1.0.0` |

### 4.1 `0.4.0` 补充收口记录（RF1–RF6，2026-12-16）

按 [0.4.0-收口修复方案.md](0.4.0-收口修复方案.md) 对复审提出的 8 项隐患完成 P0/P1 逐包闭环（详细验证命令与数据见 [WORKLOG.md](../WORKLOG.md) 与 [architecture-review.md](architecture-review.md#ch7) §7 / §7.1）：

- **RF1–RF2（P0 并发与摘要边界）**：引入 [CloseCoordinator.hpp](../src/task/priv/CloseCoordinator.hpp) 消除 `TaskStream::close()` 并发读写 `worker.get_id()` UB 与异常滞留 `Closing` 死等；原 RF2 与历史 6 处加载期二次 `fileChecksum` 防替换校验已按 [0.4.0-移除冗余摘要双检方案.md](0.4.0-移除冗余摘要双检方案.md) 统一撤销清理（完整保留缓存、表征签名、清单与懒加载校验所需的单次内容摘要）。
- **RF3–RF4（P0/P1 基准真实性与内省贯通）**：`benchmark_suites.py` 拆出 `batch_consistency_verified` 并将无标签数据集/合成吞吐 `retrieval_quality_verified` 恒置为 `False`；`RoiFeatureEncoder`、`PyRoiEncoder` 与 `_image_tasks.pyi` 暴露 `executionSummary` / `execution_summary` 消除 `benchmark_retrieval.py` `"unknown"`；`Task::explain()` `[encode]` 段补齐 `transfer=`。
- **RF5–RF6（P1 文档可执行性与单卡横向校准）**：`benchmark_match.py` / `benchmark_retrieval.py` 补充默认 `--output`，补齐可执行命令并移除本文第 3 行失效相对链接；单卡补跑 `index`（`exact-numpy`/`gallery-cpu`/`gallery-gpu` `recall_at_k=1.0`，`py312` Python `faiss` 因 `_swigfaiss` DLL 缺失无法导入故 `flat-cpu`/`flat-gpu`/`ivf-cpu`/`ivf-pq-cpu` 记 `Skipped-Env`）与 `features`（`dinov2_vits14` + `dinov3_vits16`）；诚实分列“已具同条件前后实测对照”与“仅具等价性回归与现态基准”。
- **继续延后至 M5 / `1.0.0` 门禁**：`CMakeLists.txt` 保持 `0.4.0`，门禁 5（Linux CI 与多 GPU）与门禁 6（独立下游工程去兼容迁移与 0.4.0 回滚演练）未在当前仓库外执行前，不删除旧底层类或升版 `1.0.0`。

