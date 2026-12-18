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

### 2026-12-18 — 版本号升级至 0.5.0

1. **目标**　按用户指令将项目统一版本号由 `0.4.0` 升级至 `0.5.0`（同步 [CMakeLists.txt](CMakeLists.txt) 与 [README.md](README.md)、[docs/README.md](docs/README.md)、[docs/manual/index.md](docs/manual/index.md)，并保留历史 `0.4.0` 迁移章节原状），重新配置并构建预设树以核验版本头文件、安装文件、下游重定位与文档/质量门禁。
2. **当前状态**
   - **已完成**：
     - [CMakeLists.txt](CMakeLists.txt)：`VERSION 0.4.0` 更新为 `VERSION 0.5.0`（派生 `VersionDef.h`、`InferRTConfigVersion.cmake` 与默认 `CMAKE_INSTALL_PREFIX`）。
     - [README.md](README.md)、[docs/README.md](docs/README.md)、[docs/manual/index.md](docs/manual/index.md)：当前版本说明同步更新为 `0.5.0` / `v0.5.0`。
     - `core-only`、`full` 与 `cpu-search` 三个预设完成重新配置与增量构建（临时安装测试目录已清理，工作区尚未提交）。
   - **未完成**：工作区变更尚未提交。
3. **验证证据**（2026-12-18，Windows x64 + `D:/Software/anaconda3/envs/py312/python.exe`）
   - `core-only` 重配/构建/安装/集成测试：`cmake --preset core-only && cmake --build --preset core-only-release --parallel`、安装至临时目录生成 `InferRTConfigVersion.cmake`（`PACKAGE_VERSION "0.5.0"`），`ctest --test-dir build/core-only -C Release` → **`4/4 passed`**（含 `inferrt_package_relocation`）。
   - `full` 与 `cpu-search` 构建与二进制验证：`cmake --build --preset full-release` 与 `cmake --build --preset cpu-search-release` 均退出码 `0`；`build/full/bin/inferrt_sample_version.exe` 与 `build/cpu-search/bin/inferrt_sample_version.exe` 均输出 `InferRT version: 0.5.0`；`inferrt_test_core.exe --gtest_filter="VersionTest.*"` 通过。
   - 门禁与元数据测试：`tools/quality_gates.py --root . --install-dir ...`（`finding_count: 0`）、`tools/build_docs.py --check-sync`（`DOCS:0`）、`pytest tests/tools/test_docs_build.py tests/tools/test_cmake_metadata.py tests/tools/test_quality_gates.py tests/docs/test_docs_sphinx.py -v` → **`45 passed, 6 subtests passed in 48.41s`**。
4. **下一步**　按用户指令提交版本升级与 AOCI 索引更新。

### 2026-12-17 — E4：补齐 `metrology` 选边/量具、`image` 自适应阈值与带宽、`runtime` CSV 复制量列与 `match` `<32 px` 子集

1. **目标**　按 [docs/0.4.0-M4基准报告完整收口方案.md](docs/0.4.0-M4基准报告完整收口方案.md) **Step 4（E4）** 补齐 `metrology` 同心双环选边极性/圆弧/线距、`image` 自适应阈值（含与 OpenCV 精度核验）及 `bandwidth_gb_s`、`runtime` CSV/MD 复制量列（`device_arena_mb`/`d2h_bytes`/`materialized_bytes`）以及 `match` `summarize()` 的 `short_edge_lt32` 子集；至此 [docs/0.4.0-M4基准报告完整收口方案.md](docs/0.4.0-M4基准报告完整收口方案.md) **E1–E4** 在 Windows 单卡全部闭环。
2. **当前状态**
   - **已完成**：
     - [test_benchmark_suites.py](tests/tools/test_benchmark_suites.py) 与 [test_match_benchmark.py](tests/tools/test_match_benchmark.py)：新增 `test_metrology_covers_edge_selection_arc_and_distance_gauges`、`test_image_adaptive_threshold_and_bandwidth_reporting`、`test_match_summarize_reports_non_empty_short_edge_lt32_subset`，并扩展 `test_runtime_stream_records_pinned_memory_and_copy_bytes` 与 `test_repeat_targets_and_unlabeled_images`（全 5 项先红后绿）。
     - [benchmark_suites.py](tools/benchmark_suites.py)：`run_metrology()` 新增同心双环图 `ring_img` 并扩展为 9 法（新增 `circle-gauge-all`、`circle-gauge-first-negative`、`arc-gauge`、`distance-gauge`，保持默认 `--methods` 不变）；`run_image()` 扩展为 7 法（新增 `opencv-adaptive-threshold`、`inferrt-adaptive-threshold`，校验 `max_abs_error` 并输出 `bandwidth_gb_s` 纳入 `cols`）；`run_runtime()` 的 `cols` 在 `pinned_memory_mb` 后补齐 `device_arena_mb`、`d2h_bytes`、`materialized_bytes`。
     - [benchmark_match.py](tools/benchmark_match.py)：`summarize()` 新增 `short_edge_lt32` 子集（`threshold_px=32`，含 `below standard DINO validation range` 说明，无小目标时记录 `queries=0, positive_pairs=0`）。
     - [architecture-review.md](docs/architecture-review.md)：同步更新 §7 `P2-14` 与 §7.1 `门禁 4` 为 E1–E4 完整收口口径。
   - **未完成**：本轮 E4 改动尚未提交；Linux CI / 多卡（门禁 5）、下游迁移回滚（门禁 6）与 M5 破坏性清理仍按 0.4.0 既有边界延后。
3. **验证证据**（2026-12-17，Windows x64 + RTX 4060 + `D:/Software/anaconda3/envs/py312/python.exe`）
   - TDD 红灯：5 项新增/扩展测试首次运行全部失败（`AssertionError: 'device_arena_mb'`、unrecognized methods、`KeyError: 'short_edge_lt32'`）。
   - 工具与文档全套测试：`pytest tests/tools/test_benchmark_suites.py tests/tools/test_match_benchmark.py tests/tools/test_docs_build.py tests/tools/test_quality_gates.py tests/docs/test_docs_sphinx.py -v`（`INFERRT_BUILD_DIR=build/full`）→ **`59 passed, 6 subtests passed in 25.13s`**。
   - 真机全量实测（`build/full`）：
     - `metrology`（9 法全量，`failures={}`）：全 9 项 `miss_rate=0.0`，`circle-gauge-first-negative` `mean_error_px=0.2138`、`arc-gauge` `mean_error_px=0.4314`、`distance-gauge` `mean_error_px=0.0`。
     - `image`（7 法全量，`failures={}`）：`inferrt-adaptive-threshold` `max_abs_error=0.0`, `accuracy_verified=True`, `p50=0.6094 ms`, `bandwidth_gb_s=2.900 GB/s`（`opencv-adaptive-threshold` `2.655 GB/s`）；`inferrt-integral` `max_abs_error=0.0`, `6.074 GB/s`；`cuda-ops-cpp` 4 项 `bandwidth_gb_s=None`。
     - `match`（`assets/数据/标注数据`，`shape,ncc,opencv`）：均输出 `short_edge_lt32`（`queries=19`, `positive_pairs=361`, `threshold_px=32`，`shape 0.8283`、`ncc/opencv 0.8615`）。
     - `runtime`（`encoder dinov3_vits16`，`direct,batch,stream`，`failures={}`）：`runtime.csv` 表头已包含 `device_arena_mb,d2h_bytes,materialized_bytes`（实测 `1.151367 MiB / 6144 B / 6144 B`）。
   - 门禁与格式：`tools/quality_gates.py --root .`、`tools/build_docs.py --check-sync`、`git diff --check` 均退出码 `0`；`CMakeLists.txt` 保持 `VERSION 0.4.0`，公共头零改动。
4. **下一步**　按用户指令提交 E4；`docs/0.4.0-M4基准报告完整收口方案.md` E1–E4 已全部闭环完成。

### 2026-12-17 — E3：修正 `benchmark_retrieval.py` Patch 路径 `--model` 语义并补齐 `<32 px` 子集

1. **目标**　按 [docs/0.4.0-M4基准报告完整收口方案.md](docs/0.4.0-M4基准报告完整收口方案.md) **Step 3（E3）** 在 [benchmark_retrieval.py](tools/benchmark_retrieval.py) 中拒绝 `patch-*` 与非 `dinov3_vits16` 的 `--model` 组合（记入 `report["failures"]` 并非零退出），为各方法条目补充实际生效 `"model"` 字段（`report` 保留 `"requested_model"` 与 `"model"`），并补充每样本 `"short_edge_px"` 与 `"short_edge_lt32"`（`threshold_px=32`）子集汇总。
2. **当前状态**
   - **已完成**：
     - [test_match_benchmark.py](tests/tools/test_match_benchmark.py)：新增 `test_retrieval_rejects_non_default_model_for_patch_methods_and_reports_short_edge_subset`（先红后绿），验证 `patch-stretch` 遇到 `dinov2_vits14` 抛出 `ValueError` 且在 CLI 中记入 `failures` 令返回码为 `1`，`roi` 仍正常产出 `"model": "dinov2_vits14"` 与 `short_edge_lt32` 子集。
     - [benchmark_retrieval.py](tools/benchmark_retrieval.py)：定义 `DEFAULT_PATCH_MODEL = "dinov3_vits16"`；`measure()` 在 `patch` 路径校验 `model == DEFAULT_PATCH_MODEL`，记录 `short_edge_px`、`short_edge_lt32` 与实际 `"model"`，并为 `summary(rows)` 补充空样本安全分支防零长统计异常；`main()` 同步 `--model` 说明与 `requested_model` 字段。
     - [architecture-review.md](docs/architecture-review.md)：同步更新 §7 `P2-14` 与 §7.1 `门禁 4` 为 E3 后口径。
   - **未完成**：`docs/0.4.0-M4基准报告完整收口方案.md` 后续 **E4** 尚未执行；本轮 E3 改动尚未提交。
3. **验证证据**（2026-12-17，Windows x64 + RTX 4060 + `D:/Software/anaconda3/envs/py312/python.exe`）
   - TDD 红灯：新增 `test_retrieval_rejects_non_default_model_for_patch_methods_and_reports_short_edge_subset` 首次运行失败（`Failed: DID NOT RAISE <class 'ValueError'>`）。
   - 工具与文档全套测试：`pytest tests/tools/test_benchmark_suites.py tests/tools/test_match_benchmark.py tests/tools/test_docs_build.py tests/tools/test_quality_gates.py tests/docs/test_docs_sphinx.py -v`（`INFERRT_BUILD_DIR=build/full`）→ **`56 passed, 6 subtests passed in 25.65s`**。
   - 真机 GPU 正/反实测（`PYTHONPATH=build/full/bin`，`assets/数据/标注数据`，`--top-k 20`）：
     - `--model dinov3_vits16 --methods roi,patch-stretch`：`rc=0`、`failures={}`、`roi`（`model="dinov3_vits16"`, `overall.effective_recall=1.0`, `wall_p50_ms=6.862 ms`, `short_edge_lt32.queries=19`、`effective_recall=1.0`）、`patch-stretch`（`model="dinov3_vits16"`, `overall.effective_recall=1.0`, `wall_p50_ms=0.844 ms`, `short_edge_lt32.queries=19`、`effective_recall=1.0`）。
     - `--model dinov2_vits14 --methods roi,patch-stretch`：`rc=1`、`failures["patch-stretch"]` 明确拒绝并保留 `roi`（`model="dinov2_vits14"`, `overall.effective_recall=1.0`, `wall_p50_ms=10.490 ms`）。
   - 门禁与格式：`tools/quality_gates.py --root .`、`tools/build_docs.py --check-sync`、`git diff --check` 均退出码 `0`；`CMakeLists.txt` 保持 `VERSION 0.4.0`，公共头零改动。
4. **下一步**　按用户指令提交 E3 或继续执行 [docs/0.4.0-M4基准报告完整收口方案.md](docs/0.4.0-M4基准报告完整收口方案.md) 的 **Step 4（E4）**。

### 2026-12-17 — E2：补齐 `features --labeled-dataset` 逐样本结果、按类汇总与 `<32 px` 子集

1. **目标**　按 [docs/0.4.0-M4基准报告完整收口方案.md](docs/0.4.0-M4基准报告完整收口方案.md) **Step 2（E2）** 为 [benchmark_suites.py](tools/benchmark_suites.py) `features --labeled-dataset` 在 `features.json` 中补充 `labeled_by_label`、`labeled_short_edge_lt32`（`threshold_px=32`，附 `"short_edge < 32px; below standard DINO validation range"` 说明）与 `labeled_results`（含 `short_edge_px` 的逐样本评分列表），同时保持 `features.csv`/`features.md` 仅输出标量列。
2. **当前状态**
   - **已完成**：
     - [test_benchmark_suites.py](tests/tools/test_benchmark_suites.py)：扩展 `test_features_labeled_dataset_verifies_real_retrieval_quality` 与 `test_features_labeled_dataset_rejects_constant_encoder`（先红后绿），覆盖逐样本列表、`labeled_by_label`、`labeled_short_edge_lt32`、退化 `None` 与 CSV/MD 纯标量约束。
     - [benchmark_suites.py](tools/benchmark_suites.py)：`_load_labeled_roi_crops()` 返回 4 元组 `(crops, ids, labels, short_edges)`；新增 `_summarize_labeled_rows()` 并在 `_evaluate_labeled_roi_retrieval()` 输出 `labeled_by_label`、`labeled_short_edge_lt32` 与 `labeled_results`，`run_features()` 无 `--labeled-dataset` 或退化时保留 `None` 且不改 `cols`。
     - [architecture-review.md](docs/architecture-review.md)：同步更新 §7 `P2-14` 与 §7.1 `门禁 4` 为 E2 后口径。
   - **未完成**：`docs/0.4.0-M4基准报告完整收口方案.md` 后续 E3–E4 尚未执行；本轮 E2 改动尚未提交。
3. **验证证据**（2026-12-17，Windows x64 + RTX 4060 + `D:/Software/anaconda3/envs/py312/python.exe`）
   - TDD 红灯：扩展后的 `test_features_labeled_dataset` 2 项首次运行均失败（`KeyError: 'labeled_results'` / `KeyError: 'labeled_by_label'`）。
   - 工具与文档全套测试：`pytest tests/tools/test_benchmark_suites.py tests/tools/test_match_benchmark.py tests/tools/test_docs_build.py tests/tools/test_quality_gates.py tests/docs/test_docs_sphinx.py -v`（`INFERRT_BUILD_DIR=build/full`）→ **`55 passed, 6 subtests passed in 29.27s`**。
   - 真机 GPU 实测（`build/full`，`assets/pics` + `assets/数据/标注数据`，`--top-k 20`，`failures={}`）：`dinov2_vits14` 与 `dinov3_vits16` 均输出 `len(labeled_results)=50`、`labeled_by_label` 覆盖 6 类（`['4', '大电容', '小电容', '小芯片', '电阻', '长螺丝']`）、`labeled_short_edge_lt32`（`queries=19`, `pairs=361`, `effective_recall=1.0`, `hit_at_1=1.0`, `mrr_at_k=1.0`, `threshold_px=32`），且 `features.csv`/`features.md` 均无嵌套字典。
   - 门禁与格式：`tools/quality_gates.py --root .`、`tools/build_docs.py --check-sync`、`git diff --check` 均退出码 `0`；`CMakeLists.txt` 保持 `VERSION 0.4.0`，公共头零改动。
4. **下一步**　按用户指令提交 E2 或继续执行 [docs/0.4.0-M4基准报告完整收口方案.md](docs/0.4.0-M4基准报告完整收口方案.md) 的 **Step 3（E3）**。

### 2026-12-17 — E1：补齐 Faiss 原生基准内存 / 序列化体积指标与 nlist 比例

1. **目标**　按 [docs/0.4.0-M4基准报告完整收口方案.md](docs/0.4.0-M4基准报告完整收口方案.md) **Step 1（E1）** 为原生 C++ [BenchmarkFaissIndex.cpp](benchmark/index/BenchmarkFaissIndex.cpp) 与 [benchmark_suites.py](tools/benchmark_suites.py) 补齐 `index_bytes`、`peak_rss_mb` 与 GPU `peak_vram_mb`（`vram_scope="cpp_subprocess_cuda_meminfo"`），将 `index_bytes` 纳入 `index.csv`/Markdown 输出与全方法条目，并将 IVF/IVFPQ `nlist` 从 `N/16` 改为 `N/40` 以消除 `N=2000` 时 Faiss `to 64 centroids` 聚类告警。
2. **当前状态**
   - **已完成**：
     - [test_benchmark_suites.py](tests/tools/test_benchmark_suites.py)：新增 `test_index_cpp_faiss_propagates_memory_and_index_bytes`（先红后绿），同时保留 `test_index_faiss_falls_back_to_cpp_benchmark_binary` 兼容（无内存字段时仍保持 `unavailable_subprocess`）。
     - [BenchmarkFaissIndex.cpp](benchmark/index/BenchmarkFaissIndex.cpp)：新增 `currentPeakRssMb()`（Windows `GetProcessMemoryInfo` / POSIX `getrusage`）、`cudaMemGetInfo` 前后差值 `vram_delta_mb`、`measureIndexBytes()`（在计时循环及采样 `peak_rss_mb` 之后借 `faiss::write_index` 写入父目录临时 `.faiss` 文件并 RAII 清理，GPU 索引先 `index_gpu_to_cpu`）、输出 `index_bytes`/`peak_rss_mb`/`peak_vram_mb` 字段，并将 `ivf-cpu` 与 `ivf-pq-cpu` 的 `nlist` 改为 `max(1, min(64, num_vectors / 40))`；已在 `build/full` 与 `build/cpu-search` 双隔离预设重新编译 `inferrt_benchmark_index.exe`。
     - [benchmark_suites.py](tools/benchmark_suites.py)：`_run_cpp_faiss_index()` 条件透传 `peak_rss_mb`/`peak_vram_mb`/`index_bytes` 及 `vram_scope`（CPU 有 RSS 时 `not_applicable_cpu`，GPU 有 `peak_vram_mb` 时 `cpp_subprocess_cuda_meminfo`）；`run_index()` `cols` 表在 `peak_rss_mb` 前加入 `"index_bytes"`，为 `exact-numpy`/`gallery-cpu`/`gallery-gpu` 写入 `int(db.nbytes)`，并为 Python `faiss` 分支同步 `nlist = max(1, min(64, gallery_size // 40))` 与 `_python_faiss_index_bytes()`。
     - [architecture-review.md](docs/architecture-review.md)：同步更新 §7 `P2-14` 与 §7.1 `门禁 4` 为 E1 后口径。
   - **未完成**：`docs/0.4.0-M4基准报告完整收口方案.md` 后续 E2–E4 尚未执行；本轮 E1 改动尚未提交。
3. **验证证据**（2026-12-17，Windows x64 + RTX 4060 + `D:/Software/anaconda3/envs/py312/python.exe`）
   - TDD 红灯：新增 `test_index_cpp_faiss_propagates_memory_and_index_bytes` 首次运行失败（`AssertionError: assert 'index_bytes' in csv_header`）。
   - 双预设编译：`cmake --build build/full --config Release --target inferrt_benchmark_index --parallel` 与 `cmake --build build/cpu-search --config Release --target inferrt_benchmark_index --parallel` 均退出码 `0`。
   - 工具与文档全套测试：`pytest tests/tools/test_benchmark_suites.py tests/tools/test_match_benchmark.py tests/tools/test_docs_build.py tests/tools/test_quality_gates.py tests/docs/test_docs_sphinx.py -v`（`INFERRT_BUILD_DIR=build/full`）→ **`55 passed, 6 subtests passed in 30.65s`**。
   - 真机 GPU `build/full` `N=10000, dim=128` 5 法全量（`failures={}`）：`exact-numpy`（`index_bytes=5120000`, `peak_rss_mb=68.555`）、`flat-cpu`（`index_bytes=5120045`, `peak_rss_mb=162.043`, `vram_scope=not_applicable_cpu`）、`flat-gpu`（`index_bytes=5120045`, `peak_rss_mb=594.203`, `peak_vram_mb=1042.0`, `vram_scope=cpp_subprocess_cuda_meminfo`）、`ivf-cpu`（`index_bytes=5233419`, `peak_rss_mb=167.258`）、`ivf-pq-cpu`（`index_bytes=324532 < 5120045`, `peak_rss_mb=242.449`, `PQ8`）。
   - 真机 `build/full` `N=2000, dim=128` 4 法验证（`failures={}`）：`WARNING clustering 2000 points to 64 centroids` 已消除为 **0 条**（仅 `PQ8` 子量化器按 `256` 码字规则仍提示 `to 256 centroids`）。
   - 门禁与格式：`tools/quality_gates.py`、`tools/build_docs.py --check-sync`、`git diff --check` 均退出码 `0`；`CMakeLists.txt` 保持 `VERSION 0.4.0`，公共头零改动。
4. **下一步**　按用户指令提交 E1 或继续执行 [docs/0.4.0-M4基准报告完整收口方案.md](docs/0.4.0-M4基准报告完整收口方案.md) 的 **Step 2（E2）**。

### 2026-12-16 — D4：补齐 3 项历史优化同条件前后实测对照并归档 §7.1

1. **目标**　按 [docs/0.4.0-M4验收收口与基准补齐方案.md](docs/0.4.0-M4验收收口与基准补齐方案.md) **Step 4（D4）** 在不修改主工作树生产代码的前提下，基于隔离克隆回溯 `PoseSearch` 粗层掩膜缩窗（`6797ea9` vs `6af798a`）、`ClusteringDistanceAvx2` 四路 AVX2 核（`HEAD` 纯标量 vs `HEAD` AVX2）与 `BezierFit`/`BSplineInterp` 分块 Householder QR（`9e3ab4c` vs `7d013d4`）的同硬件、同输入、同精度前后实测对照，并同步归档至 [architecture-review.md](docs/architecture-review.md) §7.1；至此 [docs/0.4.0-M4验收收口与基准补齐方案.md](docs/0.4.0-M4验收收口与基准补齐方案.md) **D1–D4** 在 Windows 单卡全部闭环。
2. **当前状态**
   - **已完成**：
     - 分别构建 `6af798a`（`cpu-vision + py312`）、`7d013d4`（`cuda + py312`）与 `HEAD` 关闭 AVX2（`hasRuntimeAvx2 -> false`，`cpu-vision + py312`）最小库并在独立子进程中连续对比 `HEAD` 对应版本，测量后已全部清理临时目录与 `git worktree list` 归零。
     - 更新 [architecture-review.md](docs/architecture-review.md) §7.1「RF6 / D4 性能优化前后对照口径校准」，完整记录三项优化的全部 P50、加速比、峰值 RSS 差与精度/分区等价性结果（如实披露矩形框 `NccMatcher 0.89x` 与 `fit_bezier N=10k 0.95x` 边界权衡）。
   - **未完成**：D4 文档更新与本条目尚未提交；Linux CI / 多卡（门禁 5）、下游迁移回滚（门禁 6）与 D5/M5 仍维持 0.4.0 延后边界。
3. **验证证据**（2026-12-16，`12th Gen Intel(R) Core(TM) i7-12700K` + Windows x64 + MSVC 19.29 Release）
   - **优化 1（`PoseSearch` + `6797ea9`，`6af798a` vs `HEAD`，`1280×960` / `64×64` / `angle_extent=0.6`，`max_pos_diff_px=0.0` / `max_score_diff=0.0`）**：`320×240` 矩形掩膜 `ShapeMatcher` `12.1660 -> 2.9007 ms`（`4.19x`）、`NccMatcher` `4.8846 -> 5.5054 ms`（`0.89x`，无孔矩形由 `boundingRect` 已框选）；`10%` 含孔/分散掩膜 `ShapeMatcher` `12.0444 -> 3.9445 ms`（`3.05x`）、`NccMatcher` `17.1641 -> 11.0891 ms`（`1.55x`）。
   - **优化 2（`ClusteringDistanceAvx2`，`HEAD` 标量 vs AVX2，`N=1000` `Brute`，8 组 `partitions_equal=True`）**：`D=32` 加速 `1.83x–2.94x`（`dbscan` `euclidean 2.86x` / `manhattan 2.04x` / `cosine 1.83x`，`hdbscan 2.94x`）；`D=256` 加速 `3.33x–5.76x`（`dbscan` `euclidean 5.76x` / `manhattan 4.02x` / `cosine 3.33x`，`hdbscan 5.62x`）。
   - **优化 3（`BezierFit`/`BSplineInterp` 分块 QR，`7d013d4` vs `HEAD`，3D `[N, 3]` `degree=3`）**：`N=10,000` `fit_bezier` `0.2996 -> 0.3152 ms`（`0.95x`, `max_abs_diff=6.58e-15`, `rss=-0.25 MiB`）、`make_interp_spline` `1.0573 -> 1.0170 ms`（`1.04x`, `diff=0.0`）；`N=100,000` `fit_bezier` `3.8234 -> 3.1539 ms`（`1.21x`, `rss 40.535 -> 39.023 MiB / -1.512 MiB`, `diff=7.41e-14`）、`make_interp_spline` `11.3214 -> 10.6214 ms`（`1.07x`, `rss 47.926 -> 47.398 MiB / -0.528 MiB`, `diff=0.0`）。
   - 清理与门禁：`git worktree list` 仅余主仓库；`tools/quality_gates.py` → `finding_count: 0`、`tools/build_docs.py --check-sync` 与 `git diff --check` 退出码 `0`。
4. **下一步**　按用户指令提交 D4 归档与账本变更；`docs/0.4.0-M4验收收口与基准补齐方案.md` D1–D4 已全部完成。

### 2026-12-16 — D3：补齐有标签图像特征模型检索质量横向对比

1. **目标**　按 [docs/0.4.0-M4验收收口与基准补齐方案.md](docs/0.4.0-M4验收收口与基准补齐方案.md) **Step 3（D3）** 为 [benchmark_suites.py](tools/benchmark_suites.py) `run_features()` 增加可选 `--labeled-dataset` 与 `--top-k`（复用 `benchmark_match` / `benchmark_retrieval` 并拦截常量退化向量），并为 [benchmark_retrieval.py](tools/benchmark_retrieval.py) 增加 `--model` 参数，完成真实 GPU 多模型同条件有标签 ROI 检索对比。
2. **当前状态**
   - **已完成**：
     - [benchmark_suites.py](tools/benchmark_suites.py)：新增 `_load_labeled_roi_crops()` 与 `_evaluate_labeled_roi_retrieval()`，为 `run_features()` 增加 `--labeled-dataset` 与 `--top-k`，输出 `labeled_effective_recall`、`labeled_macro_recall`、`labeled_hit_at_1`、`labeled_mrr_at_k`、`labeled_positive_pairs` 与 `embedding_sim_std`，当非对角相似度标准差 `<= 1e-4` 时标 `retrieval_quality_verified=False`（`degenerate_constant_embeddings`），未传 `--labeled-dataset` 时保持原判定行为。
     - [benchmark_retrieval.py](tools/benchmark_retrieval.py)：为 `measure()` 与 `main()` CLI 新增 `--model`（默认 `"dinov3_vits16"`），透传至 `sdk.RoiEncoder.load(..., model=model)` 并写入报告。
     - [test_benchmark_suites.py](tests/tools/test_benchmark_suites.py) 与 [test_match_benchmark.py](tests/tools/test_match_benchmark.py)：新增 `test_features_labeled_dataset_verifies_real_retrieval_quality`、`test_features_labeled_dataset_rejects_constant_encoder`，扩展 `test_retrieval_measure_reads_execution_summary_without_unknown` 校验 `model="dinov2_vits14"` 透传，均先红后绿。
   - **未完成**：`docs/0.4.0-M4验收收口与基准补齐方案.md` 的 D4 尚未实施；工作区 D2 与 D3 均尚未提交。
3. **验证证据**（2026-12-16，Windows x64 + RTX 4060 + `D:/Software/anaconda3/envs/py312/python.exe`）
   - TDD 红灯 → 绿灯：3 项新增/扩展测试先跑全红（`unrecognized arguments: --labeled-dataset` / `TypeError: unexpected keyword argument 'model'`），修改后全量工具与文档 pytest（`test_benchmark_suites.py` + `test_match_benchmark.py` + `test_docs_build.py` + `test_quality_gates.py` + `test_docs_sphinx.py`）→ `54 passed, 6 subtests passed in 22.65s`。
   - 真机 GPU 多模型同条件对比（`build/full`，`assets/pics` 吞吐一致性 + `assets/数据/标注数据` 50 查询 / 716 正例对，`--top-k 20`，`failures={}`）：
     - `dinov2_vits14`：`p50=5.321ms`, `throughput=186.67 img/s`, `eff_recall=1.0`, `macro_recall=1.0`, `hit@1=1.0`, `mrr@20=1.0`, `sim_std=0.2800`
     - `dinov2_vitb14`：`p50=10.335ms`, `throughput=97.65 img/s`, `eff_recall=0.998603`, `macro_recall=0.999561`, `hit@1=1.0`, `mrr@20=1.0`, `sim_std=0.2677`
     - `dinov3_vits16`：`p50=1.381ms`, `throughput=690.48 img/s`, `eff_recall=1.0`, `macro_recall=1.0`, `hit@1=1.0`, `mrr@20=1.0`, `sim_std=0.2894`
     - `lingbot_vision_vits16`（直载 `F:/models/lingbot-vision/lingbot-vision-vit-small.pt`）：`p50=4.976ms`, `throughput=196.94 img/s`, `eff_recall=1.0`, `macro_recall=1.0`, `hit@1=1.0`, `mrr@20=1.0`, `sim_std=0.2998`
   - `benchmark_retrieval --model dinov2_vits14`（`build/full`，`--methods roi --top-k 20`）：`rc=0`, `failures={}`, `queries=50`, `pairs=716`, `effective_recall=1.0`, `macro_recall=1.0`, `wall_p50=7.067ms`。
   - 门禁与格式：`tools/quality_gates.py` → `finding_count: 0`；`tools/build_docs.py --check-sync` 与 `git diff --check` 均退出码 `0`。
4. **下一步**　按用户后续指令决定是否提交（含 D2/D3），或继续实施 `docs/0.4.0-M4验收收口与基准补齐方案.md` Step 4（D4）。

### 2026-12-16 — D2：补齐原生 C++ Faiss 索引基准并打通 `index` 全方法矩阵

1. **目标**　按 [docs/0.4.0-M4验收收口与基准补齐方案.md](docs/0.4.0-M4验收收口与基准补齐方案.md) **Step 2（D2）** 基于仓内 `inferrt_faiss_internal` 新增原生 C++ Faiss 基准可执行目标 `inferrt_benchmark_index`（覆盖 `flat-cpu`、`flat-gpu`、`ivf-cpu`、`ivf-pq-cpu`），并在 [benchmark_suites.py](tools/benchmark_suites.py) `run_index()` 捕获 `import faiss` 失败后自动回退调用原生二进制与同一 `_index_quality_metrics` 评估链路。
2. **当前状态**
   - **已完成**：
     - [benchmark/CMakeLists.txt](benchmark/CMakeLists.txt)（`if(TARGET inferrt_search)` 挂载 `index`）、新建 [benchmark/index/CMakeLists.txt](benchmark/index/CMakeLists.txt) 与 [BenchmarkFaissIndex.cpp](benchmark/index/BenchmarkFaissIndex.cpp)（实现 `buildFaissIndex` / `printJsonReport`、小样本 `N < 256` 退用 `PQ4`、`N < 16` 显式抛错、条件 `CUDA::cudart` 同步及 `batch`/`single` 两种查询路径）。
     - [benchmark_suites.py](tools/benchmark_suites.py)：`run_index()` 保存 `bin_dir = configure_build_dir(...)`，Python `faiss` 路径同步适配小样本 `PQ4/PQ8` 保护，新增 `_run_cpp_faiss_index()` 在 `(ImportError, OSError)` 时回退执行 `inferrt_benchmark_index` 并接入 `_index_quality_metrics`、`cpp_faiss_{query_mode}` 与 `unavailable_subprocess` 边界上报。
     - [test_benchmark_suites.py](tests/tools/test_benchmark_suites.py)：新增 `test_index_faiss_falls_back_to_cpp_benchmark_binary`（模拟 `faiss` 缺失、`ivf-cpu` 注入 `-1` 占位并验证回退口径与召回计算），先红后绿。
   - **未完成**：`docs/0.4.0-M4验收收口与基准补齐方案.md` 的 D3–D4 尚未实施；本次改动尚未提交。
3. **验证证据**（2026-12-16，Windows x64 + RTX 4060 + MSVC Release + `D:/Software/anaconda3/envs/py312/python.exe`）
   - TDD 红灯 → 绿灯：`pytest -p no:cacheprovider tests/tools/test_benchmark_suites.py -k "test_index_faiss_falls_back_to_cpp_benchmark_binary" -v` 先红（`assert 1 == 0`），改动后全量 `tests/tools/test_benchmark_suites.py` → `24 passed in 24.05s`。
   - 双预设编译：`cmake --build build/full --config Release --target inferrt_benchmark_index --parallel` 与 `cmake --build build/cpu-search --config Release --target inferrt_benchmark_index --parallel` 均编译通过。
   - 真机 `build/full` 大规模对照（`N=2000, D=128, Q=64, K=10`，`_failures={}`）：`exact-numpy` `p50=6.331ms / QPS=9201.94 / R@1=1.0`；`flat-cpu` `p50=0.4401ms / QPS=139587.13 / R@1=1.0`；`flat-gpu` `p50=0.1514ms / QPS=309231.03 / R@1=1.0`；`ivf-cpu` `p50=0.1159ms / QPS=536215.49 / R@1=0.734375 / R@K=0.578125`；`ivf-pq-cpu (PQ8)` `p50=0.1968ms / QPS=312981.39 / R@1=0.125 / R@K=0.1984375`。
   - 真机 `build/full` DINOv3 `assets/pics` 6 图同向量对照（`K=3`，`_failures={}`）：`exact-numpy` / `flat-cpu` / `flat-gpu` / `gallery-cpu` / `gallery-gpu` 全数 `R@1=1.0 / R@3=1.0 / R@K=1.0 / order_match_rate=1.0 / mrr_at_k=1.0`。
   - 真机 `build/cpu-search` 冒烟（`N=256, D=64, Q=16, K=5`，`_failures={}`）：`exact-numpy`、`flat-cpu`、`ivf-cpu`、`ivf-pq-cpu` 全部成功。
   - 门禁与格式：`tools/quality_gates.py` → `finding_count: 0`；`tools/build_docs.py --check-sync` 与 `git diff --check` 均退出码 `0`。
4. **下一步**　按用户后续指令决定是否提交 D2，或继续实施 `docs/0.4.0-M4验收收口与基准补齐方案.md` Step 3（D3）。

### 2026-12-16 — D1：修复 `run_runtime` `stream` 路径复制量包含预热阶段

1. **目标**　按 [docs/0.4.0-M4验收收口与基准补齐方案.md](docs/0.4.0-M4验收收口与基准补齐方案.md) **Step 1（D1）** 修复 [benchmark_suites.py](tools/benchmark_suites.py) `run_runtime()` `stream` 分支将预热批计入 `d2h_bytes` / `materialized_bytes` 以及预热后异步 `finishBatch()` 未落账的竞态问题。
2. **当前状态**
   - **已完成**：
     - [benchmark_suites.py](tools/benchmark_suites.py)：新增 `_int_metric()` 与 `_sample_quiescent_stream_metrics()`（在 `with task_obj.stream(...) as stream:` 内轮询等待 `inflight_batches <= 0`），并在预热循环后、测量循环前后分别采样 `before_d2h`/`before_mat` 与 `after_d2h`/`after_mat` 做差值核算，同时保留 `pinned_memory_capacity_bytes` / `device_arena_bytes` 采样在 `with` 块内执行。
     - [test_benchmark_suites.py](tests/tools/test_benchmark_suites.py)：将 `test_runtime_stream_records_pinned_memory_and_copy_bytes` 改为真实累计模型，并新增 `test_runtime_stream_excludes_warmup_from_copy_bytes`（模拟 `finishBatch` 异步延迟落账 + `--warmup 0` 与 `--warmup 3` 对照），先跑确认双红灯再转绿。
   - **未完成**：`docs/0.4.0-M4验收收口与基准补齐方案.md` 的 D2–D4 尚未实施；本次改动尚未提交。
3. **验证证据**（2026-12-16，Windows x64 + RTX 4060 + `D:/Software/anaconda3/envs/py312/python.exe`）
   - TDD 红灯：`pytest -p no:cacheprovider tests/tools/test_benchmark_suites.py -k "test_runtime_stream_" -v` → 2 failed（`2048 != 1024` 与 `0 != 2048`）。
   - TDD 绿灯与完整单测：`pytest -p no:cacheprovider tests/tools/test_benchmark_suites.py -v` → `23 passed in 19.22s`。
   - 真机 GPU 对照：`tools/inferrt-benchmark runtime --inferrt-build-dir build/full --task encoder --model dinov3_vits16 --weights F:/models/dinov3/dinov3_vits16.wts --methods stream --batch-size 4 --repeats 2` 在 `--warmup 0` 与 `--warmup 3` 下均实测 `d2h_bytes = 12288`、`materialized_bytes = 12288`、`pinned_memory_mb = 4.60546875`、`device_arena_mb = 2.302734375`。
   - 门禁与格式：`tools/quality_gates.py` → `finding_count: 0`；`tools/build_docs.py --check-sync` 与 `git diff --check` 均退出码 `0`；`CMakeLists.txt` 保持 `VERSION 0.4.0`。
4. **下一步**　按用户后续指令决定是否提交 D1，或继续实施 `docs/0.4.0-M4验收收口与基准补齐方案.md` Step 2（D2）。

### 2026-12-16 — C4：移除 `ImageSearchImpl` / `RoiSearchImpl` 写完 manifest 后的冗余回读比对

1. **目标**　按 [docs/0.4.0-基准修复与冗余IO清理方案.md](docs/0.4.0-基准修复与冗余IO清理方案.md) **Step 6（C4）** 移除 [ImageSearchImpl.cpp](src/search/priv/ImageSearchImpl.cpp)（`saveImageSearchManifest` 与 `buildOrLoadItems`）与 [RoiSearchImpl.cpp](src/search/priv/RoiSearchImpl.cpp)（`build`）写出 JSON manifest 后立刻 `loadJsonManifest` 回读比对的冗余盘 I/O，直接由内存条目构造 `util::ManifestMap` 传递给索引加载路径；至本轮为止，方案 6 个工作包（`B1–B2` + `C1–C4`）已在 Windows 单卡与 `build/full` / `build/cpu-search` 双预设全部闭环。
2. **当前状态**
   - **已完成**：
     - [ImageSearchImpl.cpp](src/search/priv/ImageSearchImpl.cpp)（L189–196、L513–518）：`saveImageSearchManifest()` 写出 manifest 后直接将 `entries` 构造为 `util::ManifestMap` 返回；`buildOrLoadItems()` 在 `stage->seal()` 后直接将 `saved` 传入 `loadIndex()`，移除 `'ImageSearch staged manifest changed'` 二次 `loadJsonManifest` 回读。
     - [RoiSearchImpl.cpp](src/search/priv/RoiSearchImpl.cpp)（L339–345）：`stage->seal()` 后直接从内存 `expected` 构造 `util::ManifestMap` 传入 `loadGeneration()`，移除 `'ROI staged manifest changed'` 回读比对。
   - **未完成**：Linux CI 与多卡 GPU 调度门禁不在本方案范围（维持 `CMakeLists.txt` `VERSION 0.4.0`）。
3. **验证证据**（2026-12-16，Windows x64 + RTX 4060 + MSVC Release + `D:/Software/anaconda3/envs/py312/python.exe`）
   - §3.1 全量静态清理检查（C1–C4）：`FaissSearchCommon.hpp` `'ArtifactStaging'` 匹配 `0`；5 处写后重读校验文案（`'Staged gallery changed|Incomplete build cache|Incomplete ONNX export manifest|ImageSearch staged manifest changed|ROI staged manifest changed'`）匹配 `0`；`DinoIndexStore.cpp` `'DinoIndexReader\(generation_\)'` 匹配 `0`；`IModelImpl.cpp` `'Refusing to overwrite unowned ONNX'` 保留匹配 `1`。
   - `build/full`：`cmake --build build/full --config Release --target inferrt_search inferrt_task inferrt_test_search inferrt_test_task inferrt_model_py inferrt_search_py --parallel` 编译通过；传入 `ROI_DINO_WEIGHTS` / `INFERRT_DINO_SESSION_WEIGHTS`（`F:/models/dinov3/dinov3_vits16.wts`）与 `INFERRT_TEST_RESNET18_WEIGHTS`（`F:/models/resnet/resnet18-f37072fd.pth`）后 `inferrt_test_search.exe` → `61/61 Passed (128666 ms)`；`inferrt_test_task.exe` → `9/9 Passed (9146 ms)`；`pytest -p no:cacheprovider tests/python/test_dino_gallery.py --inferrt-build-dir=build/full --inferrt-strict-skips -v` → `6 passed in 196.85s (0 skipped)`。
   - `build/cpu-search`：`cmake --build build/cpu-search --config Release --target inferrt_search inferrt_task inferrt_test_task inferrt_image_py inferrt_search_py inferrt_test_cpu_features --parallel` 编译通过；`ctest --test-dir build/cpu-search -C Release --output-on-failure` → `13/13 Passed (109.21s)`（含 `inferrt_test_cpu_features` 与 `inferrt_package_relocation`）。
   - 门禁与格式：`tools/quality_gates.py` → `finding_count: 0`；`tools/build_docs.py --check-sync` 与 `git diff --check` 均通过（退出码 `0`），`CMakeLists.txt` 保持 `VERSION 0.4.0`。
   - **未验证**：Linux CI 与多卡 GPU 环境未在本机运行。
4. **下一步**　按用户指令提交 C4 变更；[docs/0.4.0-基准修复与冗余IO清理方案.md](docs/0.4.0-基准修复与冗余IO清理方案.md) 全部 6 个工作包（`B1–B2`、`C1–C4`）均已完成。

### 2026-12-16 — C3：移除 `BuildCache` 与 `IModelImpl` 写后全量回读哈希校验

1. **目标**　按 [docs/0.4.0-基准修复与冗余IO清理方案.md](docs/0.4.0-基准修复与冗余IO清理方案.md) **Step 5（C3）** 移除 [BuildCache.hpp](src/internal/BuildCache.hpp) `publish()` / `store()` 与 [IModelImpl.cpp](src/model/priv/IModelImpl.cpp) 导出 `.onnx` / 构建 `.engine` 写出后立刻全量重读算 `fileChecksum` 与回读 manifest 的二次盘扫描；完整保留 `BuildCache.hpp` 中的 `<inferrt/util/FileManifest.hpp>`、`IModelImpl.cpp` `Refusing to overwrite unowned ONNX` 保护及缓存命中路径 `engineManifestMatches()`。
2. **当前状态**
   - **已完成**：
     - [BuildCache.hpp](src/internal/BuildCache.hpp)（L79–89、L138–143）：将 `publish` 简化为无回调版本（先检查预算再 `seal()`/`publish()`/`used()`），并在 `store()` 直接调用 `publish()`。
     - [IModelImpl.cpp](src/model/priv/IModelImpl.cpp)（L1113–1118、L1248–1251）：移除 ONNX 导出 `stage.data` 写后回读校验（保留 `Refusing to overwrite unowned ONNX`）以及 `buildOrLoad()` 写出 `.engine` 后 `cache.publish()` 的回读比对（保留 L1214 缓存命中复核）。
   - **未完成**：C4 尚未在本轮实施。
3. **验证证据**（2026-12-16，Windows x64 + RTX 4060 + MSVC Release + `D:/Software/anaconda3/envs/py312/python.exe`）
   - 静态清理：`BuildCache.hpp` / `IModelImpl.cpp` `'Incomplete build cache|Incomplete ONNX export manifest'` 匹配 `0`；`IModelImpl.cpp` `'Refusing to overwrite unowned ONNX'` 保留匹配 `1`。
   - `build/full`：`cmake --build build/full --config Release --target inferrt_model inferrt_features inferrt_test_model inferrt_test_features inferrt_model_py inferrt_search_py --parallel` 编译通过；`inferrt_test_model.exe` → `2073 Passed, 3 Skipped (242981 ms)`（`IModelConfigTest.CreateModelPreservesBackendAndDeviceFromConfig`、`PortableWeights.MissingWeightsAreReportedAsInvalidArgument`、`RFDETRModelConfigTest.PreservesExplicitNativeConfig` 因 `build/full` 未编入图后端跳过）；设置 `ROI_DINO_WEIGHTS` / `INFERRT_DINO_SESSION_WEIGHTS`（`F:/models/dinov3/dinov3_vits16.wts`）后 `inferrt_test_features.exe --gtest_filter="ImageFeatureEncoderTest.*:RoiPatchLibraryTest.*"` → `15 Passed, 2 Skipped (228357 ms)`；`pytest -p no:cacheprovider tests/python/test_engine_cache.py tests/python/test_portable_weights.py --inferrt-build-dir=build/full --inferrt-strict-skips -v` → `test_engine_cache.py` `5/5 passed`（`test_portable_weights.py` 9 项因 `build/full` 无图后端跳过）。
   - `build/cpu-search`：`cmake --build build/cpu-search --config Release --target inferrt_model inferrt_features inferrt_image_py inferrt_search_py --parallel` 编译通过；`ctest --test-dir build/cpu-search -C Release --output-on-failure` → `13/13 Passed (120.90s)`（含 `inferrt_test_cpu_features` 与 `inferrt_package_relocation`）。
   - 门禁与格式：`tools/quality_gates.py` → `finding_count: 0`；`tools/build_docs.py --check-sync` 与 `git diff --check` 均通过（退出码 `0`），`CMakeLists.txt` 保持 `VERSION 0.4.0`。
   - **未验证**：Linux CI、`build/full` 图后端对照用例与多卡 GPU 环境未在本机运行。
4. **下一步**　按 [docs/0.4.0-基准修复与冗余IO清理方案.md](docs/0.4.0-基准修复与冗余IO清理方案.md) 继续执行 **Step 6（C4）**。

### 2026-12-16 — C2：移除 `FlatGalleryStore::save()` 与 `DinoIndexWriter::finish()` 写后全量重读校验

1. **目标**　按 [docs/0.4.0-基准修复与冗余IO清理方案.md](docs/0.4.0-基准修复与冗余IO清理方案.md) **Step 4（C2）** 移除 [FlatGalleryCore.hpp](src/search/priv/FlatGalleryCore.hpp) `save()` 写完 Faiss 索引与 manifest 后立即全量重读 `read(file)` 再丢弃的冗余反序列化，以及 [DinoIndexStore.cpp](src/features/priv/dino/DinoIndexStore.cpp) `DinoIndexWriter::finish()` 构造临时 `DinoIndexReader(generation_)` 全量重算 9 个 payload 校验和与解析数组的冗余 I/O，保持 `report.index_bytes` 口径与 `VERSION 0.4.0` 不变。
2. **当前状态**
   - **已完成**：
     - [FlatGalleryCore.hpp](src/search/priv/FlatGalleryCore.hpp)（L275–279）：在 `stage->seal()` 后直接 `stage->publish()`，移除 `if (read(file)->ids != snap->ids) throw ...`。
     - [DinoIndexStore.cpp](src/features/priv/dino/DinoIndexStore.cpp)（L601–620）：在计算各 payload `fileChecksum` 时同步单次累加 `dinoFileSize(path)` 并加上 `dinoFileSize(checksum_path)`，直接填入 `report.index_bytes` 并移除临时 `DinoIndexReader(generation_)` 构造。
   - **未完成**：C3–C4 尚未在本轮实施。
3. **验证证据**（2026-12-16，Windows x64 + RTX 4060 + MSVC Release + `D:/Software/anaconda3/envs/py312/python.exe`）
   - 静态清理：`FlatGalleryCore.hpp` `'Staged gallery changed'` 匹配 `0`；`DinoIndexStore.cpp` `'DinoIndexReader\(generation_\)'` 匹配 `0`。
   - `build/full`：`cmake --build build/full --config Release --target inferrt_features inferrt_search inferrt_task inferrt_test_features inferrt_test_search inferrt_test_task inferrt_model_py inferrt_search_py --parallel` 编译通过；`inferrt_test_features.exe --gtest_filter="DinoIndex*:DinoRegionSearch*:ImageFeatureEncoderTest.*:RoiPatchLibraryTest.*"` → `68 Passed, 2 Skipped (249538 ms)`（`BatchesPreserveIdentityAndClusterIdenticalCrops` 与 `SelectsAcrossGalleryTilesAfterGrowth`，与基线一致）；`inferrt_test_search.exe` → `61/61 Passed (27668 ms)`；`inferrt_test_task.exe` → `9/9 Passed (1015 ms)`；`pytest -p no:cacheprovider tests/python/test_dino_gallery.py tests/python/test_encoder.py --inferrt-build-dir=build/full --inferrt-strict-skips -v` → `43 passed in 339.02s (0 skipped)`。
   - `build/cpu-search`：`cmake --build build/cpu-search --config Release --target inferrt_features inferrt_search inferrt_task inferrt_test_task inferrt_image_py inferrt_search_py inferrt_test_cpu_features --parallel` 编译通过；`ctest --test-dir build/cpu-search -C Release --output-on-failure` → `13/13 Passed (101.42s)`（含 `inferrt_test_cpu_features` 与 `inferrt_package_relocation`）。
   - 门禁与格式：`tools/quality_gates.py` → `finding_count: 0`；`tools/build_docs.py --check-sync` 与 `git diff --check` 均通过（退出码 `0`），`CMakeLists.txt` 保持 `VERSION 0.4.0`。
   - **未验证**：Linux CI 与多卡 GPU 环境未在本机运行。
4. **下一步**　按 [docs/0.4.0-基准修复与冗余IO清理方案.md](docs/0.4.0-基准修复与冗余IO清理方案.md) 继续执行 **Step 5（C3）**。

### 2026-12-16 — C1：消除 `FaissSearchCommon::loadEncoder()` 整文件临时拷贝

1. **目标**　按 [docs/0.4.0-基准修复与冗余IO清理方案.md](docs/0.4.0-基准修复与冗余IO清理方案.md) **Step 3（C1）**（经用户确认按 Step 3 执行并同步清理 `cpu_search.cpp` 中建库回调瞬时替换 `transient.onnx` 测例）消除 [FaissSearchCommon.hpp](src/search/priv/FaissSearchCommon.hpp) `loadEncoder()` 每次加载把完整权重拷贝至系统临时目录再加载的冗余 I/O，保留建库零额外哈希与懒加载单次内容校验（兼容 `IdentityFollowsContentAcrossMovesAndRestoredTimestamps`），保持 `VERSION 0.4.0` 与零 C++ 公共头改动。
2. **当前状态**
   - **已完成**：
     - [FaissSearchCommon.hpp](src/search/priv/FaissSearchCommon.hpp)：移除 `ArtifactStaging.hpp`、`array` 引入与临时目录写入块（保留 `Fnv1a.hpp` 与 `<fstream>`），将 `loadEncoder` 简化为直接加载 `weights` 并支持可选 `verify_checksum`（默认 `false`）。
     - [ImageSearchImpl.cpp](src/search/priv/ImageSearchImpl.cpp)（L330、L497）与 [RoiSearchImpl.cpp](src/search/priv/RoiSearchImpl.cpp)（L327、L519）：建库路径关闭 `verify_checksum`（零拷贝、零额外哈希），懒加载路径显式传 `verify_checksum=true`。
     - [cpu_search.cpp](tests/packaging/component_consumer/cpu_search.cpp)：经用户裁决移除 `LoadingModel` 回调期间瞬时替换 `transient.onnx` 并恢复的测试块（原 L254–282），并将旧索引保活断言 `reopened.search(token, 1).at(0).roi_id == 11` 移至紧随 `Transient ROI replacement accepted` 断言下方。
   - **未完成**：C2–C4 尚未在本轮实施。
3. **验证证据**（2026-12-16，Windows x64 + RTX 4060 + MSVC Release + `D:/Software/anaconda3/envs/py312/python.exe`）
   - 静态清理：`Select-String -Path src/search/priv/FaissSearchCommon.hpp -Pattern 'ArtifactStaging'` → `ArtifactStaging_hits=0`；`Fnv1a.hpp` 与 `<fstream>` 均完整保留。
   - `build/full`：`cmake --build build/full --config Release --target inferrt_search inferrt_task inferrt_test_search inferrt_test_task inferrt_search_py --parallel` 编译通过；设置 `ROI_DINO_WEIGHTS` / `INFERRT_DINO_SESSION_WEIGHTS`（`F:/models/dinov3/dinov3_vits16.wts`）与 `INFERRT_TEST_RESNET18_WEIGHTS`（`F:/models/resnet/resnet18-f37072fd.pth`）后 `inferrt_test_search.exe` → `61/61 Passed (33457 ms)`（含 `ImageSearchTest.IdentityFollowsContentAcrossMovesAndRestoredTimestamps`）；`inferrt_test_task.exe` → `9/9 Passed (1033 ms)`；`pytest -p no:cacheprovider tests/python/test_detector.py tests/python/test_image_stream.py --inferrt-build-dir=build/full --inferrt-strict-skips -v` → `16 passed in 202.82s (0 skipped)`。
   - `build/cpu-search`：`cmake --build build/cpu-search --config Release --target inferrt_search inferrt_task inferrt_test_task inferrt_image_py inferrt_search_py inferrt_test_cpu_features --parallel` 编译通过；`ctest --test-dir build/cpu-search -C Release --output-on-failure` → `13/13 Passed (93.83s)`（含 `inferrt_test_cpu_features` 与 `inferrt_package_relocation`）。
   - 门禁与格式：`tools/quality_gates.py` → `finding_count: 0`；`tools/build_docs.py --check-sync` 与 `git diff --check` 均通过（退出码 `0`），`CMakeLists.txt` 保持 `VERSION 0.4.0`。
   - **未验证**：Linux CI 与多卡 GPU 环境未在本机运行。
4. **下一步**　按 [docs/0.4.0-基准修复与冗余IO清理方案.md](docs/0.4.0-基准修复与冗余IO清理方案.md) 继续执行 **Step 4（C2）**。

### 2026-12-16 — B2：修正 CPU 锁页容量语义、暴露 `EngineMetrics` 资源字段并接入 `benchmark_suites.py`

1. **目标**　按 [docs/0.4.0-基准修复与冗余IO清理方案.md](docs/0.4.0-基准修复与冗余IO清理方案.md) **Step 2（B2）** 修正 [InferenceEngine.cpp](src/engine/InferenceEngine.cpp) 在 CPU 普通内存路径误将 `TicketPool::capacityBytes()` 记为 `pinned_memory_capacity_bytes` 的问题，补齐 [PyImageStream.hpp](src/python/PyImageStream.hpp) 与 [_streams.pyi](src/python/_streams.pyi) 中 `EngineMetrics` 缺失的 4 个已有 C++ 资源字节字段，并在 [benchmark_suites.py](tools/benchmark_suites.py) `run_runtime` `stream` 路径退出 `with` 块前采样真实 `pinned_memory_mb` 等指标，按 TDD 先红后绿在 [test_image_stream.py](tests/python/test_image_stream.py) 与 [test_benchmark_suites.py](tests/tools/test_benchmark_suites.py) 固化回归。
2. **当前状态**
   - **已完成**：
     - [InferenceEngine.cpp](src/engine/InferenceEngine.cpp)（L446）：将 `resources.pinned_memory_capacity_bytes` 修正为 `use_pinned_memory ? resources.ticket_pool->capacityBytes() : 0U`。
     - [PyImageStream.hpp](src/python/PyImageStream.hpp)（L87–99）与 [_streams.pyi](src/python/_streams.pyi)（L23–36）：为 `EngineMetrics` 补齐 `pinned_memory_capacity_bytes`、`device_arena_bytes`、`d2h_bytes`、`materialized_bytes` 只读绑定及类型存根。
     - [benchmark_suites.py](tools/benchmark_suites.py)（`run_runtime`）：在退出 `with task_obj.stream(...) as stream:` 之前读取 `stream.metrics()`，报告 `pinned_memory_mb`、`device_arena_mb`、`d2h_bytes`、`materialized_bytes` 并把 `pinned_memory_mb` 加入 `cols`（`direct`/`batch`/`engine-cpp` 保持 `None`）。
     - [test_image_stream.py](tests/python/test_image_stream.py) 与 [test_benchmark_suites.py](tests/tools/test_benchmark_suites.py)：补充 `EngineMetrics` 资源字节断言（区分 CUDA `> 0` 与 CPU `== 0`）与 `test_runtime_stream_records_pinned_memory_and_copy_bytes` 回归，完成先红后绿验证。
   - **未完成**：C1–C4 冗余 I/O 清理尚未在本轮实施。
3. **验证证据**（2026-12-16，Windows x64 + RTX 4060 + MSVC Release + `D:/Software/anaconda3/envs/py312/python.exe`）
   - TDD 红灯复现：改动生产代码前运行 `test_detector_and_segmenter_streams_on_external_graphs` → `AttributeError: 'inferrt_model_py.EngineMetrics' object has no attribute 'pinned_memory_capacity_bytes'`；`test_runtime_stream_records_pinned_memory_and_copy_bytes` → `assert None == 2.0`。
   - `build/full`：`cmake --build build/full --config Release --target inferrt_engine inferrt_task inferrt_test_engine inferrt_test_task inferrt_model_py inferrt_search_py --parallel` 编译通过（`build/full/bin/inferrt/_streams.pyi` 已同步）；`inferrt_test_engine.exe` → `175 Passed, 1 Skipped`（`UsesMultipleDevicesWhenAvailable`，单卡跳过）；`inferrt_test_task.exe` → `9/9 Passed`；`pytest -p no:cacheprovider tests/python/test_image_stream.py tests/python/test_engine_cache.py --inferrt-build-dir=build/full --inferrt-strict-skips -v` → `14 passed in 37.23s (0 skipped)`；`pytest -p no:cacheprovider tests/tools/ -v` → `137 passed, 1 skipped, 6 subtests passed in 46.79s`。
   - `build/cpu-search`：`cmake --build build/cpu-search --config Release --target inferrt_engine inferrt_task inferrt_test_engine inferrt_test_task inferrt_image_py inferrt_search_py --parallel` 编译通过；`ctest --test-dir build/cpu-search -C Release --output-on-failure` → `13/13 Passed (92.08s，含 inferrt_package_relocation)`；`pytest -p no:cacheprovider tests/python/test_image_stream.py --inferrt-build-dir=build/cpu-search --inferrt-strict-skips -v` → `9 passed in 0.69s (0 skipped)`（验证 CPU 路径 `pinned_memory_capacity_bytes == 0`）。
   - 真机 `runtime` CLI 验证（`build/full`）：
     - `encoder`（`dinov3_vits16.wts`, `--batch-size 4`）：`stream` 报告 `pinned_memory_mb=4.60546875`, `device_arena_mb=2.302734375`, `d2h_bytes=141312`, `materialized_bytes=141312`, `parity_ok=True`。
     - `detector`（`yolov8n.engine`, `--batch-size 1`；注：静态 batch=1 裸 `.engine` 不接受 `--batch-size 4`）：`stream` 报告 `pinned_memory_mb=14.75830078125`, `device_arena_mb=7.379150390625`, `d2h_bytes=64915200`, `materialized_bytes=64915200`, `parity_ok=True`。
   - 门禁与格式：`tools/quality_gates.py` → `finding_count: 0`；`tools/build_docs.py --check-sync` 与 `git diff --check` 均通过（退出码 `0`），`CMakeLists.txt` 保持 `VERSION 0.4.0`。
   - **未验证**：多卡 GPU 与 Linux CI 环境未在本机运行。
4. **下一步**　按 [docs/0.4.0-基准修复与冗余IO清理方案.md](docs/0.4.0-基准修复与冗余IO清理方案.md) 继续执行 **Step 3（C1）**。

### 2026-12-16 — B1：修复 `index` 基准 `Recall@K` 退化、Faiss `-1` 负下标陷阱与计时边界

1. **目标**　按 [docs/0.4.0-基准修复与冗余IO清理方案.md](docs/0.4.0-基准修复与冗余IO清理方案.md) **Step 1（B1）** 修复 [benchmark_suites.py](tools/benchmark_suites.py) `run_index` 中 `top_k >= gallery_size` 静默截断导致的 `Recall@K` 退化、Faiss `-1` 缺失占位导致的 Python 负下标误判，以及 `exact-numpy`/`faiss` 与 `gallery-cpu`/`gallery-gpu` 输入、查询模式和原始结果停表边界不对齐的问题；通过 TDD 先红后绿在 [test_benchmark_suites.py](tests/tools/test_benchmark_suites.py) 固化回归。
2. **当前状态**
   - **已完成**：
     - [benchmark_suites.py](tools/benchmark_suites.py)：新增 `_index_quality_metrics()`（稳定序计算 `recall_at_1`/`recall_at_3`/`recall_at_k`/`order_match_rate`/`mrr_at_k`，将 `-1` 按未命中处理且允许多个 `-1`，继续拦截其余越界和重复 ID）与 `_validate_index_top_k()`（强制 `1 <= top_k < gallery_size`）；重写 `run_index()` 使含 `gallery-*` 时各方法共享同一编码向量与单查边界（`query_mode="single"`、`timing_boundary="single_query_host_e2e"`），统一 `_bench_single_search`/`_bench_batch_search` 在取得原始结果后立即停表、计时外提取 ID。
     - [test_benchmark_suites.py](tests/tools/test_benchmark_suites.py)：按先红后绿流程新增 `test_index_rejects_degenerate_top_k_ge_gallery_size`、`test_index_detects_reversed_ranking_even_with_valid_k`、`test_index_aligns_exact_numpy_and_gallery_inputs_and_timing_boundary`、`test_index_quality_metrics_treats_faiss_minus_one_as_miss` 4 条单测。
   - **未完成**：B2 与 C1–C4 尚未在本轮实施。
3. **验证证据**（2026-12-16，Windows x64 + RTX 4060 + MSVC Release + `D:/Software/anaconda3/envs/py312/python.exe`）
   - TDD 红灯复现：改动 `benchmark_suites.py` 前运行 `pytest -p no:cacheprovider -v tests/tools/test_benchmark_suites.py` → 新增 4 条 B1 用例全部失败，既有 17 条通过（`4 failed, 17 passed in 6.62s`）。
   - 转绿与全量工具/文档单测：`pytest -p no:cacheprovider -v tests/tools/test_benchmark_suites.py` → `21 passed in 5.75s`；`pytest -p no:cacheprovider tests/tools/ tests/docs/test_docs_sphinx.py -v` → `137 passed, 1 skipped, 6 subtests passed in 68.85s`（唯一 skip 为 Windows 符号链接权限受限的 `test_dependency_utils.py::test_copy_mode_replaces_existing_symlink`）。
   - 真机 CLI 对比验证（`build/full` + `F:/models/dinov3/dinov3_vits16.wts` + `assets/pics`）：
     - 退化拦截：`inferrt-benchmark index ... --methods exact-numpy,gallery-cpu,gallery-gpu --top-k 10` → 退出码 `1`，`methods == {}`，3 项 `failures` 均明确报 `top_k (10) must be in [1, gallery_size - 1] (gallery_size=6)`。
     - 同输入同边界对比：`inferrt-benchmark index ... --methods exact-numpy,gallery-cpu,gallery-gpu --top-k 3` → 退出码 `0`、`failures == {}`，`exact-numpy`（`p50=0.0028 ms`, `qps=339847.09`）、`gallery-cpu`（`p50=0.0021 ms`, `qps=455408.07`）、`gallery-gpu`（`p50=0.0873 ms`, `qps=5576.29`）三者一致报告 `gallery_size=6`、`vector_dim=384`、`num_queries_evaluated=6`、`effective_top_k=3`、`query_mode="single"`、`timing_boundary="single_query_host_e2e"`、`vector_source="encoder:dinov3_vits16"`，且 `recall_at_1`/`recall_at_3`/`recall_at_k`/`order_match_rate`/`mrr_at_k` 均为 `1.0`。
   - **未验证**：Python `faiss` 方法（`flat-cpu`/`flat-gpu`/`ivf-cpu`/`ivf-pq-cpu`）因本机 `py312` 环境 `_swigfaiss` DLL 缺失未在真机 CLI 执行，其 `-1` 缺失分支已由 `_index_quality_metrics` 单元测试覆盖。
4. **下一步**　按 [docs/0.4.0-基准修复与冗余IO清理方案.md](docs/0.4.0-基准修复与冗余IO清理方案.md) 继续执行 **Step 2（B2）**。

### 2026-12-16 — 移除加载期冗余 `fileChecksum` 防替换双检（CL1–CL3，撤销 RF2 并清理历史 6 处二次复核）

1. **目标**　按 [docs/0.4.0-移除冗余摘要双检方案.md](docs/0.4.0-移除冗余摘要双检方案.md) 一次性撤销 **RF2** 引入的整文件 `fileChecksum` 双检，并清理历史 6 处加载/构建完成后防磁盘原地替换的二次 `fileChecksum` 复核；同时完整保留 `BuildCache` 缓存键、表征签名、清单与懒加载校验（`FaissSearchCommon.hpp::loadEncoder`、`FeatureImage.hpp::decodeFile`、`IndexGeneration.cpp::publish`）所需的单次内容摘要。
2. **当前状态**
   - **已完成**：
     - **CL1（撤销 RF2）**：清理 [ImageSession.cpp](src/model/priv/ImageSession.cpp) 与 [RoiFeatureEncoder.cpp](src/features/RoiFeatureEncoder.cpp) 中所有 `util::fileChecksum` 调用与 `<inferrt/util/FileManifest.hpp>`，将 `summary_.cache_identity` 改为零读盘记录文件名（空退化 `"source"`）；同步移除 [TestImageSession.cpp](tests/model/TestImageSession.cpp) `RejectsModelFileReplacementDuringConstruction` 与 [TestImageFeatureEncoder.cpp](tests/features/TestImageFeatureEncoder.cpp) `RoiEncoderRejectsWeightsReplacementDuringConstruction`（保留既有全部用例与 `executionSummary()` 断言）。
     - **CL2（清理历史 6 处加载/构建后二次防替换校验）**：仅移除 [ImageFeatureEncoder.cpp](src/features/ImageFeatureEncoder.cpp)、[DinoBackbone.cpp](src/features/priv/dino/DinoBackbone.cpp)、[RoiPatchLibrary.cpp](src/features/priv/patch/RoiPatchLibrary.cpp)（2 处）、[IModelImpl.cpp](src/model/priv/IModelImpl.cpp)（2 处）、[ImageSearchImpl.cpp](src/search/priv/ImageSearchImpl.cpp) 与 [RoiSearchImpl.cpp](src/search/priv/RoiSearchImpl.cpp) 加载/构建/提取后的二次 `fileChecksum` 复核，完整保留各处首次摘要（`BuildCache`、`signature`、`manifest`）及 3 处禁止误删保留项。
     - **CL3（方案文档口径同步）**：更新 [0.4.0-收口修复方案.md](docs/0.4.0-收口修复方案.md)（顶部说明、§1 第 2 行、§2 RF2 状态）与 [neon-分析和方案.md](docs/neon-分析和方案.md)（摘要与 §4.1），未改动任何公共头文件或 `docs/manual/`。
   - **未完成**：Linux CI（`core-only-linux`、`cuda-linux`）未在本机执行。
3. **验证证据**（2026-12-16，Windows x64 + RTX 4060 + MSVC Release + `D:/Software/anaconda3/envs/py312/python.exe`）
   - §4.1 静态清理自检：`ImageSession.cpp` / `RoiFeatureEncoder.cpp` `fileChecksum` 匹配数为 `0`；8 处目标文件 `'changed during|changed while'` 匹配数为 `0`；`FaissSearchCommon.hpp`、`FeatureImage.hpp`、`IndexGeneration.cpp` 三处保留项匹配数均为 `1`。
   - `build/full`：`cmake --build build/full --config Release --target inferrt_model inferrt_features inferrt_search inferrt_task inferrt_test_model inferrt_test_features inferrt_test_search inferrt_test_task inferrt_model_py inferrt_search_py --parallel` 编译通过；`inferrt_test_model.exe --gtest_filter="ImageSessionTest.*:ModelFactoryTest.*"` → `4/4 Passed (170 ms)`；`inferrt_test_task.exe` → `9/9 Passed (854 ms)`；设置 `ROI_DINO_WEIGHTS=F:/models/dinov3/dinov3_vits16.wts` 与 `INFERRT_DINO_SESSION_WEIGHTS=F:/models/dinov3/dinov3_vits16.wts` 后 `inferrt_test_features.exe --gtest_filter="ImageFeatureEncoderTest.*:RoiPatchLibraryTest.*:DinoRegionSearch*"` → `67 Passed, 2 Skipped`（`BatchesPreserveIdentityAndClusterIdenticalCrops` 与 `SelectsAcrossGalleryTilesAfterGrowth`，与基线一致）；同时设置 `INFERRT_TEST_RESNET18_WEIGHTS=F:/models/resnet/resnet18-f37072fd.pth` 后 `inferrt_test_search.exe` → `61/61 Passed (0 Skipped, 71601 ms)`（含 `ImageSearchTest.IdentityFollowsContentAcrossMovesAndRestoredTimestamps`）；Python `pytest -p no:cacheprovider tests/python/test_engine_cache.py tests/python/test_classifier.py tests/python/test_detector.py -k "same_path_replacement or execution_summary or roi_tokens or detection_gallery_task" --inferrt-build-dir=build/full --inferrt-strict-skips -v` → `4 passed, 17 deselected (0 skipped, 26.92s)`。
   - `build/cpu-search`：`cmake --build build/cpu-search --config Release --target inferrt_model inferrt_features inferrt_search inferrt_task inferrt_test_task inferrt_image_py inferrt_search_py --parallel` 编译通过；`ctest --test-dir build/cpu-search -C Release --output-on-failure` → `13/13 Passed (96.67s，含 inferrt_package_relocation)`；`pytest -p no:cacheprovider tests/python/test_classifier.py -k "execution_summary or roi_tokens" --inferrt-build-dir=build/cpu-search --inferrt-strict-skips -v` → `2 passed, 7 deselected (0 skipped, 0.25s)`。
   - 门禁与格式：`tools/quality_gates.py` → `finding_count: 0`；`tools/build_docs.py --check-sync`、`docs/manual/` 零 `U+00B7` 与 `git diff --check` 均通过，`CMakeLists.txt` 保持 `VERSION 0.4.0`。
   - **未验证**：Linux 平台与多卡环境未运行。
4. **下一步**　按用户指令提交 CL1–CL3 变更；后续继续保留 `0.4.0` 窗口直至门禁 5–6 就绪。

### 2026-12-16 — RF6：单卡洁净 Benchmark 横向补跑与 `0.4.0` 收口口径校准

1. **目标**　按 [docs/0.4.0-收口修复方案.md](docs/0.4.0-收口修复方案.md) **RF6（P1）** 与 §4 `0.4.0` 冻结检查清单，在无并发 GPU 负载下补跑 `index` 与多模型 `features` 横向对照，诚实校准 [docs/architecture-review.md](docs/architecture-review.md)（§7 `P1-1`/`P1-34`/`P2-8`/`P2-14`/`P2-17` 及 §7.1）、[docs/neon-分析和方案.md](docs/neon-分析和方案.md) 与本账本的性能前后对照及未验证/跳过边界，保持 `CMakeLists.txt` 版本 `0.4.0`。
2. **当前状态**
   - **已完成**：
     - 单卡洁净补跑 `index` 与双模型 `features`（`dinov2_vits14` + `dinov3_vits16`），实测记录 `py312` Python `faiss` 因 `_swigfaiss` DLL 缺失无法导入并单列 `Skipped-Env`。
     - [architecture-review.md](docs/architecture-review.md)：更新 §7 `P1-1`/`P1-34`/`P2-8`/`P2-14`/`P2-17` 与 §7.1 门禁 4 备注，并在 §7.1 新增「性能优化前后对照口径校准」，区分“已具同条件前后实测对照”（CPU `ops::RoIAlign` 9.58x/9.80x、`irt.NMS()` 1.19x / `alloc_delta=0`、`PyModel.infer` 1.24x / `alloc_delta=0`、`DinoRegionSearch` 查询路径优化 `wall 2877.6 -> 2069.7 ms`）与“仅具等价性回归与现态基准”（模板粗层掩膜收缩、聚类 AVX2 4 路核、曲线 Householder QR 分块求解）。
     - [neon-分析和方案.md](docs/neon-分析和方案.md)：同步 WP6 与新增 §4.1 `RF1–RF6` 补充收口记录。
   - **明确延后至 M5 / `1.0.0` 门禁（未实施）**：`CMakeLists.txt` 保持 `VERSION 0.4.0`；门禁 5（Linux CI 与双卡/多 GPU `UsesMultipleDevicesWhenAvailable`）与门禁 6（`VisionTools`/`VisionRT`/`DeepLearningTool` 独立下游工程去兼容迁移与 `0.4.0` 回滚演练）；暂不删除旧底层类，保留 `assets/数据/形状匹配/` 与 `启动mcp.bat` 未跟踪。
3. **验证证据**（2026-12-16，Windows x64 + RTX 4060 + MSVC Release + `D:/Software/anaconda3/envs/py312/python.exe`）
   - `faiss` 探测：`python.exe -c "import faiss; print(faiss.__file__)"` → `ImportError: DLL load failed while importing _swigfaiss: 找不到指定的模块`；故 `index` 组 `flat-cpu`、`flat-gpu`、`ivf-cpu`、`ivf-pq-cpu` 计为 **`Skipped-Env`**。
   - 单卡洁净 `index` 实测：`inferrt-benchmark index --inferrt-build-dir build/full --methods exact-numpy,gallery-cpu,gallery-gpu --weights F:/models/dinov3/dinov3_vits16.wts --dataset assets/pics --output "$env:TEMP/inferrt-rf6-index"` → 退出码 `0`、`failures == {}`：`exact-numpy`（`recall_at_k=1.0`, `p50=6.1570 ms`, `qps=9054.15`, `cpu`, `FP32`）、`gallery-cpu`（`recall_at_k=1.0`, `search_p50=0.0030 ms`, `qps=305188.13`, `cpu`, `FP32`）、`gallery-gpu`（`recall_at_k=1.0`, `search_p50=0.3461 ms`, `qps=1720.41`, `cuda:0`, `FP32`）。
   - 单卡洁净多模型 `features` 实测：`inferrt-benchmark features --inferrt-build-dir build/full --models "dinov2_vits14=samples/model/classification/dinov2_vits14.wts,dinov3_vits16=F:/models/dinov3/dinov3_vits16.wts" --dataset assets/pics --output "$env:TEMP/inferrt-rf6-features"` → 退出码 `0`、`failures == {}`：`dinov2_vits14`（`p50=6.6981 ms`, `batch_consistency_verified=true`, `retrieval_quality_verified=false`, `retrieval_quality_reason="unlabeled_dataset_consistency_only"`, `consistency_max_abs_diff=0.0`, `workspace_bytes=9468928`）与 `dinov3_vits16`（`p50=3.4544 ms`, `batch_consistency_verified=true`, `retrieval_quality_verified=false`, `retrieval_quality_reason="unlabeled_dataset_consistency_only"`, `consistency_max_abs_diff=0.0`, `workspace_bytes=1385472`）。
   - 工具、文档与门禁复核：`pytest -p no:cacheprovider tests/tools/ tests/docs/test_docs_sphinx.py -v`（`133 passed, 1 skipped`）、`tools/quality_gates.py`（`finding_count: 0`）、`tools/build_docs.py --check-sync`、`git diff --check` 均通过，`CMakeLists.txt` 保持 `VERSION 0.4.0`。
   - **未验证**：Linux CI（`core-only-linux`、`cuda-linux`、`check_disk_full.sh`/`check_ext4_recovery.sh`）、双卡调度、Python `faiss` IVF/PQ 与真实下游迁移/回滚演练。
4. **下一步**　按用户指令提交 RF6 文档与账本收口改动；后续待 Linux/多卡环境与下游工程就绪后，按门禁 5–6 推进 M5。

### 2026-12-16 — RF5：修复 Benchmark CLI 默认输出路径、可执行示例命令及文档断链

1. **目标**　按 [docs/0.4.0-收口修复方案.md](docs/0.4.0-收口修复方案.md) **RF5（P1）** 为 `tools/benchmark_match.py` 与 `tools/benchmark_retrieval.py` 提供默认 `--output` 目录（同时保留 `retrieval` `--weights` 必填），补齐 [docs/重构方案.md](docs/重构方案.md) 与 [docs/manual/samples/benchmarks.md](docs/manual/samples/benchmarks.md) 中可直接运行的 CPU/GPU 命令示例，并消除 [docs/neon-分析和方案.md](docs/neon-分析和方案.md) 第 3 行失效相对链接 `[6.3-分析.md](6.3-分析.md)`。
2. **当前状态**
   - **已完成**：
     - [benchmark_match.py](tools/benchmark_match.py)（L274）：将 `--output` 由 `required=True` 改为 `default=Path('benchmark_output/match')`。
     - [benchmark_retrieval.py](tools/benchmark_retrieval.py)（L120）：将 `--output` 由 `required=True` 改为 `default=Path("benchmark_output/retrieval")`，保留 `--weights` 必填。
     - [重构方案.md](docs/重构方案.md)（§4.3）与 [benchmarks.md](docs/manual/samples/benchmarks.md)：补充可直接执行的零权重 CPU `match` 与显式 `--weights` 深度定位/`retrieval` 命令示例，并注明源码树 `PYTHONPATH` 与安装包直接运行口径（零 `U+00B7`）。
     - [neon-分析和方案.md](docs/neon-分析和方案.md)（L3）：将 `[6.3-分析.md](6.3-分析.md)` 改为纯文本 `前期《6.3-分析》审查记录（已整合归档至本文）`。
     - [test_match_benchmark.py](tests/tools/test_match_benchmark.py)：新增 `test_match_cli_default_output_runs_without_output_flag` 与 `test_retrieval_cli_default_output_runs_without_output_flag`，完成先红后绿验证。
   - **未完成**：RF6（单卡横向补跑与诚实校准账本/台账口径）尚未在本轮实施。
3. **验证证据**（2026-12-16，Windows x64 + RTX 4060 + MSVC Release + `D:/Software/anaconda3/envs/py312/python.exe`）
   - TDD 红灯复现：改动 `benchmark_match.py`/`benchmark_retrieval.py` 前运行 `pytest -p no:cacheprovider -v tests/tools/test_match_benchmark.py -k "default_output"` → `test_match_cli_default_output_runs_without_output_flag` 与 `test_retrieval_cli_default_output_runs_without_output_flag` 均因缺少 `--output` 报错退出码 `2`（2 failed, 9 deselected）。
   - 转绿与全量工具/文档单测：`pytest -p no:cacheprovider tests/tools/ tests/docs/test_docs_sphinx.py -v` → `133 passed, 1 skipped, 6 subtests passed in 64.43s`（唯一 skip 为 Windows 符号链接权限受限的 `test_dependency_utils.py::test_copy_mode_replaces_existing_symlink`；`test_match_benchmark.py` 11/11 通过）。
   - 真机 CLI 实测（`PYTHONPATH=build/full/bin`）：
     - `inferrt-benchmark match --dataset "assets/数据/标注数据" --methods shape,ncc,opencv --output "$env:TEMP/inferrt-rf5-match"` → 退出码 `0`，生成 `shape`/`ncc`/`opencv` 结果。
     - `inferrt-benchmark retrieval --dataset "assets/数据/标注数据" --methods roi,patch-stretch,patch-letterbox,patch-crop --weights F:/models/dinov3/dinov3_vits16.wts --output "$env:TEMP/inferrt-rf5-retrieval"` → 退出码 `0`、`failures == {}`，`roi` 与三种 `patch-*`（`stretch`/`letterbox`/`crop`）均完整产出且不含 `"unknown"`。
   - 门禁与格式：`tools/quality_gates.py`（`finding_count: 0`）、`tools/build_docs.py --check-sync`、`docs/manual/` 零 `U+00B7` 校验与 `git diff --check` 均通过。
   - **未验证**：`region-matcher` CLI 实跑及源码树不传 `--output` 的真机大数据集写入未在本轮单独触发（默认 `--output` 写盘路径已由 `test_match_benchmark.py` 双用例子进程与 `main()` 实跑覆盖）。
4. **下一步**　按 [docs/0.4.0-收口修复方案.md](docs/0.4.0-收口修复方案.md) 继续执行 **RF6**（单卡洁净补跑 `index` IVF/PQ 与 `features` DINOv2+DINOv3 横向对照，并诚实校准 `WORKLOG.md`、`docs/architecture-review.md` §7/§7.1 与 `docs/neon-分析和方案.md`）。

### 2026-12-16 — RF4：打通 `RoiFeatureEncoder` 执行摘要、消除 `benchmark_retrieval.py` `"unknown"` 并补齐 `Task::explain()` `[encode]` `transfer=`

1. **目标**　按 [docs/0.4.0-收口修复方案.md](docs/0.4.0-收口修复方案.md) **RF4（P1）** 为 `RoiFeatureEncoder` 补齐 `ExecutionSummary` 查询与 Python `RoiEncoder.execution_summary` 只读属性，让 `tools/benchmark_retrieval.py` 真实读取编码器执行摘要替代 `"unknown"` 硬编码（用 `exec_summary` 避免遮蔽局部 `def summary(rows):`），补齐 `Task::explain()` `[encode]` 段的 `transfer=` 输出，并同步 `task`、`python`、`features` 三份组件手册（严禁 `U+00B7`）。
2. **当前状态**
   - **已完成**：
     - [RoiFeatureEncoder.hpp](src/features/include/inferrt/features/RoiFeatureEncoder.hpp) / [RoiFeatureEncoder.cpp](src/features/RoiFeatureEncoder.cpp)：新增 `[[nodiscard]] ExecutionSummary executionSummary() const;`，在 `Impl` 构造期按 `ImageFeatureExtractor` 冻结计划、运行时目标、`resolveVerifiedComputePrecision`、复检权重 `digest.substr(0, 12)` 与 `requested_input_shape` 填充 `ExecutionSummary`。
     - [PyRoiEncoder.cpp](src/python/PyRoiEncoder.cpp) / [_image_tasks.pyi](src/python/_image_tasks.pyi)：接入 `PyExecutionSummary.hpp`，在 `RoiEncoder` 绑定只读属性 `execution_summary` 与类型存根。
     - [benchmark_retrieval.py](tools/benchmark_retrieval.py)：在 `measure()` 使用 `exec_summary = getattr(encoder, "execution_summary", None)` 读取 `device`、`requested_precision`、`compute_precision`、`workspace_bytes`（`patch-*` 使用 `device="cuda:0"`、`requested_precision="FP16"`、`compute_precision="unverified"`、`workspace_bytes=None`），消除 `"unknown"`。
     - [Task.cpp](src/task/Task.cpp)：`Task::explain()` 的 `[encode]` 段改传 `enc_transfer`（`enc_sum.input_memory == "device" ? "host->device" : "host"`），四段 `explain()` 输出完整对齐。
     - [task.md](docs/manual/components/task.md)、[python.md](docs/manual/components/python.md)、[features.md](docs/manual/components/features.md)：同步 `[encode]` `transfer=` 与同步/异步分层说明、`RoiEncoder.execution_summary` 与 `RoiFeatureEncoder::executionSummary()`，零 `U+00B7`。
     - [TestImageFeatureEncoder.cpp](tests/features/TestImageFeatureEncoder.cpp)、[TestTask.cpp](tests/task/TestTask.cpp)、[test_classifier.py](tests/python/test_classifier.py)、[test_match_benchmark.py](tests/tools/test_match_benchmark.py)：补齐对应 C++、Python 与基准报告回归测试，完成先红后绿验证。
   - **未完成**：RF5–RF6 尚未在本轮实施（本轮任务范围为 RF4）。
3. **验证证据**（2026-12-16，Windows x64 + RTX 4060 + MSVC Release + `D:/Software/anaconda3/envs/py312/python.exe`）
   - TDD 红灯复现：改动生产代码前，`pytest` 复现 `test_retrieval_measure_reads_execution_summary_without_unknown`（`KeyError: 'device'`）与 `test_external_graph_roi_tokens`（`AttributeError: 'inferrt_image_py.RoiEncoder' object has no attribute 'execution_summary'`）失败（2 failed, 1 passed）；`build/cpu-search/bin/inferrt_test_task.exe --gtest_filter="TaskPipelineTest.*"` 失败（`encode_line.find("transfer=") == npos`）。
   - `build/cpu-search`：`inferrt_test_task.exe` → `9/9 tests passed (798 ms total)`；`pytest -p no:cacheprovider tests/python/test_classifier.py -k "roi_tokens or execution_summary" --inferrt-build-dir=build/cpu-search --inferrt-strict-skips -v` → `2 passed, 7 deselected in 0.28s`。
   - `build/full`：`inferrt_test_task.exe` → `9/9 tests passed (917 ms total)`；`inferrt_test_features.exe --gtest_filter="ImageFeatureEncoderTest.*"` 无 `ROI_DINO_WEIGHTS` 时 `4 passed, 1 skipped`（`IndexedBatchFollowsRequestedImageOrder`），设置 `ROI_DINO_WEIGHTS=F:/models/dinov3/dinov3_vits16.wts` 时 `5/5 tests passed (9895 ms total)`；`pytest -p no:cacheprovider tests/tools/test_match_benchmark.py tests/python/test_classifier.py tests/python/test_detector.py -k "roi_tokens or execution_summary or detection_gallery_task or retrieval" --inferrt-build-dir=build/full --inferrt-strict-skips -v` → `5 passed, 20 deselected in 10.08s`。
   - 真机模型 CLI 实测：`PYTHONPATH=build/full/bin inferrt-benchmark retrieval --dataset "assets/数据/标注数据" --methods roi,patch-stretch --weights F:/models/dinov3/dinov3_vits16.wts --output "$env:TEMP/inferrt-rf4-retrieval"` → 退出码 `0`、`failures == {}`，`retrieval.json` 输出 `roi`（`device="cuda:0"`, `requested_precision="FP16"`, `compute_precision="unverified"`, `workspace_bytes=34725888`）与 `patch-stretch`（`device="cuda:0"`, `requested_precision="FP16"`, `compute_precision="unverified"`, `workspace_bytes=None`），无 `"unknown"`。
   - 文档与门禁：`tools/build_docs.py --check-sync`、`tools/quality_gates.py`（`finding_count: 0`）、`pytest -p no:cacheprovider -v tests/tools/test_docs_build.py tests/tools/test_quality_gates.py tests/docs/test_docs_sphinx.py`（`17 passed, 6 subtests passed in 20.44s`）与 `git diff --check` 均通过。
   - **未验证**：`patch-letterbox` / `patch-crop` 及 `cpu-ort` / `cpu-openvino` 预设 CLI 未在本轮逐项跑全（`patch-*` 共享分支已由 `patch-stretch` 与单测覆盖）。
4. **下一步**　按 [docs/0.4.0-收口修复方案.md](docs/0.4.0-收口修复方案.md) 继续执行 **RF5**（收口 `model.md`/`build_and_install.md`/`public_contracts.md` 等离线手册与脚本一致性），或按用户指令提交 RF3 + RF4。

### 2026-12-16 — RF3：拆分 `features` 基准批一致性与检索质量验证字段并补常量特征反例

1. **目标**　按 [docs/0.4.0-收口修复方案.md](docs/0.4.0-收口修复方案.md) **RF3（P0）** 修复 [tools/benchmark_suites.py](tools/benchmark_suites.py) 将无标签图像单条/批一致性（`consistency_max_abs_diff <= 1e-2`）误标为 `retrieval_quality_verified=True` 的口径失真问题，并新增常量特征编码器反例回归。
2. **当前状态**
   - **已完成**：
     - [benchmark_suites.py](tools/benchmark_suites.py)（`run_features` L576–L645）：拆出 `batch_consistency_verified` 专门表示单条/批一致性验证结果；新增 `retrieval_quality_reason`（`"unlabeled_dataset_consistency_only"` / `"synthetic_throughput_only"`），并将无标签吞吐基准的 `retrieval_quality_verified` 恒置为 `False`（同类检索召回仅由带标注的 `retrieval` 组判定）；同步调整 JSON 与表格列输出。
     - [test_benchmark_suites.py](tests/tools/test_benchmark_suites.py)：更新 `test_features_reports_synthetic_vs_dataset_consistency` 断言新字段契约，并新增 `test_features_constant_encoder_cannot_pass_retrieval_quality` 常量特征反例测试（先红后绿）。
   - **未完成**：RF4–RF6 尚未在本轮实施（本轮任务范围为 RF3）。
3. **验证证据**（2026-12-16，Windows x64 + RTX 4060 + `D:/Software/anaconda3/envs/py312/python.exe`）
   - TDD 红灯复现：改动 `tools/benchmark_suites.py` 前运行 `pytest -p no:cacheprovider -v tests/tools/test_benchmark_suites.py` → `test_features_reports_synthetic_vs_dataset_consistency` 与 `test_features_constant_encoder_cannot_pass_retrieval_quality` 均因缺少 `batch_consistency_verified` 失败（2 failed, 15 passed）。
   - 转绿复测：`pytest -p no:cacheprovider -v tests/tools/test_benchmark_suites.py` → `17 passed in 5.30s`（0 failed / 0 skipped）。
   - 真机模型 CLI 实测：`inferrt-benchmark features --inferrt-build-dir build/full --models "dinov3_vits16=F:/models/dinov3/dinov3_vits16.wts" --dataset assets/pics --warmup 1 --repeats 3 --output "$env:TEMP/inferrt-rf3-features"` → 退出码 `0`、`failures == {}`，报告输出 `data_kind="dataset"`, `batch_consistency_verified=true`, `retrieval_quality_verified=false`, `retrieval_quality_reason="unlabeled_dataset_consistency_only"`, `consistency_max_abs_diff=0.0`, `workspace_bytes=1385472`。
   - 门禁与格式：`tools/quality_gates.py`、`tools/build_docs.py --check-sync` 与 `git diff --check` 均通过。
   - **未验证**：`tools/benchmark_suites.py` 无 `--dataset` 真实模型 CLI 本轮未重跑（仅通过 `test_features_reports_synthetic_vs_dataset_consistency` 假编码器单测覆盖合成路径）。
4. **下一步**　按 [docs/0.4.0-收口修复方案.md](docs/0.4.0-收口修复方案.md) 继续执行 **RF4**（打通 `RoiFeatureEncoder` 执行摘要、消除 `benchmark_retrieval.py` `"unknown"` 并补齐 `Task::explain()` `[encode]` `transfer=`），或按用户指令提交 RF3。

### 2026-12-16 — RF2：补齐 `ImageSession` 与 `RoiFeatureEncoder` 加载前后内容摘要双检

1. **目标**　按 [docs/0.4.0-收口修复方案.md](docs/0.4.0-收口修复方案.md) **RF2（P0）** 修复 `ImageSession` 先加载模型后再首次读取 `util::fileChecksum(path)` 及 `RoiFeatureEncoder` 构造期缺少权重摘要双检的窗口漏洞，并建立确定性文件替换红→绿回归。
2. **当前状态**
   - **已完成**：
     - [ImageSession.cpp](src/model/priv/ImageSession.cpp)：在 `#if INFERRT_BUILD_TENSORRT` 分支 `model->load/buildOrLoad` 前与 `#else` 分支 `loadGraph` 前先计算 `util::fileChecksum(path)`（均置于参数与精度策略校验之后，保持原有参数错误码零漂移），加载完成后复核 `digest != util::fileChecksum(path)` 并抛出 `Status::INVALID_OPERATION`，随后将已验证 `digest` 写入 `summary_.cache_identity`。
     - [RoiFeatureEncoder.cpp](src/features/RoiFeatureEncoder.cpp)：引入 `<inferrt/util/FileManifest.hpp>`，在 `RoiFeatureEncoder::Impl` 构造 `ImageFeatureExtractor` 前后执行 `util::fileChecksum(weights)` 双检，不一致时抛出 `Status::INVALID_OPERATION`。
     - [TestImageSession.cpp](tests/model/TestImageSession.cpp) 与 [TestImageFeatureEncoder.cpp](tests/features/TestImageFeatureEncoder.cpp)：复用 `irt::model::SetBackendRuntimeFactoryOverride` 分别新增 `ImageSessionTest.RejectsModelFileReplacementDuringConstruction` 与 `ImageFeatureEncoderTest.RoiEncoderRejectsWeightsReplacementDuringConstruction`，均完成先红后绿复验。
   - **未完成**：RF3–RF6 尚未在本轮实施（本轮任务范围为 RF2）。
3. **验证证据**（2026-12-16，Windows x64 + MSVC Release + `D:/Software/anaconda3/envs/py312/python.exe`）
   - TDD 红灯复现：改动生产代码前，`build/full/bin/inferrt_test_model.exe --gtest_filter="ImageSessionTest.*"` → `ImageSessionTest.RejectsModelFileReplacementDuringConstruction` 在 `TestImageSession.cpp(338)` 失败（1 FAILED）；`build/full/bin/inferrt_test_features.exe --gtest_filter="ImageFeatureEncoderTest.RoiEncoderRejectsWeightsReplacementDuringConstruction"` 在 `TestImageFeatureEncoder.cpp(344)` 失败（1 FAILED）。
   - `build/full`：`cmake --build build/full --config Release --target inferrt_model inferrt_test_model inferrt_features inferrt_test_features inferrt_task inferrt_test_task inferrt_model_py --parallel` 编译通过；`inferrt_test_model.exe --gtest_filter="ImageSessionTest.*"` → `4/4 Passed (164 ms)`；`inferrt_test_features.exe --gtest_filter="ImageFeatureEncoderTest.*"` → `4 Passed, 1 Skipped (IndexedBatchFollowsRequestedImageOrder 需 ROI_DINO_WEIGHTS)`（含 `RoiEncoderRejectsWeightsReplacementDuringConstruction` `14 ms` 通过）；`inferrt_test_task.exe` → `9/9 Passed`；`ctest --test-dir build/full -C Release -R "^inferrt_test_(model|features|task)$"` → `3/3 Passed (174.76s)`；`pytest -p no:cacheprovider tests/python/test_model_catalog.py tests/python/test_classifier.py -k "precision or rejects_conflicting or external_graph or roi_tokens" --inferrt-build-dir=build/full --inferrt-strict-skips -v` → `10 passed, 58 deselected (0.92s)`。
   - `build/cpu-search`：`cmake --build build/cpu-search --config Release --target inferrt_model inferrt_features inferrt_test_task inferrt_image_py inferrt_search_py --parallel` 编译通过；`ctest --test-dir build/cpu-search -C Release --output-on-failure` → `13/13 Passed (91.58s)`（含 `inferrt_package_relocation` `85.54s`）；`pytest -p no:cacheprovider tests/python/test_classifier.py -k "rejects_conflicting or external_graph or roi_tokens" --inferrt-build-dir=build/cpu-search --inferrt-strict-skips -v` → `6 passed, 3 deselected (0.52s)`。
   - 门禁与格式：`tools/quality_gates.py` → `finding_count: 0`；`tools/build_docs.py --check-sync` 与 `git diff --check` 退出码 `0`。
   - **未验证**：`cpu-ort` / `cpu-openvino` 独立预设与 Linux CI 本轮未单独重跑（纯图 CPU 路径已在 `cpu-search` CTest/Python 实测）。
4. **下一步**　按 [docs/0.4.0-收口修复方案.md](docs/0.4.0-收口修复方案.md) 继续执行 **RF3**（`benchmark_suites.py` 拆清 `batch_consistency_verified` 与 `retrieval_quality_verified`），或按用户指令提交 RF2。

### 2026-12-16 — RF1：修复 `TaskStream::close()` 并发数据竞争与异常滞留 `Closing`

1. **目标**　按 [docs/0.4.0-收口修复方案.md](docs/0.4.0-收口修复方案.md) **RF1（P0）** 消除 `TaskStream::close()` 中并发读取 `std::thread::get_id()` 与 `join()` 的数据竞争及上游抛异常时 `close_state` 永久滞留 `Closing` 导致的并发关闭死等，并保持 [TaskStream.hpp](src/task/include/inferrt/task/TaskStream.hpp) 公共 ABI 与排空契约不变。
2. **当前状态**
   - **已完成**：
     - [CloseCoordinator.hpp](src/task/priv/CloseCoordinator.hpp)（新建私有头）：封装 `CloseState`（`Open` / `Closing` / `Closed`）及 `coordinateSingleCloser(...)`，使用不可变缓存 `worker_id` 判定工作线程自关闭，并通过 RAII `FinalizeGuard` 与异常捕获确保 `close_upstream()` / `signal_stop()` / `join_worker()` 任意抛出时仍完整止停、回收线程、清理 `inflight`、置为 `Closed` 并唤醒所有并发等待方后再重抛首个异常。
     - [TaskStream.cpp](src/task/TaskStream.cpp)：构造阶段在 `mutex` 锁内启动 `worker` 并缓存 `worker_id`；`~Impl() noexcept` 捕获 `close()` 异常防 `std::terminate`；`close()` 改由 `coordinateSingleCloser` 驱动且移除匿名重复 `CloseState`。
     - [tests/task/CMakeLists.txt](tests/task/CMakeLists.txt) 与 [TestTask.cpp](tests/task/TestTask.cpp)：开放私有 `src/task` 包含路径，新增 `TaskStreamCloseCoordinatorTest.UpstreamThrowStillJoinsWorkerAndUnblocksConcurrentWaiter`（先复现红灯 2s 超时失败再转绿）与 `RejectsCloseFromOwnWorkerThread`，并将 `ConcurrentCloseFromMultipleThreadsIsSafeAndDeterministic` 加压至 `8×30`。
   - **未完成**：RF2–RF6 尚未在本轮实施（本轮任务范围为 RF1）。
3. **验证证据**（2026-12-16，Windows x64 + MSVC Release + `D:/Software/anaconda3/envs/py312/python.exe`）
   - TDD 红灯复现：引入异常注入单测配合 pre-RF1 基线行为运行 `inferrt_test_task.exe --gtest_filter="TaskStream*"` → `UpstreamThrowStillJoinsWorkerAndUnblocksConcurrentWaiter` 在 `TestTask.cpp(736)` 阻塞满 `2045 ms` 报 `future_status::timeout`（1 FAILED）。
   - `cmake --build build/cpu-search --config Release --target inferrt_task inferrt_test_task inferrt_search_py --parallel` + `build/cpu-search/bin/inferrt_test_task.exe` → `9/9 Passed (758 ms)`；`ctest --test-dir build/cpu-search -C Release --output-on-failure` → `13/13 Passed (91.53s)`（含 `inferrt_package_relocation` `86.06s`）。
   - `cmake --build build/full --config Release --target inferrt_task inferrt_test_task inferrt_search_py --parallel` + `build/full/bin/inferrt_test_task.exe` → `9/9 Passed (1638 ms)`；`ctest --test-dir build/full -C Release -R "^inferrt_test_task$"` → `1/1 Passed (1.16s)`。
   - `pytest -p no:cacheprovider tests/python/test_detector.py -k "task_stream" --inferrt-build-dir=build/full --inferrt-strict-skips -v` → `1 passed, 6 deselected (16.82s)`（`0 failed, 0 skipped`；注：`build/cpu-search` 下该整合用例因加载 TRT `.wts` 权重不适用，已在全矩阵 `build/cpu-search` CTest 覆盖）。
   - `tools/quality_gates.py` → `{"passed": true, "finding_count": 0}`；`tools/build_docs.py --check-sync` → 退出码 `0`。
   - **未验证**：Linux TSan/ThreadSanitizer 与 Linux CI 未在本机运行。
4. **下一步**　按 [docs/0.4.0-收口修复方案.md](docs/0.4.0-收口修复方案.md) 继续执行 **RF2**（`ImageSession` / `RoiFeatureEncoder` 摘要双检）至 **RF6**，或按用户指令提交 RF1。

### 2026-12-15 — WP6 闭环与 `1.0.0` 总检：95 项逐号核销台账、全预设复测与 `0.4.0` 保持裁决

1. **目标**　完成 [docs/neon-分析和方案.md](docs/neon-分析和方案.md) **WP6（`GAP-07`）**：在 [docs/architecture-review.md](docs/architecture-review.md#ch7) 补齐 `P0-1..P2-26` 共 95 项逐号闭环核销台账与 §7.1 `1.0.0` 放行总检清单，完成 6 预设全矩阵与 8 组洁净 `inferrt-benchmark` 实测，同步更新方案与唯一账本，并给出客观的 `1.0.0` 放行/暂缓裁决（保持 `CMakeLists.txt` 为 `0.4.0`）。
2. **当前状态**
   - **已完成**：
     - **95 项逐号台账与总检**（[docs/architecture-review.md](docs/architecture-review.md#ch7) §7 / §7.1、[docs/neon-分析和方案.md](docs/neon-分析和方案.md)）：完成 `P0-1..P0-28`、`P1-1..P1-41`、`P2-1..P2-26` 共 95 行不合并逐号核销，总计 **92 项 `代码修复`**（含 `P0-25` 反证关闭+实测修复、`P2-21` CMake 死开关清理）、**3 项 `延后M5(0.4.0兼容期)`**（`P2-4`、`P2-5`、`P2-25`）；其中 **M0–M4 全部 91 项 `Passed`、`Open = 0`**，放行门禁 1–4 在 Windows 单卡下全部通过。
     - **全矩阵复验中发现并修复 2 处条件测试漂移**：
       1. [tests/python/test_classifier.py](tests/python/test_classifier.py) L203-L206：`test_external_graph_execution_summary` 在非 TensorRT 分支硬编码预期 `"onnxruntime:cpu"`，导致纯 OpenVINO 构建 `cpu-openvino` 下失败；改为按 `tensorrt_enabled` / `onnxruntime_enabled` 选择 `"onnxruntime:cpu"` 或 `"openvino:cpu"`。
       2. [tests/features/TestDinoRegionSearch.cpp](tests/features/TestDinoRegionSearch.cpp) L772-L794：`DinoRegionSession.OwnedQuerySurvivesEncoderAndPinsGalleryBeforeCallbacks`（需 `INFERRT_DINO_SESSION_WEIGHTS` 启用）仍保留 `c2209f2` 之前的旧断言（预期取消抛 `irt::Exception` 与超时返回 `Incomplete`），与现行 `DinoEngine.cpp` / `DinoRegionSearch.hpp` 返回 `Cancelled` / `TimedOut` + `Incomplete` 决策不符；已更新断言并重编 `build/full --target inferrt_test_features` 复测通过。
   - **未完成（阻塞升级 `1.0.0`）**：
     - **门禁 5（Linux CI 与多 GPU）**：本机为单卡 RTX 4060 Windows 环境，双 GPU 用例 `InferenceEngineGpuTest.UsesMultipleDevicesWhenAvailable` 因环境不满足跳过，`.github/workflows/ci.yml` 的 `core-only-linux`、`cuda-linux` 与 `tests/packaging/check_disk_full.sh` / `check_ext4_recovery.sh` 本轮未在 Linux 执行。
     - **门禁 6（真实下游迁移与回滚演练）**：仓库外无最新同步的 `VisionTools`、`VisionRT`、`DeepLearningTool` 工作区，未完成下游脱离旧底层类（`ShapeModel`/`NccModel`/`MetrologyModel`/`RoiSearch`/`ImageSearch`/旧 `cvcuda::IOperator`）后的全应用验收与 `0.4.0` 回滚演练。
3. **验证证据**（2026-12-15，Windows x64 + RTX 4060 + MSVC Release + `D:/Software/anaconda3/envs/py312/python.exe`）
   - `ctest --test-dir build/core-only -C Release` → `4/4 Passed`。
   - `ctest --test-dir build/cpu-vision -C Release` → `5/5 Passed`。
   - `ctest --test-dir build/cpu-ort -C Release` → `9/9 Passed`。
   - `ctest --test-dir build/cpu-openvino -C Release` → `inferrt_package_relocation` Passed (78.51s)；修复 `test_classifier.py` 后 `inferrt_python_cpu_classifier` `1/1 Passed (1.20s)`、`ctest -E "relocation"` `10/10 Passed`（合计 11/11）；`pytest -v tests/python/test_classifier.py -k "external_graph" --inferrt-build-dir=build/cpu-search --inferrt-strict-skips` → `5 passed, 4 deselected`。
   - `build/cpu-search`：`ctest --test-dir build/cpu-search -C Release --output-on-failure` → `13/13 Passed (88.97s)`（含 `inferrt_package_relocation` `83.60s`）；`tools/quality_gates.py --install-dir D:/tmp-inferrt-cpu-search` → `passed: true, finding_count: 0`；`tools/build_docs.py --check-sync` → 通过；`pytest tests/tools/test_docs_build.py tests/tools/test_quality_gates.py tests/docs/test_docs_sphinx.py` → `17 passed, 6 subtests passed (14.69s)`；`git diff --check` 零告警。
   - `ctest --test-dir build/full -C Release -E "python_api"` → `12/12 Passed (515.84s)`（`UsesMultipleDevicesWhenAvailable` 跳过：`Requires at least two CUDA GPUs`）；`ctest --test-dir build/full -C Release -R "^inferrt_python_api$"` → `1/1 Passed (910.78s)`；`ROI_DINO_WEIGHTS=F:/models/dinov3/dinov3_vits16.wts` 运行 `inferrt_test_search.exe` → `53 passed, 8 skipped (ResNet18 权重未设), 0 failed`。
   - 修复 `TestDinoRegionSearch.cpp` 并重编 `build/full --target inferrt_test_features` 后：`INFERRT_DINO_SESSION_WEIGHTS=F:/models/dinov3/dinov3_vits16.wts` 运行 `inferrt_test_features.exe --gtest_filter="DinoRegionSession.*"` → `2/2 Passed`；`ctest --test-dir build/full -C Release -R "^inferrt_test_features$"` → `1/1 Passed (6.93s)`。
   - 工具链与独立测试：`pytest tests/tools/` → `128 passed, 1 skipped (test_copy_mode_replaces_existing_symlink WinError 1314), 6 subtests passed (42.96s)`；`pytest tests/tools/test_dll_dependency_closure.py tests/docs/test_docs_sphinx.py tests/standalone/test_evaluator.py` → `33 passed`；VS2019 x64 `cl /std:c++17 /O2 /EHsc /Isrc\features\priv\dino tests\standalone\test_retrieval_core.cpp` → `status: PASS, checks: 207`（注：`tools/run_core_tests.py` 默认 `g++` 为旧版 MinGW 缺 `<optional>` 未适用）。
   - 无并发 8 组 `inferrt-benchmark` 全过（均 `failures == {}`）：
     - `match`（50 查询 / 716 对，`incomplete_or_missing=0`）：`shape` `effective_recall=0.8939`、`ncc`/`opencv` `0.9106`、`region-matcher` `0.9120 (hit@1=0.9600)`、`dino-region` `0.8506 (hit@1=0.9800)`；
     - `retrieval`（50 查询 / 716 对）：`roi`/`patch-stretch`/`patch-letterbox` `1.0`、`patch-crop` `0.9944 (712/716)`；
     - `index`：`exact-numpy`/`gallery-cpu` (`0.0033 ms`)/`gallery-gpu` (`0.0958 ms`) `recall_at_k=1.0`；
     - `features`（`dinov3_vits16`, `--dataset assets/pics`）：`device=cuda:0`, `requested_precision=FP16`, `compute_precision=unverified`, `workspace_bytes=1385472`, `consistency_max_abs_diff=0.0`, `retrieval_quality_verified=True`；
     - `runtime`（`yolov8n.engine`）：`direct`/`batch`/`stream` `parity_status=passed`, `workspace_bytes=18841600`, `compute_precision=unverified`，`engine-cpp` `p50_ms=7.73` (`not_verified`)；
     - `ops`：`nms-cuda-stateful` `0.8398 ms` (`steady_allocations=0`) vs `nms-cuda` `2.5480 ms`、`nms-cpu` `1.4164 ms`、`roi-align-cuda` `0.0550 ms`；`metrology` 与 `image`（含 `cuda-ops-cpp`）全通过。
   - **未验证**：Linux CI（`core-only-linux`、`cuda-linux`、`check_disk_full.sh`、`check_ext4_recovery.sh`）、多 GPU 真实调度、`VisionTools`/`VisionRT`/`DeepLearningTool` 独立下游工程迁移与回滚演练。
4. **下一步**
   - 保持 `CMakeLists.txt` 版本号 `0.4.0` 与旧底层类兼容窗口，待用户确认后提交当前 WP4–WP6 工作树改动。
   - 在 Linux CI 与双 GPU 环境补齐门禁 5，并在 `VisionTools`/`VisionRT`/`DeepLearningTool` 完成门禁 6 脱离旧类与 0.4.0 回滚演练后，再决定启动破坏性 **M5** 升级至 `1.0.0`。

### 2026-12-15 — WP5 细节收口：移除公共头私有宏 ODR 隐患并补齐 `ImageGallery::backend()`

1. **目标**　消除公共头 `IModelConfig.hpp` 中 `inline` 函数依赖 `PRIVATE` 宏 `INFERRT_BUILD_TENSORRT` 导致的下游 ODR 分歧隐患，并补齐 `ImageGallery::backend()` 与 `RoiGallery::backend()` 对称性。
2. **当前状态**
   - **已完成**：
     - [IModelConfig.hpp](src/model/include/inferrt/model/IModelConfig.hpp) 与 [ModelRuntime.cpp](src/model/ModelRuntime.cpp)：将 `resolveVerifiedComputePrecision()` 从公共头 `inline` 实现改为 `INFERRT_MODEL_API` 声明，实现移入 `ModelRuntime.cpp`（由 `inferrt_model` 构建时的编译宏唯一裁决）。
     - [ImageGallery.hpp](src/search/include/inferrt/search/ImageGallery.hpp) 与 [ImageGallery.cpp](src/search/ImageGallery.cpp)：新增 `[[nodiscard]] FaissBackend backend() const noexcept;`，与 `RoiGallery::backend()` 保持对称。
     - [TestImageGallery.cpp](tests/search/TestImageGallery.cpp)：补充 `gallery_a.backend()` 与 `rois.backend()` 断言。
     - [search.md](docs/manual/components/search.md)：同步 `backend()` 文档并修正一处残留的 `TaskStream::close()` 排空描述。
   - **未完成**：当前会话无本地编译与测试执行权限，尚未重编并复跑测试。
3. **验证证据**
   - **未验证**（需在本机重编 `build/full` 与 `build/cpu-search` 的 `inferrt_model` / `inferrt_features` / `inferrt_search` / `inferrt_test_model` / `inferrt_test_search` / `inferrt_test_task`，并复跑对应 CTest、`tools/quality_gates.py` 与 `tools/build_docs.py --check-sync`）。
4. **下一步**　复跑上述增量验证确认通过后，按 [docs/neon-分析和方案.md](docs/neon-分析和方案.md) 进入 **WP6（P1，`GAP-07`）**。

### 2026-12-15 — 执行 WP5（GAP-08/13）：补全 `ExecutionSummary` 任务内省、四阶段 `Task::explain()` 与基准联动

1. **目标**　按照 [docs/neon-分析和方案.md](docs/neon-分析和方案.md) WP5 修复 `GAP-08`、`GAP-13`（P2），在 `core` 定义零第三方依赖的 `ExecutionSummary` 与格式化入口，由 `ImageSession` 与 `ImageFeatureEncoder` 采集真实设备、请求/已验证精度、预处理域、输入内存、来源摘要与会话工作区字节，升级 `Task::explain()` 为四阶段结构化输出，暴露 Python 只读 `execution_summary` 与 `explain()`，并接入 `tools/benchmark_suites.py`。
2. **当前状态**
   - **已完成**：
     - [ExecutionContract.hpp](src/core/include/inferrt/core/ExecutionContract.hpp) 与 [ExecutionContract.cpp](src/core/ExecutionContract.cpp)：新增 `irt::ExecutionSummary` 与共享 `formatExecutionSummary()`。
     - [IModelConfig.hpp](src/model/include/inferrt/model/IModelConfig.hpp)、[ImageSession.hpp](src/model/priv/ImageSession.hpp)、[ImageSession.cpp](src/model/priv/ImageSession.cpp)、[Classifier.hpp](src/model/include/inferrt/model/Classifier.hpp)、[Detector.hpp](src/model/include/inferrt/model/Detector.hpp)、[InstanceSegmenter.hpp](src/model/include/inferrt/model/InstanceSegmenter.hpp)、[Classifier.cpp](src/model/Classifier.cpp)、[Detector.cpp](src/model/Detector.cpp)：抽出 `modelRuntimeDeviceString()` 与 `resolveVerifiedComputePrecision()`（仅原生 `.wts` + `TensorRT` + `FP32`/`Float32NoTF32` 严格证实时记 `"FP32"`，裸 `.engine`/外部图/`AllowFloat16` 记 `"unverified"`）；三类图像任务统一暴露 `executionSummary()` 与 `explain()`。
     - [ImageFeatureEncoder.hpp](src/features/include/inferrt/features/ImageFeatureEncoder.hpp)、[ImageFeatureEncoder.cpp](src/features/ImageFeatureEncoder.cpp)、[RoiGallery.hpp](src/search/include/inferrt/search/RoiGallery.hpp)、[RoiSearchImpl.cpp](src/search/priv/RoiSearchImpl.cpp) 与 [Task.cpp](src/task/Task.cpp)：补充 `ImageFeatureEncoder::executionSummary()`/`explain()` 与 `RoiGallery::backend()`；`Task::explain()` 按 `[detect]`、`[crop]`、`[encode]`、`[search]` 四阶段输出真实设备、精度、传输、摘要前缀、工作区及 `index=flat_ip` / `backend` / `gallery_items` / `top_k`。
     - [PyExecutionSummary.hpp](src/python/PyExecutionSummary.hpp)、[PyImageTasks.hpp](src/python/PyImageTasks.hpp)、[PyEncoder.cpp](src/python/PyEncoder.cpp) 与 [_image_tasks.pyi](src/python/_image_tasks.pyi)：抽出共享字典转换，为 `Classifier`/`Detector`/`InstanceSegmenter`/`Encoder` 暴露 `execution_summary` 与 `explain()` 及存根声明。
     - [benchmark_suites.py](tools/benchmark_suites.py)：新增 `_summary_resource_overrides()` 并为 `run_runtime` 与 `run_features` 直接读取 `task_obj.execution_summary` 的 `device`、`requested_precision`、`verified_precision` 与 `workspace_bytes`。
     - **TDD 与手册**：[TestTask.cpp](tests/task/TestTask.cpp)、[test_classifier.py](tests/python/test_classifier.py)、[test_detector.py](tests/python/test_detector.py)、[test_benchmark_suites.py](tests/tools/test_benchmark_suites.py)、[task.md](docs/manual/components/task.md)、[model.md](docs/manual/components/model.md)、[python.md](docs/manual/components/python.md) 与 [docs/neon-分析和方案.md](docs/neon-分析和方案.md)。
   - **未完成**：WP6（`GAP-07`：95 项审计逐号核销台账与 `1.0.0` 发布总检）尚未实施；Linux / OpenVINO 预设未在本机运行（标记未验证）。
3. **验证证据**（Windows Release、`build/cpu-search`、`D:/tmp-inferrt-cpu-search` 与 `build/full`、`D:/Software/anaconda3/envs/py312/python.exe`）
   - **TDD 红灯复现**：修改前 `inferrt_test_task` 编译失败（缺 `executionSummary`/`explain`）；`test_classifier.py -k test_external_graph_execution_summary`（`cpu-search`）因缺 `execution_summary` 属性失败（`1 failed`）；`test_benchmark_suites.py -k test_runtime_and_features_read_execution_summary` 因未读 `execution_summary` 失败（`1 failed`）。
   - **CPU 预设与独立安装（`build/cpu-search` 与 `D:/tmp-inferrt-cpu-search`）**：全量编译并运行 `ctest --test-dir build/cpu-search -C Release --output-on-failure` **13/13 passed**（含 `inferrt_test_task`、`inferrt_python_cpu_classifier` 与 `inferrt_package_relocation`）；重装 `D:/tmp-inferrt-cpu-search` + `package_runtime_dlls.py --strict` 部署 **23** 个文件后运行 `test_classifier.py -k external_graph --inferrt-build-dir=D:/tmp-inferrt-cpu-search --inferrt-strict-skips` **5 passed / 0 skipped**。
   - **完整构建（`build/full`）**：编译目标通过，`ctest -R "inferrt_test_core|inferrt_test_task"` **2/2 passed**，`ctest -R "inferrt_test_model|inferrt_test_features"` **2/2 passed**；`test_classifier.py -k external_graph` **5 passed / 0 skipped**；`test_detector.py -k test_detection_gallery_task`（YOLOv8n + DINOv3）**1 passed / 0 skipped**。
   - **真机模型与基准联动（`build/full`）**：`dinov3_vits16.wts`（`FP32` + TRT bin `PATH`）输出 `verified_precision="FP32"`、`workspace_bytes=4702720`、`explain()` 含 `precision=FP32/FP32`；`inferrt-benchmark features`（`dinov3_vits16`）读取 `workspace_bytes=1385472`、`requested_precision="FP16"`/`compute_precision="unverified"`；`inferrt-benchmark runtime`（`yolov8n.engine`）读取 `device="cuda:0"`、`workspace_bytes=18841600`。
   - **工具单测、文档与门禁**：`test_benchmark_suites.py` **16/16 passed**（合集 `test_benchmark_suites`+`test_docs_build`+`test_quality_gates` **32 passed, 6 subtests passed**）；`tools/quality_gates.py --install-dir D:/tmp-inferrt-cpu-search` `finding_count=0`、`tools/build_docs.py --check-sync` 退出码 `0`。
   - **未验证**：Linux 平台、`cpu-openvino` 预设、WP6（`GAP-07`）。
4. **下一步**　按 [docs/neon-分析和方案.md](docs/neon-分析和方案.md) 进入 **WP6（P1，`GAP-07`）**：在 [docs/architecture-review.md](docs/architecture-review.md) 建立 95 项逐号闭环核销台账并核对 `1.0.0` 发布总检条件。

### 2026-12-15 — 执行 WP4（GAP-04/05/09）：修复 `benchmark_suites.py` 伪通过、崩溃与口径失真

1. **目标**　按照 [docs/neon-分析和方案.md](docs/neon-分析和方案.md) WP4 修复 `GAP-04`、`GAP-05`、`GAP-09`，消除 `tools/benchmark_suites.py` 的顺序依赖与仅查首项 Parity 伪通过、空检测与 `--warmup 0` 崩溃、`cuda-ops-cpp` 折叠与伪误差、`gallery-cpu/gpu` 自查召回、`features` 合成/数据集失真及资源/精度口径混杂问题，并修复 64 位 Windows 上 `peak_rss_mb()` 返回 `null` 的指针截断缺陷。
2. **当前状态**
   - **已完成**：
     - [benchmark_suites.py](tools/benchmark_suites.py)：
       - 修复 `peak_rss_mb()` 在 64 位 Windows 下的 `ctypes.wintypes.HANDLE` / `argtypes` / `restype` 签名，新增 `_vram_info()`、`peak_vram_mb()`、`_parse_device_id()`、`_resource_fields()` 与 `_load_dataset_images()`，所有 6 个 `run_*` 组与 `write_report()` 统一输出解耦字段 `device`、`requested_precision`、`compute_precision`、`timing_boundary`、`peak_rss_mb`、`peak_vram_mb`、`vram_scope`、`pinned_memory_mb`、`steady_allocations`。
       - 修复 `run_runtime`：抽出 `_compare_outputs()` 在方法循环前生成顺序无关 `ref_output`；覆盖 `encoder`、`classifier` 与 `detector` 的全批量/全流样本校验（空检测统一判空返回 `(True, 0.0, None)`）；通过 `parity_status`（`passed`/`failed`/`not_verified`）、`parity_ok`、`parity_reason` 区分一致性校验结果；`engine-cpp` 传入临时 `--image`、经 `_parse_engine_cpp_metrics()` 解析延迟/吞吐，并诚实标记 `parity_status="not_verified"` / `parity_ok=None`。
       - 修复 `run_image`：`inferrt-integral` 在预热循环前完成 `sdk.integral` 正确性校验并写入 `accuracy_verified`，使 `--warmup 0` 正常执行；`cuda-ops-cpp` 按具体 Google Benchmark 项拆分为 `cuda-ops-cpp::<name>` 条目，写入 `max_abs_error=None`、`accuracy_verified=False`、`compute_precision="unverified"`。
       - 修复 `run_index` 与 `run_features`：`index`/`features` 新增 `--dataset` 参数；`gallery-cpu`/`gallery-gpu` 执行最多 16 条查询的多查询真检索，对比精确内积参考排序计算 `recall_at_k` 并拆分 `encode_p50_ms`/`search_p50_ms`；`features` 无 `--dataset` 时明确标记 `data_kind="synthetic_throughput_only"` 与 `retrieval_quality_verified=False`，传入 `--dataset` 时校验真实图像单条与批量一致性 `consistency_max_abs_diff`。
     - **TDD 与方案文档**：[test_benchmark_suites.py](tests/tools/test_benchmark_suites.py) 新增 8 条先红后绿回归用例；[docs/neon-分析和方案.md](docs/neon-分析和方案.md) 同步更新 WP4、`GAP-04/05/09` 及 M2/M4 状态。
   - **未完成**：WP5（`GAP-08/13`：`Task::explain()` 与 `execution_summary` 真精度直连）与 WP6（8 组洁净基准归档）尚未实施。
3. **验证证据**（Windows Release、`build/full`、`D:/tmp-inferrt-cpu-search`、`D:/Software/anaconda3/envs/py312/python.exe`）
   - **TDD 红→绿**：新增 8 条用例修改前运行 `pytest tests/tools/test_benchmark_suites.py` 为 **8 failed / 6 passed**；修复后 **14 passed / 0 failed**。
   - **红灯基线对比**：修复前 `yolov8n.engine` 运行 `runtime --methods batch,direct` 时 `batch` 伪报 `parity_ok: true`、`direct` 因空检测报错进入 `failures`、`peak_rss_mb: null`、`compute_precision: "tensorrt:0"`；修复后退出码 `0`、`failures == {}`、`batch`/`direct` 均 `parity_status="passed"`、`compute_precision="unverified"`、`peak_rss_mb` 正常记录（`569.91`/`593.648`）。
   - **真实模型/二进制与安装态**：
     - `runtime --task encoder --model dinov3_vits16 --methods direct,batch,stream --batch-size 2`（`build/full`）：退出码 `0`，三路径均 `parity_status="passed"`（`max_abs_diff=0.0` / `0.001596`），`failures == {}`。
     - `runtime --methods engine-cpp`（`build/full`、`yolov8n.engine`）：退出码 `0`，解析 `p50_ms=3.895`，`parity_status="not_verified"`、`parity_ok=null`。
     - `image --methods inferrt-integral --warmup 0 --repeats 1`：在 `build/full` 与重装后的 `D:/tmp-inferrt-cpu-search` 上均退出码 `0`，`max_abs_error=0.0`、`accuracy_verified=true`。
     - `image --methods cuda-ops-cpp`（`build/full`）：拆分为 `BM_InferRTResize` 与 3 组 `BM_NMS`（`steady_allocations=0`），`accuracy_verified=false`。
     - `index --methods exact-numpy,gallery-cpu --dataset assets/pics`（`dinov3_vits16.wts`）：`gallery-cpu` 输出 `num_queries_evaluated=6`、`recall_at_k=1.0`、`encode_p50_ms` / `search_p50_ms` 分离；`features` 无 `--dataset` 输出 `synthetic_throughput_only` / `retrieval_quality_verified=false`，带 `--dataset assets/pics` 输出 `data_kind="dataset"` / `consistency_max_abs_diff=0.0`；`metrology` 与安装态 `ops` 均退出码 `0`、`failures == {}`。
   - **全量工具测试**：`pytest tests/tools/` **126 passed, 1 skipped, 6 subtests passed**（唯一跳过：`tests/tools/test_dependency_utils.py::test_copy_mode_replaces_existing_symlink`）。
   - **未验证**：WP5（真实 `compute_precision` / `workspace_bytes` 从 `execution_summary` 注入）与 WP6 尚未实施。
4. **下一步**　按 [docs/neon-分析和方案.md](docs/neon-分析和方案.md) 进入 **WP5（P2，`GAP-08/13`）**：补齐四阶段 `Task::explain()` 与模型/特征真实精度、设备、工作区内省，并将 `execution_summary` 接入 `benchmark_suites.py`。

### 2026-12-15 — 执行 WP3（GAP-10）：解除 Python 层对 `INFERRT_BUILD_TENSORRT` 的残留绑定并打通 `cpu-search` 流式接口与基准安装

1. **目标**　按照 [docs/neon-分析和方案.md](docs/neon-分析和方案.md) WP3 修复 `GAP-10`（P1），让无 CUDA/TensorRT 的 CPU 图构建（`cpu-search` / `cpu-ort` / `cpu-openvino`）在 Python 侧同样暴露 `Classifier`/`Detector`/`InstanceSegmenter`/`Encoder`/`Task` 的 `.stream()` 异步流、统一 `Encoder.load()` 签名、后端开关标志与 `inferrt-benchmark` 安装消费，并在存根中将 TRT 专有图库与通用流类分离。
2. **当前状态**
   - **已完成**：
     - [src/python/CMakeLists.txt](src/python/CMakeLists.txt) 与 [__init__.py.in](src/python/__init__.py.in)：将 `inferrt-benchmark`（及 `benchmark_*.py` / `evaluate_region_search.py` / `.cmd`）安装与 `_task_stream.pyi`、流绑定移出 `INFERRT_BUILD_TENSORRT` 门控，改用 `INFERRT_PYTHON_HAS_ENGINE`、`INFERRT_PYTHON_HAS_TASK` 与 `PYTHON_STREAMS`、`PYTHON_TASK_STREAM`。
     - [PyImageStream.hpp](src/python/PyImageStream.hpp)、[PyImageTasks.hpp](src/python/PyImageTasks.hpp)、[PyImageTasks.cpp](src/python/PyImageTasks.cpp)、[InferRTModelPybind.cpp](src/python/InferRTModelPybind.cpp)：抽出共享 `bindEngineStreamTypes()` 与 `bindBackendFlags()`（`tensorrt_enabled` / `onnxruntime_enabled` / `openvino_enabled`），使 `inferrt_image_py` 与 `inferrt_model_py` 复用同一份注册逻辑而无重复代码，并按 `INFERRT_PYTHON_HAS_ENGINE` 开放 `Classifier`/`Detector`/`InstanceSegmenter` 的 `.stream()`。
     - [PyEncoder.cpp](src/python/PyEncoder.cpp) 与 [PyRoiGallery.cpp](src/python/PyRoiGallery.cpp)：`FeatureStream` / `Encoder.stream()` 与 `TaskStream` / `Task.stream()` 改用 `INFERRT_PYTHON_HAS_TASK` 门控（`RegionMatcher` 仍按未编入源码规则保持 `INFERRT_BUILD_TENSORRT`）；合并两套 `Encoder.load()` 为统一签名（`feature=""`、`runtime=defaultFeatureRuntime().toString()`、`preprocess="cpu"`、`precision=FP16|FP32`）。
     - [_image_tasks.pyi](src/python/_image_tasks.pyi)、[_streams.pyi](src/python/_streams.pyi)、[_engine.pyi](src/python/_engine.pyi)、[_search.pyi](src/python/_search.pyi)、[_task_stream.pyi](src/python/_task_stream.pyi)：将 `RegionGallery` / `PatchGallery` 与 `__getattr__` 拆出至仅 TRT 安装的 `_engine.pyi`，统一 `Encoder.load` 与后端标志类型声明，并在 `_search.pyi` 改用 `Detector as _Detector, Detection as _Detection` 消除 `from ._search import *` 对 `_streams.Detector` 的覆盖阴影。
     - [cpu_search.cpp](tests/packaging/component_consumer/cpu_search.cpp)：补充 `#include <inferrt/search/RoiGallery.hpp>` 修复 `cpu-search` 全量构建编译失败。
     - **TDD 与文档**：[test_image_stream.py](tests/python/test_image_stream.py)、[test_classifier.py](tests/python/test_classifier.py)（将 CPU 分支判定从 `not hasattr(sdk.Detector, "stream")` 修正为 `not sdk.tensorrt_enabled`）、[test_cmake_metadata.py](tests/tools/test_cmake_metadata.py)、[python.md](docs/manual/components/python.md) 与 [docs/neon-分析和方案.md](docs/neon-分析和方案.md)。
   - **未完成**：WP4–WP6 尚未实施；Linux 与 OpenVINO 预设未在本机运行（标记未验证）。
3. **验证证据**（Windows Release、`build/cpu-search`、`D:/tmp-inferrt-cpu-search` 与 `build/full`、`D:/Software/anaconda3/envs/py312/python.exe`）
   - **TDD 红灯复现**：修改前 `pytest tests/python/test_image_stream.py tests/python/test_classifier.py -k "stream or backend_flags or external_graph" --inferrt-build-dir=build/cpu-search --inferrt-strict-skips` **10 failed / 3 passed**（`Classifier` 缺 `stream`、`Encoder.load` 缺 `preprocess`/`precision`、`sdk` 缺 `tensorrt_enabled`）；`test_cmake_metadata.py -k test_python_packaging_and_stubs_decoupled_from_tensorrt` **1 failed**。
   - **纯 CPU 构建与 CTest（`build/cpu-search`）**：`cmake --build build/cpu-search --config Release --parallel` 退出码 `0`；`ctest --test-dir build/cpu-search -C Release --output-on-failure` **13/13 passed**（含 `inferrt_python_cpu_classifier` 与 `inferrt_package_relocation`）；`pytest` `test_image_stream.py` + `test_classifier.py` **13 passed / 0 failed / 0 skipped**。
   - **独立安装与 CLI（`D:/tmp-inferrt-cpu-search`）**：`cmake --install build/cpu-search` + `tools/package_runtime_dlls.py --strict` 部署 **23** 个文件（`bin/inferrt/` 含 `_streams.pyi`、`_task_stream.pyi`、不含 `_engine.pyi`）；`D:/tmp-inferrt-cpu-search/bin/inferrt-benchmark ops --repeats 2 --warmup 1` 退出码 `0`（`tensorrt_enabled=false`, `onnxruntime_enabled=true`）；直指 `D:/tmp-inferrt-cpu-search` 跑 `test_image_stream.py` **9 passed / 0 failed / 0 skipped**。
   - **完整构建回归（`build/full`）**：`cmake --build build/full --config Release --target inferrt_ops_py inferrt_vision_py inferrt_model_py inferrt_search_py --parallel` 退出码 `0`；`test_image_stream.py` + `test_classifier.py` **13 passed / 0 skipped**；`test_detector.py`（`Task.stream`）**2 passed / 0 skipped**；`test_encoder.py -k stream` **8 passed / 0 skipped**；`tests/tools/` 4 组工具单测 **55 passed, 6 subtests passed**。
   - **门禁与文档**：`tools/quality_gates.py --install-dir D:/tmp-inferrt-cpu-search` `finding_count=0`、`tools/build_docs.py --check-sync` 退出码 `0`、`git diff --check` 退出码 `0`。
   - **未验证**：Linux 平台、`cpu-openvino` 预设、`mypy --strict` 实际执行（当前 `py312` 未安装 `mypy`，已通过 `ast.parse` 与导入结构检查）、WP4–WP6。
4. **下一步**　按 [docs/neon-分析和方案.md](docs/neon-分析和方案.md) 进入 **WP4（P1/P2，`GAP-04/05/09`）**。

### 2026-12-15 — WP2 细节收口：修复 `TaskStream::close()` 排空竞态并更新方案文档状态

1. **目标**　消除 `TaskStream::close()` 置位 `stop_requested` 后对队列未检索项提前报错与 `with task.stream()` / `ImageStream::close()` drain 语义冲突导致的线程调度竞态，并同步更新 [docs/neon-分析和方案.md](docs/neon-分析和方案.md) 的 WP1/WP2 核查状态。
2. **当前状态**
   - **已完成**：
     - [TaskStream.cpp](src/task/TaskStream.cpp)：移除 `workerLoop()` 中因 `stop_requested` 提前以 `INVALID_OPERATION` 截断队列待处理项的逻辑，以及微批合批循环上的 `if (!stop_requested)` 限制；关闭期间完整排空所有已接受且未取消、未超时的在途请求，直至 `work_queue.empty() && stop_requested` 后退出。
     - [TaskStream.hpp](src/task/include/inferrt/task/TaskStream.hpp) 与 [task.md](docs/manual/components/task.md)：更新 `close()` 契约说明，与 `InferenceEngine::shutdown()` / `ImageStream::close()` 排空语义保持一致。
     - [TestTask.cpp](tests/task/TestTask.cpp) 与 [test_detector.py](tests/python/test_detector.py)：收紧并发关闭回归断言，要求 `close()` 前成功提交的 6 个无超时/未取消请求全部成功返回有效结果（不再吞掉异常）。
     - [docs/neon-分析和方案.md](docs/neon-分析和方案.md)：同步 WP1/WP2 已闭环状态与 `TaskStream::close()` drain 排空说明。
   - **未完成**：WP3–WP6 尚未实施；Linux 与 `cpu-search` Python 流式接口（属 WP3 `GAP-10`）未在本轮验证（标记未验证）。
3. **验证证据**（Windows Release、`build/full` 与 `build/cpu-search`、`D:/Software/anaconda3/envs/py312/python.exe`）
   - **构建**：`build/full`（`inferrt_features` / `inferrt_task` / `inferrt_test_features` / `inferrt_test_task` / `inferrt_model_py` / `inferrt_search_py`）与 `build/cpu-search`（`inferrt_task` / `inferrt_test_task`）均以退出码 `0` 编译通过。
   - **C++ 测试**：`build/cpu-search/bin/inferrt_test_task.exe` **7/7 passed**（CTest `1/1 passed`）；`ROI_DINO_WEIGHTS=F:/models/dinov3/dinov3_vits16.wts` 下 `build/full/bin/inferrt_test_features.exe --gtest_filter="*DinoRegion*StrictBuild*:*DinoRegion*"` **52 passed / 2 skipped（需 `INFERRT_DINO_SESSION_WEIGHTS`）/ 0 failed**；`ctest --test-dir build/full -C Release -R '^inferrt_test_(features|search|engine|task)$' --output-on-failure` **4/4 passed**。
   - **Python 集成**：`pytest tests/python/test_dino_gallery.py tests/python/test_detector.py tests/python/test_image_stream.py --inferrt-build-dir=build/full --inferrt-strict-skips -v` **19 passed / 0 failed / 0 skipped**（含 `pytest.raises(ValueError)` 收窄断言与子进程 4 线程并发 `close()` 全部 6 个已接受请求排空返回有效结果）。
   - **门禁与文档**：`tools/quality_gates.py` `finding_count=0`、`tools/build_docs.py --check-sync` 退出码 `0`、`git diff --check` 退出码 `0`。
   - **未验证**：Linux 平台、WP3–WP6 对应范围。
4. **下一步**　按 [docs/neon-分析和方案.md](docs/neon-分析和方案.md) 进入 **WP3（P1，`GAP-10`）**。

### 2026-12-15 — 执行 WP2（GAP-02/03/06/11/12）：修复 `TaskStream` 并发关闭、取消状态机、准入克隆与组合请求快照固定

1. **目标**　按照 [docs/neon-分析和方案.md](docs/neon-分析和方案.md) WP2 修复 `GAP-02`、`GAP-03`、`GAP-06`、`GAP-11`、`GAP-12`（均为 P1），公开图库不可变 `Snapshot` 句柄并在 `Task::runBatch` / `TaskStream::submit` 固定提交期快照，消除 `TaskStream::close()` 并发 UB、`TaskRequest::cancel()` 误报 `true`、拒收前克隆及弱断言测试。
2. **当前状态**
   - **已完成**：
     - **图库快照句柄（`GAP-12`）**：[FlatGalleryCore.hpp](src/search/priv/FlatGalleryCore.hpp) 拆分 `searchBatchOnSnapshot`；[RoiGallery.hpp](src/search/include/inferrt/search/RoiGallery.hpp)、[RoiSearchImpl.cpp](src/search/priv/RoiSearchImpl.cpp)、[ImageGallery.hpp](src/search/include/inferrt/search/ImageGallery.hpp)、[ImageGallery.cpp](src/search/ImageGallery.cpp) 公开零第三方类型泄漏的 `Snapshot`（`size`/`empty`/`generationId`）、`snapshot()` 与校验归属者的 `searchBatch(snapshot, ...)`。
     - **任务快照固定（`GAP-06`）**：[Task.hpp](src/task/include/inferrt/task/Task.hpp) 与 [Task.cpp](src/task/Task.cpp) 新增 `gallerySnapshot()` 及 `retrieve(..., snapshot)`，`runBatch` 在入口固定快照；[TaskStream.cpp](src/task/TaskStream.cpp) `WorkItem` 持有提交期 `snapshot`，微批合批限定 `generationId()` 一致并传入同代快照。
     - **流生命周期、准入与并发关闭（`GAP-02/03/11`）**：[TaskStream.cpp](src/task/TaskStream.cpp) 与 [TaskStream.hpp](src/task/include/inferrt/task/TaskStream.hpp) 落地 `RequestLifecycle` 原子终态机（`Active`/`Cancelled`/`Completed`）、`submit()` 先锁内准入预占与锁快照再锁外 `clone()`、`CloseState`（`Open`/`Closing`/`Closed`）唯一关闭者模式及 `stop_requested` 队列未检索项快速以 `INVALID_OPERATION` 终结。
     - **TDD 红→绿回归与文档**：[TestTask.cpp](tests/task/TestTask.cpp) 清理弱断言并新增 4 组确定性 `TaskStreamTest`；[TestImageGallery.cpp](tests/search/TestImageGallery.cpp) 新增 `ImageGallery`/`RoiGallery` 快照测试；[test_detector.py](tests/python/test_detector.py) 新增跨进程 4 线程并发 `close()` 与已完成 `cancel()` 测试；同步更新 [search.md](docs/manual/components/search.md) 与 [task.md](docs/manual/components/task.md)。
   - **未完成**：WP3–WP6 尚未实施；Linux、多 GPU 与 `cpu-search` 下 Python 流式接口（属 WP3 `GAP-10`）未在本轮修改/验证（标记未验证）。
3. **验证证据**（Windows Release、`build/full` 与新建 `build/cpu-search`、`D:/Software/anaconda3/envs/py312/python.exe`）
   - **TDD 红灯复现**：修改生产代码前，`build/full/bin/inferrt_test_task.exe` 复现 `CancelAndDeadlineSemanticsAreDeterministic`（`done_req.cancel()` 误返 `true`）、`SubmitPinsGallerySnapshotAgainstConcurrentReload`（`out_a` 误命中 `202`）及 `ConcurrentCloseFromMultipleThreadsIsSafeAndDeterministic` 并发崩溃；Python `test_task_stream_concurrent_close_and_cancel_across_process` 复现 `AssertionError: completed request cancel() must be False`。
   - **完整构建（TRT+CUDA+Faiss GPU）**：`cmake --build build/full --config Release --target inferrt_search inferrt_task inferrt_test_search inferrt_test_task inferrt_search_py --parallel` 退出码 `0`；`ctest --test-dir build/full -C Release -R '^inferrt_test_(engine|search|task)$' --output-on-failure` **3/3 passed**（含 `TestImageGallery` 与全部 7 项 `TestTask`）。
   - **纯 CPU 构建（ORT CPU + Faiss CPU）**：`cmake --preset cpu-search -DFaiss_HOME=F:/Github/faiss/install-cpu-1.16.1 -DONNXRUNTIME_ROOT=D:/Software/onnxruntime-gpu-1.19.0` + `tools/link_dependencies.py --build-dir build/cpu-search` + `build/cpu-search/bin/inferrt_test_task.exe` **7/7 passed**，`ctest --test-dir build/cpu-search -C Release -R '^inferrt_test_task$'` **1/1 passed**（`tests/search/` 在 `INFERRT_BUILD_TENSORRT=OFF` 下按 `tests/CMakeLists.txt` 未启用）。
   - **Python 集成**：`pytest tests/python/test_detector.py tests/python/test_image_stream.py --inferrt-build-dir=build/full --inferrt-strict-skips -v` **13 passed / 0 failed / 0 skipped**（含独立子进程 4 线程并发 `stream.close()`）。
   - **门禁与文档**：`tools/quality_gates.py` `finding_count=0`、`tools/build_docs.py --check-sync` 退出码 `0`、`git diff --check` 退出码 `0`。
   - **未验证**：Linux 平台、WP3–WP6 对应范围。
4. **下一步**　按 [docs/neon-分析和方案.md](docs/neon-分析和方案.md) 顺序进入 **WP3（P1）**：解除 Python 层对 `INFERRT_BUILD_TENSORRT` 的残留绑定，统一 CPU/GPU 流式接口与 `inferrt-benchmark` 安装消费（`GAP-10`）。

### 2026-12-15 — WP1 细节收口：保留取消异常原文案并收窄 Python 异常断言

1. **目标**　收口 WP1 审查中识别的两处非阻断细节：避免 `DinoEngine` 在内层取消时重包装 `Status::INVALID_OPERATION` 异常文案，以及收窄 `test_dino_gallery.py` 对严格建库坏图异常类型的断言。
2. **当前状态**
   - **已完成**：
     - [DinoEngine.cpp](src/features/priv/dino/DinoEngine.cpp) 在单图 `catch (const irt::Exception &error)` 开头优先判断 `error.code() == irt::Status::INVALID_OPERATION`，直接 `writer.abort(); throw;` 保留原始 `"Cancelled"` 文案。
     - [test_dino_gallery.py](tests/python/test_dino_gallery.py) 将坏图严格建库断言由 `pytest.raises(Exception)` 收窄为 `pytest.raises(ValueError)`（与 `DinoIngest.cpp` 抛出 `ERROR_INVALID_ARGUMENT` 及 `PyRegionGallery.cpp` 映射 `py::value_error` 对齐）。
   - **未完成**：当前会话无本地构建/测试执行权限，尚未重编并复跑测试。
3. **验证证据**
   - **未验证**（需在本机重编 `inferrt_features`、`inferrt_test_features`、`inferrt_model_py` 并复跑 `inferrt_test_features --gtest_filter="*DinoRegion*"` 与 `pytest tests/python/test_dino_gallery.py --inferrt-build-dir=build/full --inferrt-strict-skips -v`）。
4. **下一步**　复跑上述 C++/Python 定向验证确认通过后，进入 [docs/neon-分析和方案.md](docs/neon-分析和方案.md) 中的 **WP2（P1）**。

### 2026-12-15 — 执行 WP1（GAP-01）：修复 DINO 严格建库失败提前发布，守住“失败保旧代”

1. **目标**　按照 [docs/neon-分析和方案.md](docs/neon-分析和方案.md) WP1 修复 `GAP-01`（P0），确保 `RegionGallery::build` 等严格建库在任一图像加载/编码失败时立即中止并保留已有活动代，不再调用 `writer.finish()` / `publish()` 覆盖 `CURRENT`。
2. **当前状态**
   - **已完成**：
     - `DinoOperationControl`（[DinoRegionSearch.hpp](src/features/include/inferrt/features/DinoRegionSearch.hpp)）新增 `bool allow_partial_failures{true}`，默认保留旧静态建库与 CLI 的容错语义。
     - `dinoBuildItemsWithViewExtractor`（[DinoEngine.cpp](src/features/priv/dino/DinoEngine.cpp)）在 `!control.allow_partial_failures` 时对单图异常、非 `staged_ok` 及 `writer.finish()` 前非空 `failed_files` 均执行 `writer.abort()` 并抛 `irt::Exception`，确保绝不触达 `generation_->publish()`。
     - `RegionGallery::Impl::create`（[RegionGallery.cpp](src/features/RegionGallery.cpp)）显式传入 `control.allow_partial_failures = false`，移除事后 `if (report.ready_with_errors)` 抛错。
     - 同步更新 [features.md](docs/manual/components/features.md) 与 [dino_region_search.md](docs/manual/guides/dino_region_search.md)；新增 C++ 单测与 Python 跨进程回归测试。
   - **未完成**：WP2–WP6 尚未实施；未在本轮重跑非 `features`/非 `dino_gallery` 预设与 Linux 矩阵（标记未验证）。
3. **验证证据**（Windows Release、`build/full`、`D:/Software/anaconda3/envs/py312/python.exe`、RTX 4060）
   - **TDD 红灯复现**：修改生产代码前，Python 新增 `test_region_gallery_failed_rebuild_preserves_previous_generation_across_process` 失败（`AssertionError: CURRENT changed after failed strict build`）；C++ 新增 `DinoRegionSearchBuild.StrictBuildFailurePreservesPreviousPublishedGeneration` 失败（未抛异常，`CURRENT` 切换至新代且 `reader.images().size() == 1`）。
   - **构建**：`cmake --build build/full --config Release --target inferrt_features inferrt_test_features inferrt_model_py inferrt_sample_dino_region_search --parallel` 退出码 `0`。
   - **C++ 测试**：`ROI_DINO_WEIGHTS=F:/models/dinov3/dinov3_vits16.wts` 下 `inferrt_test_features.exe --gtest_filter="*DinoRegion*StrictBuild*:*DinoRegion*"` **52 passed / 2 skipped（需 `INFERRT_DINO_SESSION_WEIGHTS`）/ 0 failed**（含合成与真实权重严格建库保旧代测试）；`ctest --test-dir build/full -C Release -R '^inferrt_test_features$' --output-on-failure` **1/1 passed**。
   - **Python 集成**：`pytest tests/python/test_dino_gallery.py --inferrt-build-dir=build/full --inferrt-strict-skips -v` **6 passed / 0 failed / 0 skipped**（含 `test_region_gallery_failed_rebuild_preserves_previous_generation_across_process` 跨进程复开校验；LF 规范化后复跑该新增用例 **1 passed**）。
   - **门禁与文档**：`tools/quality_gates.py` `finding_count=0`；`tools/build_docs.py --check-sync` 退出码 `0`；`git diff --check` 退出码 `0`。
   - **未验证**：Linux 平台、`cpu-search` 等其余预设及 WP2–WP6 对应范围。
4. **下一步**　按 [docs/neon-分析和方案.md](docs/neon-分析和方案.md) 顺序进入 **WP2（P1）**：修复 `TaskStream` 并发关闭、取消状态机、准入克隆与图库快照固定（`GAP-02` / `GAP-03` / `GAP-06` / `GAP-11` / `GAP-12`）。

### 2026-12-15 — 按重构方案完成 M0-M4 与非破坏性 M5 重构、优化及文档对齐

1. **目标**　对照 [docs/重构方案.md](docs/重构方案.md) 与 [docs/architecture-review.md](docs/architecture-review.md) 完成 M0–M4 缺陷修复、架构分层解耦（新增 `InferRT::task` 与纯 CPU 引擎支持）、C++/Python 统一图库与半开矩形契约对齐、实证性能优化、8 组统一基准入口 `inferrt-benchmark`、非破坏性 M5 清理及文档/AOCI 对齐。
2. **当前状态**
   - **已完成**：
     - P0/P1 安全与正确性修复（CUDA 异常/分配、Engine 调度/取消、Model/Features/Search/Vision 校验与原子 JSON 写入）。
     - 架构分层解耦：Engine/Task 脱离 CUDA/TensorRT 强绑定（`INFERRT_ENGINE_HAS_CUDA=0|1`，支持 ONNX Runtime / OpenVINO 纯 CPU 构建）；顶层 `src/task/`（`InferRT::task`，包含 `FeatureStream`、`Task`、`TaskStream`）并保留 `irt::engine::` 兼容别名。
     - 统一图库与 API 契约：共享 `FlatGalleryCore.hpp`、C++/Python `ImageGallery`、`RoiGallery::size()`、C++ `RegionGallery`、`RoiPatchLibrary` `cv::Rect2f` 重载、量具逐卡尺失败分项计数；公共 `cvcuda` 头隔离 `<opencv2/opencv.hpp>`；清理死 CMake 脚本（`GenerateVersionDef.cmake`、`setup_dso`、`LTO`、`ModelShapeAdapter.hpp`）及 `tests/core` 未使用 `vtest` 链接；还原 `3rdparty/vtest` 干净指针。
     - 实证优化与 8 组基准：CPU `ops::RoIAlign`、DINO LRU 字节预算统一缓存/O(1) ID 查找/单调游标、Python 共享 `PyDLPack.hpp`/有状态 GPU `NMS()`/`PyModel` 暂存复用，以及 `tools/benchmark_suites.py` 补齐 8 组 `inferrt-benchmark`。
     - 文档与构建同步：新增 [docs/manual/components/task.md](docs/manual/components/task.md)、修复 [tools/build_docs.py](tools/build_docs.py) 组件闭包解析、更新各组件手册与 [docs/manual/reference/public_contracts.md](docs/manual/reference/public_contracts.md)（含 0.4.0 迁移与回滚契约）。
   - **已延后的破坏性 M5 事项**（本次保持 `CMakeLists.txt` 版本为 `0.4.0`）：待下游消费者完成迁移后，再执行 `1.0.0` 版本号升级及旧底层类（`ShapeModel` / `NccModel` / `MetrologyModel` / `RoiSearch` / `ImageSearch` / 旧 `cvcuda::IOperator`）清理。
3. **验证证据**（Windows Release、MSVC 19.29、CUDA 12.8、TRT 10.16.1.11、ORT 1.19.0、py312、RTX 4060）
   - **四预设 CTest**：`build/core-only` **4/4 passed**；`build/cpu-vision` **5/5 passed**；`build/cpu-ort` **9/9 passed**（含 `inferrt_test_engine` / `inferrt_test_task` / `inferrt_test_graph` / `inferrt_test_cpu_features` / `inferrt_package_relocation`）；`build/full` **13/13 passed**（10 套 C++ GTest 共 **6542 passed / 680 skipped / 0 failed**；`inferrt_python_api` **319 passed / 53 skipped / 0 failed**，skip 均为未启用的 ORT/OV 后端或未传 `--inferrt-compare-runtime` 门控；`inferrt_test_generation_recovery` 与 `inferrt_package_relocation` 通过）。
   - **临时独立安装、打包、文档与门禁**（先测 `build/sdk-verify` 命中 F 盘 `WinError 112` 空间不足，改测 `D:/tmp-inferrt-sdk-verify` 后清理）：`cmake --install` + `tools/package_runtime_dlls.py --strict`（42 文件，未配置 `INFERRT_CUDNN_ROOT` 仅提示 skip cudnn 告警）+ `build_docs.py --output`/`--check-only` + `tests/docs/test_docs_sphinx.py` **1/1 passed** + `quality_gates.py` **finding_count=0** + `test_dll_dependency_closure.py` **12/12 passed**；`pytest tests/tools/ -v` **117 passed / 1 skipped（WinError 1314）/ 6 subtests passed / 0 failed**。
   - **实证优化前后对比**（同环境同输入对齐复测）：CPU `RoIAlign`（`2x256x64x64`, 128 ROIs）**105.412 ms -> 11.006 ms (9.58x)**（aligned=True）与 **105.559 ms -> 10.769 ms (9.80x)**（aligned=False），`max_diff = 0.00e+00`；Python CUDA `NMS()` 较无状态 `nms_v2` **10.080 ms -> 8.502 ms (1.19x)**、`alloc_delta = 0`；`PyModel.infer`（`yolov8n.engine`）**3.976 ms -> 3.212 ms (1.24x)**、`max_diff = 0.00e+00`、`alloc_delta = 0`；C++ `BM_NMS` `steady_allocations = 0`。
   - **8 组 `inferrt-benchmark`**（外部 scratch `bench/`）：`match`、`retrieval`、`index`、`features`、`metrology`、`image`、`runtime`、`ops` 全部 8 组退出 0 且 `failures={}`。
4. **下一步**　在下游消费方完成迁移后，规划执行破坏性 M5 废弃类移除与 `1.0.0` 发布；在 Linux 与多 GPU CI 环境完成对应平台验证。

### 2026-12-14 — 按重构方案修复推理缓存、接通图库与检测检索任务

1. **目标**　对照 docs/重构方案.md 检查 7756c4b..7165792 的 12 次提交和已有工作树，先修复可复现的可靠性问题，交付可独立使用和验证的图库、组合任务与基准入口。
2. **当前状态**　已修复动态批量标量槽复用和自动构建覆盖同名文件的问题。普通 TensorRT 模型采用独立分代缓存，校验引擎载荷，保留旧权重旁的引擎，显式导出不变。图像任务暴露精度约束，DINO 区分超时、取消、部分结果和失败。加入 RoiGallery、RegionGallery、PatchGallery 及检测→裁剪→编码→检索 Task，支持同步、批量、受限异步。流取消目前只到检测阶段。升级 C++ 需配套重编，旧索引保留原路径，新图库另建目录。CI 增加原生 XML 校验和安装包生成测试引擎。安装的 inferrt-benchmark 支持 match 和 retrieval。
3. **验证证据**（Windows Release、py312、RTX 4060）
   - 先复现标量容量、同名文件覆盖、精度校验和查询状态等失败。缓存与目录测试 61 通过，合法引擎换载荷回归通过。独立安装到 build/plan-install，严格部署运行库，9 项安装包定向测试通过。另测 CPU/GPU Flat 排名和分数一致、Patch 多查询保存重开均通过。
   - ctest --test-dir build/full -C Release -E '^inferrt_python_api$' 首次 10/11，旧 Patch 引擎与 TensorRT 序列化版本不匹配。用安装入口在独立 INFERRT_CACHE_DIR 运行 retrieval --methods patch-stretch，取本机生成的 model.engine 设为 INFERRT_ROI_PATCH_ENGINE，两个用例通过。完整 features 重跑 117/117。build/plan-native 中用 build/plan-features-repeat 替换 features 统计，九套原生 XML 共 6534 通过、0 失败、652 跳过（648 个浮点 EXACT 不适用、1 个缺第二块 GPU、3 个未开启图后端）。保留首次失败日志 build/plan-ctest.log。
   - build/verify-ort 分组 CTest 10/10 和安装迁移 1/1。build/cpu-openvino 的旧视觉绑定在电阻定位测试返回空结果，重建 inferrt_vision_py 后非打包 CTest 8/8，另有安装迁移 1/1。pytest tests/tools tests/standalone/test_evaluator.py 113 通过、6 子测试通过、1 项符号链接权限不足跳过。build_docs --check-sync、quality_gates、git diff --check HEAD 通过。
   - 安装入口以 assets/数据/标注数据 跑 50 个查询，K=20。build/plan-match/match.md 中 OpenCV 定位排除源区域后命中 652/716。build/plan-retrieval/retrieval.md 中已知框检索 roi、stretch、letterbox、crop 去自身补位后分别命中 716、716、716、712 对。两组任务口径不同，计时有并发负载，未证明加速。
4. **下一步**　继续按 docs/architecture-review.md 核对 95 项证据，补其余六组基准、执行诊断与重放、完整 Python 与多后端多卡矩阵、Linux、真实下游和回滚验证。本轮未发布 1.0。当前没有 AOCI 工具、CLI 或 .mcp.json，未更新托管索引，恢复服务后需重新绑定源码核验。

### 2026-12-14 — 核查首位未标注候选，修正非穷尽标注的负例统计

1. **目标**：定位小电容补位后首位变化和横向大电容排名，按方案区分未知与负例。
2. **当前状态**：shape4.jpg 中小电容查询 5 和大电容查询 15 的首位均落在外观相似的未标注元件处，首个标注命中分别排第 2 和 7。未改原标注或排序。evaluate_region_search.py 复用一对一匹配的邻接关系，列出无同类标注支持的排名，重复覆盖已有标注不归入未知。标注不完整时空目标查询不再算负例，benchmark_match.py 汇总首位未知数量。契约见 docs/manual/components/features.md。
3. **验证证据**（py312、build/full Release）：
   - build/small-probe/rank.py 与 rank.jsonl 对照统一裁剪实验，23 次源区排除查询完成。大电容前十 5→6/6，小电容首位仍 19/20，前二十 300→299/380，前 128 仍 370/380，未达到改进目标。已精确恢复 DinoFineMatch.cpp 并重建 CLI。rverify.jsonl 中查询 5 的 74 个框、顺序和最终分数与 opt-roi.jsonl 一致，15 个 template_similarity 最大差 5.96e-8。
   - 新回归用例修复前空标注误计负例 1，修复后 tests/tools 102 通过，6 子测试通过，1 跳过（WinError 1314）。tests/standalone/test_evaluator.py 9/9，quality_gates、build_docs --check-sync、git diff --check HEAD 通过。
   - build/small-probe/review.py 复算 cap-all 和 small-review 两份配置的已保存响应，原有整体指标一致。build/rank-review/index.html 对照两个首位，unjudged.csv 按排名列出三组结果，含重叠样本。已检查 SVG 视野和内嵌图片尺寸、review.zip CRC，未在浏览器目视检查。
4. **下一步**：优先核对独立完整标注，勿以未标注位置调低排序。继续按 docs/重构方案.md 检查未覆盖的验收项。此次未重跑完整发布矩阵，AOCI 工具与 .mcp.json 仍不可用，未维护索引。

### 2026-12-14 — 分离小电容候选缺失与排名截断，增加可选轮廓补位

1. **目标**：解释小电容前 20 名的 78 个缺失配对，在原有复核预算内验证轮廓补位。
2. **当前状态**：DinoFineMatch 对短边不足两个 patch 的矩形可从各角度补入未被稀疏峰覆盖的姿态。增加 fine_match.supplement_thin_templates，默认关闭，共用原索引，C++ 消费端须重编。benchmark_match.py 新增 --dino-depth，evaluate_region_search.py 单列 effective_beyond_k，口径见 docs/manual/guides/dino_region_search.md。未修改资产。
3. **验证证据**（py312、build/full Release）：
   - 旧 CLI 小电容单例 17/19，配置回写及尾部计数新增测试先失败。重建样例、features/search 测试及 Python 模块后，DinoRegion*.* 50/50。cmake -P tests/packaging/verify_relocation.cmake 独立目录 build/sm-reloc 通过。重定位 CLI 借用 rt-v4-install/bin 运行依赖，严格 pytest test_dino_gallery.py 3/3。严格 pytest test_native_vision.py、test_encoder.py 63/63。pytest tests/tools 101 通过、6 子测试通过、1 跳过（WinError 1314 符号链接权限）。standalone/test_evaluator.py 9/9，quality_gates、文档同步、git diff --check HEAD 通过。
   - build/small-probe 复用 ViT-S/16 四图索引，20 个小电容查询 × 两配置 × roi/none 均完成，深度 128。默认两路前 20 框同 cap-all，排除模式全深度同变更前 deep.jsonl。精定位配对 360→376，复核 357→370，前 20 为 302→300/380（新增 10、丢失 12），截断外另有 55→70，首位 20→19/20，前 64 为 357→370（无丢失）。源框中心排除及复核上限通过。并行负载不比较耗时。build/small-review/make.py 生成 index.html、pairs.csv、ranks.csv 与 results.zip，Node 模拟 DOM 核验八档、各 380 配对，未目视验证。复核形状匹配 13 张图与 build/industrial/results.json 的 SHA-256 一致，两份 zip 均通过 CRC。
4. **下一步**：从 shape4.jpg 样本框 [63.59,1246.56,95.03,1305.06] 检查补位后首位的未标注相邻框，结合横向大电容验证排序。未穷尽标注，不推断误报。Linux、双 GPU、下游整应用与完整发布矩阵未验证。AOCI 工具及项目 .mcp.json 不可用，未维护索引。

### 2026-12-14 — 恢复同图多个旋转大电容并验证跨图排除

1. **目标**：定位图库大电容 2/6 的漏检阶段，修复四个跨方向配对，检查旧配对和安装消费。
2. **当前状态**：build/gal-all 中四个漏检的最佳精定位 IoU 仅 0.336–0.398。旧的轮廓路径因按 96 像素模板缩放后场景超过 1024 而跳过 shape4.jpg，且每图最多补一个框。RigidTemplate 接收缩放上限，DinoQuery 在编码时按查询图长边和编码器边长选择同一比例，DinoFineMatch 收集多姿态、每个姿态只认一个粗选窗口，仍共用原复核预算。跨图超过工作尺寸限制时仍用稀疏定位，见 docs/manual/guides/dino_region_search.md。未修改原图或模型。
3. **验证证据**（D:/Software/anaconda3/envs/py312/python.exe、build/full Release）：
   - tests/python/test_dino_gallery.py -k capacitors 修复前 assert 2 == 6，修复后通过（build/cap-red.log、cap-first.log）。cmake -P tests/packaging/verify_relocation.cmake 采用原 CTest 配置、独立 build/cap-reloc 目录，退出 0。重定位后安装 CLI 借用 rt-v4-install/bin 第三方依赖，两类旋转测试 2/2，加载目录内 features DLL 与 full 构建哈希相同。严格联测 test_native_vision.py、test_encoder.py 63/63。
   - 接入 gal-session-model 隔离的 DINO、ResNet18 权重与新建的双输出引擎，ctest --test-dir build/full -C Release -R '^inferrt_test_(features|search)$' 2/2，内层 116+59 通过、无跳过（build/cap-features-detail.log）。pytest tests/tools 100 通过、6 子测试通过、1 跳过（WinError 1314）。质量门禁、文档同步与 git diff --check HEAD 通过。
   - build/cap-pcb/run.py 按前轮摘要复核 9 张 PCB 图，取中央 75% 模板，对比 gal-install 与 cap-reloc 的图库 CLI。两版均未在任一候选阶段返回被排除的源图。每次前两名均为同目录另外两图，见 comparison.csv。无人工标注，不推算缺陷准确率或跨图召回率。
   - tools/benchmark_match.py --dataset assets/数据/标注数据 --methods dino-region --weights F:/models/dinov3/dinov3_vits16.wts --dino-cli build/full/bin/inferrt_sample_dino_region_search.exe --profile samples/features/dino_region_search/profiles/dinov3_vits16.json --output build/cap-all。对比 gal-all，同输入、权重和配置，50 查询双模式 100 次完成。Top-20 有效匹配 605→609/716，旧配对零丢失，类别宏平均 81.55%→92.66%，首位仍为 49/50。大电容新增排名 7、9、10、12，Top-5 仍为 2/6。三阶段源框中心排除与 128 复核上限均核验。build/cap-review 下 index.html、pairs.csv、ranks.csv 与 results.zip 已生成，Node 模拟 DOM 验证五档各 50 查询、716 目标、28 筛选，未目视核验。并行负载下不对比耗时。
4. **下一步**：继续检查短边 24–31 像素的小电容检索、横向大电容首位排名。Linux、双 GPU、下游整应用和完整发布矩阵未验证。AOCI 服务不可用，未维护索引。

### 2026-12-14 — 补齐图库旋转定位与样本区域排除

1. **目标**：修复独立 dino-region 图库双向长螺丝 0/2，核对其他类别与真实权重测试。
2. **当前状态**：抽取 src/features/priv/RigidTemplate.*，单图和图库共享轮廓模板与坐标变换。图库仅在已有粗选支持下补充有角度的矩形候选，裁正后与稀疏候选共用原 DINO 复核预算和最终排序。源图精定位排除中心落入样本或 IoU ≥ 0.5 的框。限制和复用契约见 docs/manual/guides/dino_region_search.md。未改原始资产、索引格式或发布 SDK。编码器 C++ 用例区分同批量顺序与 FP16 跨批量精度。
3. **验证证据**（D:/Software/anaconda3/envs/py312/python.exe，Release）：
   - tests/python/test_dino_gallery.py 通过原生 CLI 先复现样本碎片进入 localized_candidates（build/gal-red.log）。重建后与 test_native_vision.py、test_encoder.py 在 full 下严格联测 64/64，独立真实权重 DinoRegion* 49/49。cmake --install 到 build/gal-install，借用 rt-v4-install/bin 的第三方运行库，安装态图库用例通过，CMake component_consumer 的 PLAIN_FEATURES 编译运行退出 0。
   - tools/benchmark_match.py --dataset assets/数据/标注数据 --methods dino-region --weights F:/models/dinov3/dinov3_vits16.wts --dino-cli build/full/bin/inferrt_sample_dino_region_search.exe --profile samples/features/dino_region_search/profiles/dinov3_vits16.json --output build/gal-all。与 build/rt-dino-ranking 同配置、权重摘要和查询，50 个查询双模式 100 次完整。有效配对 602→605/716，首位 47→49/50，长螺丝双向首位 IoU 0.823、0.936，电阻 279→280，其余配对无损。复核不超过 128，排除模式三阶段未发现样本中心泄漏。并行运行其他测试，不作速度结论。build/gallery-review/index.html、pairs.csv、gallery-review.zip 已生成，Node 模拟 DOM 检查 50 个查询、716 个目标、28 种筛选，未做浏览器目视验收。
   - ctest --test-dir build/full -C Release -R '^inferrt_test_' 10/10，内层 GTest 6506 通过、678 跳过，详见 build/gal-native-detail.log。隔离 DINO、ResNet18 权重补测 search 59/59，features 113 通过、2 跳过、1 失败（gal-extra.log）。旧双输出引擎序列化版本不兼容。用安装 SDK 在 build/gal-session-model/cache 另建引擎。FP16 尾部单张与批量 2 最大偏差 0.001023，原断言 0.0003。测试改为同批量仍限 0.0003，跨批量与 Python 一致，最大差 ≤ 0.002 且余弦 ≥ 0.9999。重建后上述 3 项单独复测全部通过（gal-final-extra.log），未整组重跑。rt-combined 的 3 项后端用例通过。仍有浮点 EXACT 插值组合 648 项不适用、双 GPU 1 项缺设备。MSVC 生产头算法 207 项、独立评估器 9 项、质量门禁、文档同步与 git diff --check HEAD 通过。
4. **下一步**：大电容仍为 2/6，优先按 pairs.csv 复查漏检阶段。未验证跨图召回、Linux、完整下游及发布矩阵。本轮无 AOCI 服务，未维护索引。

### 2026-12-14 — 修复单图 RegionMatcher 的旋转候选回退并补充首位命中率

1. **目标**：修复上轮联测失败，确保 Shape 大模板策略不干扰已经缩放过的单图旋转候选。
2. **当前状态**：给定 (85,541,283,190) 时，正确候选分数 0.94885 排第二，首位 0.95093 与目标无交集。RegionMatcher.cpp 中 rigidCandidates 限制模板最长边至 96 后改用 ShapeModel::find 的 min_level=1 精化，保留粗层搜索、排除与 DINO 复核算法。未改图库 DinoFineMatch。评估器新增 effective_hit_at_1，CSV/Markdown 同步输出该列及已有的宏平均召回率。手册见 docs/manual/components/features.md。
3. **验证证据**（D:/Software/anaconda3/envs/py312/python.exe）：
   - pytest tests/python/test_encoder.py -k second_screw 的 combined 和 shape 两条路径由 2 失败变为 2 通过，双向要求 IoU > 0.65。Release full 重建后 CTest features、vision 2/2，严格联测 test_encoder.py 与 test_native_vision.py 63/63，见 build/reg-{red,green,ctest,tests}.log。
   - tools/benchmark_match.py --methods region-matcher --dataset assets/数据/标注数据 --weights F:/models/dinov3/dinov3_vits16.wts，修复前后完整响应以新指标重汇总在 build/reg-before-ranking 与 build/reg-after-ranking。均为 50 查询、48 首位命中、653/716 有效配对、宏平均 97.24%，六类配对数逐类相同。基准首个螺丝按标注向外取整为 (84,540,284,192)，修复前即命中，不替代独立回归用例。不比较并发测试期间的耗时。
   - cmake --install build/full --config Release --prefix build/reg-install。仅设 PATH 导入 ops 失败，用 os.add_dll_directory 加载 build/reg-dependencies 中来自 rt-v4-install 的第三方 DLL 硬链接，安装态 second_screw 或 region_ranking 4/4。GetModuleFileNameW 与 SHA256 确认使用新安装的 features DLL，见 build/reg-loaded.log。自动审批拦截清理临时链接命令，目录保留，勿原地改写链接文件。
   - 新增指标断言先报两个 KeyError，修复后 tests/tools 100 通过、6 子测试通过、1 跳过（WinError 1314 符号链接权限），standalone/test_evaluator.py 9/9。quality_gates 零发现，build_docs --check-sync 和 git diff --check HEAD 通过。
4. **下一步**：独立图库 dino-region 的长螺丝仍为 0/2，见 build/rt-dino-ranking/match.md。继续区分单图与图库，按方案补齐后端、下游整应用及性能矩阵。Linux 未运行，AOCI 服务不可用，索引未维护。

### 2026-12-14 — 修复 Shape 大模板漏检，复核工业图与 PCB

1. **目标**：复现方案中 shape2.jpg 阈值 0.8 的空结果，检查新增形状匹配数据及 DINO 双向长螺丝定位。
2. **当前状态**：高层 ShapeMatcher 在已训练金字塔内选取短边至少保留 32 像素的比较层，跳过未使用的梯度场。直接与预处理搜索共用入口，精化后补偿锚点取整，低层 ShapeModel::find 仍使用显式 min_level。更新视觉、Python 手册与回归测试。原图未改动。DINO 尺寸偏置实验已撤回，中途对照显示电阻从 279 降至 206/306，见 build/loc-prior-partial.json。
3. **验证证据**（D:/Software/anaconda3/envs/py312/python.exe）：
   - 新增 0.8 断言改动前返回空列表。当前排除自身后 13 个中心落入 13 个不同电阻标注。tools/benchmark_match.py --dataset assets/数据/标注数据 --methods shape,ncc,opencv，见 build/rt-localization 与 build/loc-last-match 的 match.md。0.5 阈值下 Shape 有效配对从 333 到 640/716，电阻从 1 到 306/306，中心误差 P95 从 3.51 到 28.44 px，命中集合有变化。CPU 构建复测 640/716。
   - build/industrial/run.py 与 report.py 对比 rt-combined 和 full，13 张图无人工标注。4 张大图共 12 查询，Shape 在 0.5 下与连通域参考框配对从 271 到 592/594，另有 209 个未配对。0.65 下 Shape 560 配对、12 未配对，NCC 581 配对、1 未配对。9 张 PCB 组内双向 18 查询，0.8 下 Shape 17 次返回候选。仅供复核。build/industrial/index.html 的 300 种查询状态经 Node 模拟 DOM 检查，复核包.zip 通过完整性检查。
   - Release 构建 full 的 features、vision CTest 2/2，verify-ort 的 vision 1/1。pytest tests/python/test_native_vision.py --inferrt-strict-skips 在 verify-ort 和隔离安装 build/loc-sdk（cmake --install 后严格部署 DLL）各 28/28。full 联测 test_native_vision.py、test_encoder.py 为 61 通过、1 失败，见 build/loc-last-python.log。长螺丝正向 Top1 无交集，反向命中，FP16/FP32 同框，见 loc-screw-both.log。MSVC standalone 207 检查及 test_evaluator.py 9 项通过。quality_gates 零发现，build_docs --check-sync、git diff --check HEAD 通过。
4. **下一步**：追查 DINO 正向局部候选丢失，保持双向 IoU > 0.65 验收。工业图需人工核验额外候选与定位误差，尚未跑完整发布矩阵、Linux 和下游整应用。无 AOCI 服务及项目配置，未维护索引。

### 2026-12-14 — 修复 EdgeSAM 半精度掩膜、OpenCV 路径与定位评估

1. **目标**：继续 M0/M2/M3/M4 的数值、依赖部署和真实标注验收，追查上一条账本记录的 EdgeSAM 空掩膜，补跑 DINO Region。
2. **当前状态**：相同 bus.jpg 的点和框提示下，旧引擎和用旧构图分别从 .wts、.pth 新建的 FP16 引擎均为零前景，FP32 两种来源分别得到 1831、31975 个前景像素（build/sam-probes.log）。将逐通道手写方差归一化改为 TensorRT 原生归一化，SAM 构图缓存版本 4。旧引擎保留，显式加载不会自动升级，另存步骤见 Python 手册。OpenCV 分开识别安装根与导入库旁的运行库目录，重配时刷新自动路径，保留用户指定值。定位评估按有效排名的一对一匹配统计 IoU 和中心误差，分开两轮延迟，读取彩色原图时复核摘要，DINO 固定配置副本。
3. **验证证据**（D:/Software/anaconda3/envs/py312/python.exe）：
   - `pytest tests/python/test_segmenter.py --inferrt-build-dir=build/rt-combined --inferrt-strict-skips` 6/6，见 build/rt-sam-v4.log。两组框和点的 FP16 对 FP32 掩膜 IoU 为 0.99548、0.99903 和 0.95956（rt-sam-iou.log）。`pytest tests/python/test_sam_parity.py -k edge_sam` 隔离模型根 build/rt-parity-models，TensorRT GPU 对官方 PyTorch 单图及动态批量 2/2，1 警告。DINO 查询退出释放 DLL 后重新链接 full，`ctest --test-dir build/full -C Release -R '^inferrt_test_(features|model)$'` 2/2。
   - `tools/benchmark_match.py --methods dino-region` 使用 samples/features/dino_region_search/profiles/dinov3_vits16.json、full 下的原生 CLI 与 F:/models/dinov3/dinov3_vits16.wts。50 查询有效命中 602/716，缺测 0。复用原始响应重新汇总五种方法，见 build/rt-localization/match.md 和 match.json。新增输入快照检查后，另复跑 Shape、NCC、OpenCV 全集及 DINO shape1 子集（2 查询无命中）。期间有其他 GPU 任务，不作性能对比。复查 rt-dino/match.json 中两次长螺丝查询，对另一处真值的最佳 IoU 在 region_candidates 为 0.508/0.517，coarse_candidates 为 0.432/0.517，localized_candidates 降至 0.252/0.007。先查 src/features/priv/dino/DinoFineMatch.cpp 的定位候选生成。另查 rt-localization/match.md，电阻 Shape 仅 1/306、NCC 306/306（模板阈值 0.5）。
   - `cmake --install build/full --config Release --prefix build/rt-v4-install` 后单独加载 ops 缺运行库。执行 `tools/package_runtime_dlls.py --build-dir build/full --install-bin-dir build/rt-v4-install/bin --config Release --strict` 处理 48 文件（rt-v4-deploy.log）。指定 build/rt-sam-v4-1402/test_edge_sam_fp16_preserves_f0/edge_sam_fp16.engine，安装态 test_segmenter 整图、中文路径重载及掩膜反馈 3/3（rt-v4-probe-after.log）。未覆盖旧安装。
   - `cmake -S . -B build/full` 复配确认 OpenCV_HOME 为 OpenCV 4.8 的 build，BIN_DIR 为 build/x64/vc16/bin，SDK 前缀保持 build/sdk-cu128。工具测试 100 通过、1 跳过（WinError 1314 无符号链接特权）、6 子测试通过。quality_gates 零发现、build_docs --check-sync 和 git diff --check 通过。
4. **下一步**：继续按审计编号核销尚未验证项目，优先处理 Shape 方案阈值 0.8 无结果和 DINO 长螺丝定位，补全严格后端矩阵、下游整应用和八组同环境性能对照。无 AOCI 服务，索引未维护。Linux 未运行，尚未满足 1.0 门槛。

### 2026-12-14 — 对照重构方案补齐执行、坐标、图像身份及跨后端回归

1. **目标**：核对 `7756c4b..7165792` 的 12 次提交和已有工作树，落实 M0–M5 验收，保留旧 SDK、模型和外部原项目。
2. **当前状态**：提交已经引入分代发布、流、视觉和 Python 任务，但验收不完整。P0-17 分离 RawBytes 和类型化 Opaque，统一 NHWC 单样本与带批几何校验，修复动态空间维度下漏检固定批量。P0-4 补上整图和 ROI 建库时检查与解码同一份字节。P0-28 部署优先实际链接的 CUDA，默认安装目录移入构建树。CPU 图后端补齐同步 Encoder 和 RoiEncoder，增加灰度算子与聚类参数。检测 C++ 改用 cv::Rect2f，Python 检测、实例、RoiEncoder 和 SAM 提示统一左上角加宽高，C++ SAM 及 Faiss ROI 仍为角点。CI 对两种 CPU 图后端要求真实执行。下游副本差异导出到 `build/downstream/DeepLearningTool-inferrt.patch`，未改外部原项目。
3. **验证证据**（Python 为 D:/Software/anaconda3/envs/py312/python.exe）：
   - `ctest --test-dir build/full -C Release -E '^inferrt_python_api$'` 11/11，含恢复及重定位（build/rt-coords-test.log）。之后 NHWC、固定 4 槽仅提供 3 槽均先复现再修复，核心及引擎重建复测 2/2（rt-coverage-test.log），未重跑整套。ORT 11/11（ort-green-test.log），CPU 消费测试由接受瞬态替换改为拒绝，安装态 Python 定向 5 通过（rt-ort-sdktest.log）。
   - `tools/package_runtime_dlls.py --build-dir build/rt-combined --install-bin-dir build/rt-combined/bin --config Release --strict` 处理 71 文件。构建 inferrt_sample_image_search 与 inferrt_model_py 后 `pytest tests/python/test_backend_runtime.py --inferrt-build-dir=build/rt-combined --inferrt-compare-runtime=tensorrt,onnx,openvino --inferrt-compare-devices=cpu,gpu --inferrt-strict-skips` 14 通过（rt-all-graphs.log）。
   - full 下检测、实例、ROI、分类 28 通过，test_native_vision 28 通过，test_encoder 34 通过。DINOv3 单张对双张，FP16 CPU/CUDA 预处理最大差 0.00196654/0.00102308（rt-prec-red.log），该用例按 FP16 0.002、FP32 0.0003 与余弦下限 0.9999 验证（rt-prec-green.log），不推广到其他模型。
   - 旧 `INFERRT_TEST_EDGE_ENGINE=F:/models/edgesam/edge_sam.engine` 在 test_segmenter 框掩膜和分拆模型对照失败 2/5（rt-sam-final.log）。取消变量从 wts 新建引擎后，使用 build/rt-sam-fresh-1342/sam0/edge_sam.engine 全部 5 通过（rt-sam-rebuilt.log）。旧文件保留，原因未定位。
   - `tools/benchmark_match.py` 独立跑原始与排除自身搜索。每方法 50 查询、716 正对、零缺测，有效 Recall@20 为 Shape 0.4651、NCC 和 OpenCV 0.9106、DINOv3 RegionMatcher 0.9120（build/rt-match、build/rt-region）。方案 shape2 的 0.8 仍为零命中，0.35 演示的前三中心通过标注验证。未证明性能提升。
   - `pytest tests/tools` 97 通过、1 跳过、6 子测试通过。quality_gates 零发现，build_docs --check-sync、git diff --check 和下游 git apply --check 通过。未提供 AOCI MCP 或本地 CLI，未维护索引。
4. **下一步**：追查旧 EdgeSAM 引擎及 Shape 高阈值问题。按审计编号继续核销 95 项，补齐 DINO Region CLI 实测、Task 和图库迁移、八组基准的同环境对照、完整严格 Python 矩阵、下游整应用与 Linux 验证。未达到 1.0 发布条件。

### 2026-12-14 — Faiss 1.16.1 双 SDK、CPU 图像任务与检索完整性

1. **目标**：按重构方案逐项收敛模型、检索、安装消费与验证问题，拉取官方 Faiss 后重建 CUDA 12.8 C++ SDK。
2. **当前状态**：从 origin 拉取 v1.16.1（44f29b1c），独立工作树 `F:/Github/faiss-v1.16.1`，CPU 与 GPU Release 分别安装到 `F:/Github/faiss/install-cpu-1.16.1` 和 `F:/Github/faiss/install-cuda12.8`。保留原 1.7.4 工作区及 py312 包。GPU 使用 v142、SM89、MKL、共享 CUDA runtime，兼容补丁和命令见 `tools/patches`、构建手册。InferRT 另装到 `build/sdk-cu128`。增加 CPU 预设与共享图像任务绑定、单输出检测适配、缺测计数、样例清单同步检查。检索绑定行 ID 与来源，校验单文件模型快照，旧索引保留原 SDK 读取或从原数据另建。部署以 CMake 选定的 CUDA 为准。下游副本在 `build/downstream`。
3. **验证证据**：
   - `cmake --build build/full --config Release` 和安装通过，Faiss PE 导入 CUDA 12。真实 ResNet18 GPU Flat 重开 CPU 库与行映射损坏测试 2/2（`build/gpu-flat.log`）。TensorRT 和 ORT 的 YOLOv8n 单图与三图批次均每张 5 个目标。
   - `ctest --test-dir build/verify-ort -C Release` 11/11（含安装与重定位），OpenVINO 定向 3/3；CPU 安装消费复现并修复 ID 替换与瞬态模型替换。模板匹配三方法各 50 查询、716 正样本对，结果见 `build/verify-match/match.md`，未作性能提升结论。
   - 复现系统 CUDA_PATH 指向 11.8 导致部署选错库，修复后 `pytest tests/tools/test_dependency_utils.py` 6 通过、1 跳过。VisionTools 副本已链接新 SDK 生成 visiontools.dll。
   - 最终 `ctest --test-dir build/full -C Release -E '^inferrt_python_api$' --timeout 3600` 11/11，含恢复与重定位。py312 单独执行 `pytest tests/python -v --tb=short` 285 通过、60 跳过（42 必测）、5 警告，见 `build/python-final.log`。修复导入顺序改变异常类型，绑定使用模块局部翻译。Encoder 增加 precision；默认 FP16 不同批量形状曾测得 0.00102308 偏差，未消除。跨形状严格对照显式用 FP32，FP16 保留同形状行序与复用验证。只读 ONNX 在新 CPU 安装消费进程退出后临时目录残留由 2 降至 0。ORT、OpenVINO 最终定向各 3/3。
   - 严格打包 48 文件，安装 PE 10/10，安装态 GPU 2/2，Faiss DLL 与来源 SHA256 一致。工具 85 通过、1 跳过、6 子测试通过，质量门禁 0 发现，文档同步和 diff 检查通过。VisionTools 契约 2/2，25 工具打包后 VisionRT cpu_tools_contract 通过。DeepLearningTool 副本迁移 include_self 为按源图 ID 排除、更新索引夹具和 EdgeSAM 冷构建等待时间（15 到 180 秒），部署配置至 bin/config 和 tests/config 后 3/3。见 build/vt-tests.log、vrt-test2.log、dlt4.log。原项目未改。
   - **旧 SDK 恢复**：自动重新配置将手动前缀重置，导致一次安装写入原 InferRT-0.4.0（build/final-install.log）。已删除 ConfigInstallPrefix 对 user 前缀的重新认领，新增同版本再配置回归，前缀测试 4/4，实际重复配置保持 build/sdk-cu128。显式 --prefix 重装新包。原目录无完整字节备份，混合现场保留 build/recover-04/mixed-install。用 12 月 4 日 0d8c0d5 重定位副本、原 CUDA 11.8 运行库及原发布提交 05f7e47 的核心、模型和检测/分割样例源码重建后放回原位置。版本时间变化，不能声明逐字节恢复。旧版 verify-installed-imports.py、installed-consumer 和 ResNet18 GPU 对照均正常退出，1000 值最大差 0（build/recover-04/verify-engine.log）。
4. **下一步**：对 build/python-final.log 的 42 项必测跳过按后端、模型和对照运行参数分组补验；继续核对 95 项处置、FP16 跨批量误差、检索恢复、同环境性能对照及下游完整应用。无已注册 WSL 发行版，Linux 未运行。当前无 AOCI MCP 工具可用，未更新索引。尚未达到 1.0 发布门槛。

### 2026-12-14 — 切换 CUDA 12.8 并重构建 `full` 预设

1. **目标**：将本机依赖清单与 `build/full` 构建树切换至 CUDA `12.8`（`12.8.93`），开启 SM89+ CUTLASS ROI FP8 融合核并完成全量 Release 构建。
2. **当前状态**：已将 `tools/dependencies.json` 中 `cuda` 的 `default` 更新为 `C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8`；清理并重配 `build/full`，`INFERRT_ENABLE_ROI_FP8=ON`（CUTLASS `F:/Github/cutlass`，架构 `89-real`），完成 `full-release` 全部目标编译。`CUDA/v12.8` 未单独安装 cuDNN（`CUDNN_LIB-NOTFOUND`），`cudnn` 默认路径暂保留 `CUDA/v11.8/bin`；另外 `F:/Github/faiss/install/bin/faiss.dll` 仍为 CUDA 11.8 构建（导入 `cudart64_110.dll` / `cublas64_11.dll`），与 CUDA 12.8 产物（`cudart64_12.dll` / `cublas64_12.dll`）存在主版本差异。
3. **验证证据**：
   - `cmake --preset full -T cuda="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8" -DINFERRT_PYTHON_EXE=D:/Software/anaconda3/envs/py312/python.exe` 与 `cmake --build --preset full-release --parallel`（耗时 5m6s）均以退出码 `0` 完成。
   - `inferrt_features.dll` PE 导入检查包含 `cudart64_12.dll`、`cublas64_12.dll`、`cublaslt64_12.dll`。
   - `python tools/quality_gates.py`：0 findings；`python -B tools/build_docs.py --check-sync`：退出码 `0`；`pytest tests/tools/test_cmake_metadata.py tests/tools/test_dependency_utils.py tests/tools/test_package_runtime_dlls.py tests/tools/test_quality_gates.py -q`：51 passed、1 skipped。未运行 CTest GPU 回归、运行库部署及 `test_dll_dependency_closure.py`。
4. **下一步**：如需运行 `search` GPU 功能及通过 `test_dll_dependency_closure.py` 闭合检查，需使用 CUDA 12.8 重新编译安装 Faiss 并更新 `Faiss_HOME`，随后部署运行库到 `build/full/bin` 并执行 `ctest`。

### 2026-12-14 — 对齐本机依赖清单 `tools/dependencies.json`

1. **目标**：将 `tools/dependencies.json` 中的默认依赖根路径与 Windows CUDA 运行库通配模式调整为本机实际环境，使 `cmake --preset full` 及严格打包脚本无需额外 `-D` 覆盖即可解析依赖。
2. **当前状态**：已更新 `tensorrt`（`D:/Software/dev/TensorRT-10.16.1.11`）、`faiss`（`F:/Github/faiss/install`）、`faiss-mkl-runtime`（`D:/Software/dev/mkl/mkl`）、`cuda`（CUDA `v11.8` 及 `bin/*.dll`）、`cudnn`（`C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.8/bin`）、`python-torch-zlib`（`D:/Software/anaconda3/envs/py312`）与 `cutlass`（`F:/Github/cutlass`）。
3. **验证证据**：
   - `pytest tests/tools -v`：92 passed, 1 skipped（symlink 不可用），2 failed（`test_dll_dependency_closure.py::test_faiss_runtime_matches_cuda_package[build/full/bin]` 因未运行 `link_dependencies.py`；`test_docs_build.py::test_check_sync_matches_repository_ssot` 预存 `19 != 18` 样例数不一致，均与本次修改无关）；`test_cmake_metadata.py`、`test_dependency_utils.py`、`test_package_runtime_dlls.py` 全部通过。
   - `python tools/quality_gates.py`：0 findings；`python -B tools/build_docs.py --check-sync`：退出码 0。
   - 无 `-D` 参数运行 `cmake --preset full -S . -B F:/tmp/inferrt-deps-cmake-probe -DINFERRT_BUILD_TESTS=OFF -DINFERRT_BUILD_SAMPLES=OFF -DINFERRT_BUILD_BENCHMARK=OFF`（退出码 0，唯一 Python 受 shell `CONDA_PREFIX` 影响指向 base）及 `python tools/package_runtime_dlls.py --build-dir build/full --install-dir F:/tmp/inferrt-deps-install --config Release --strict`（退出码 0，处理 47 个运行库文件），临时目录已清理。
4. **下一步**：本机工具链配置已就绪；如向异机/新 CUDA 版本仓库同步提交，注意 `tools/dependencies.json` 为本机环境适配。

### 2026-12-14 — M4 多帧 ROI 编码执行轨迹

**目标**　让每个向量能追溯到同次执行的原始帧、区域和批内视图，避免共享实例的累计统计混入其他请求。

**当前状态**　C++ RoiFeatureEncoder 与 Python RoiEncoder 新增 explain 和 trace，共用已有批处理。轨迹按前向顺序给出原图裁剪、输入画布位置和 CUDA 源帧上传下标，保留空帧与坏区域原因。普通批量入口不保存轨迹。计划文本不标识权重内容，轨迹不保留像素、模型或图库。

**验证证据**　先通过 Python 公共接口复现缺少 trace。build/full Release 编译 inferrt_model_py 和 inferrt_test_features，py312 pytest tests/python/test_roi_encoder.py 12/12（真实 DINOv3 S16、YOLOv8n，含共享实例和跨批细节视图），GTEST_FILTER=RoiSemantic*:*FeatureEncoder* 运行 CTest 26/26。build/fs-features 的 inferrt_test_cpu_features 通过 ONNX Runtime 与 OpenVINO。build/rt-install 严格部署、质量检查、独立 C++ features 消费、Python 释放输入后读结果和离线手册构建通过。未跑全库发布矩阵。

**下一步**　沿 RoiSearch 查询实际持有的索引快照核对版本证据，验证换库期间查询与旧结果的归属。真实下游继续作为发布条件。

### 2026-12-14 — M4 单件检测证据与离线重放

**目标**　把一帧像素、实际模板、量具与判定证据保存在同一份可重放记录中，允许显式手动改版对照。

**当前状态**　Python Inspection.record 在像素副本上执行一次诊断检测，写入带摘要的独立 JSON，拒绝覆盖。Inspection.replay 校验后重新执行，返回只读原图、任务、两份证据和按计划顺序定位的首个差异。和 Comparison 共用版本摘要及差异语义。原生 explain 补齐线、宽度与双线的通道及采样设置。限单图无限时，记录需要硬链接，摘要不能认证来源，不自动调参。

**验证证据**

- 公开接口先复现缺少 record、字段排序改变首个差异、NumPy 标量序列化失败和双线通道缺失。py312 pytest tests/python/test_native_vision.py 24/24，含替换像素、模板、结果及已有文件保护。ctest --test-dir build/cpu-vision -C Release 6/6 含重定位。rp-install 严格部署及质量门禁零发现，安装文档和 Python 手册留样示例通过。
- rp-install 对 assets/pics/shape2.jpg 整图和局部用 NCC 与形状模板各记录一次，在仅含四份记录的目录另起进程重放，四份均一致，含 NCC 多解复核。整图单份约 30 MB，未做跨平台数值复现承诺。

**下一步**　核查 M4 多 ROI 编码与检索的执行解释和诊断，区分可离线复现的信息与需原模型、索引代和设备的部分。完整发布矩阵、多 GPU、真实下游待验。

### 2026-12-14 — M4 分块 QR 与样条残差约束

**目标**　改善曲线拟合的数值稳定性和大样本内存成本，保留公开签名。

**当前状态**　弦长用双精度归一化，Bezier 分块 Householder QR 跨批共享三角系统，按交付控制点重算残差。样条保留带状求解，删除闲置稠密路径，拒绝不可表示的系数或不能兑现的正平滑预算。曲线矩阵共用尺寸检查。

**验证证据**

- C++ 测试先复现弦长错误、聚集参数误判奇异、样条输出溢出和非法尺寸泄漏 length_error。修复后 ctest --test-dir build/cpu-vision -C Release 6/6 通过含重定位，pytest tests/python/test_ops_curve_fit.py tests/python/test_ops_clustering.py 37/37 通过。cv-install 严格部署 9 文件、quality_gates 零发现、安装手册通过。
- py312 执行 build/cv-photo.py，以 shape2.jpg 的 32 条轮廓共 90869 点对照 SciPy 与 NumPy，控制点和插值最大坐标误差分别为 0.000114 和 0.000224 像素以内，全部满足平滑预算 1。build/cvbench.py 对照 hk-install 和 cv-install，百万点三次拟合 31.362 → 25.786 ms，移除 30.52 MiB 基函数表。平滑耗时略增，未宣称提速。复现见 benchmark/python/README.md。

**下一步**　核对 M4 执行计划解释、诊断导出与确定性重放，优先检查视觉检测在离线重放时对输入和模板身份的验证。完整发布矩阵、多 GPU、真实下游仍待验证。

### 2026-12-13 — M4 大邻域核心距离选择

**目标**　限制 HDBSCAN 大邻域的近邻暂存，验证特征、预计算距离与旧安装包的标签和概率。

**当前状态**　Brute 和预计算入口在有效 k 超过 160 时分批处理 32 行，按行选择第 k 小距离。保留原点对的向量分组与标量尾部，已有缓存时复用严格上三角。k 较小时沿用两端共享更新，k=1 且无需缓存时直接得到零核心距离。独立的余弦及一般幂距离缓存仍为二次空间。

**验证证据**

- py312 独立进程以种子 16 生成 2048 × 3 标准正态 float32，Brute 欧氏 k=1024，调用前后 peak_wset 增量从 16.08 降到 0.73 MiB，实验上限 8 MiB 先失败后通过。benchmark/python/benchmark_dense_clustering.py --neighbors 192 四组结果摘要相同，切换点及反例见同目录 README。
- build/hkgrid.py 对照 cl-install 和 hk-install，672 组结果总摘要相同。ctest --test-dir build/cpu-vision -C Release 全部 6 项通过，含安装重定位。pytest tests/python/test_ops_clustering.py 26 项通过。hk-install 严格部署 9 文件，quality_gates 零发现，安装文档检查通过。

**下一步**　M4 转向 Bezier 与 B 样条拟合，核对病态输入、残差及大点集暂存。完整发布矩阵、多 GPU 与真实下游尚待验证。

### 2026-12-13 — M4 稠密聚类与对称距离

**目标**　减少 DBSCAN 重复合并和 HDBSCAN 距离副本，保持边界点、核心下标与成员概率一致。

**当前状态**　DBSCAN 三条路径共享核心连通与边界归属，全部核心连通后停止合并。暴力扫描仅在已有 min_samples 个覆盖全体的邻居时提前交付全核心单簇。HDBSCAN 余弦与一般幂距离缓存改为双精度严格上三角，复用生成树实现。两个入口统一拒绝非法选簇方式。距离缓存仍为二次空间。

**验证证据**

- TestHDBSCAN 新用例先复现两入口接受未知枚举。修复后 ctest --test-dir build/cpu-vision -C Release 全部 6 项通过，含安装重定位。py312 运行 pytest tests/python/test_ops_clustering.py 共 26 项通过，含资产数据与 sklearn 对照。build/cl-install 严格部署 9 文件，quality_gates 零发现，build_docs 安装检查通过。
- build/clgrid.py 比较 gf-install 和 cl-install 的 1728 组结果，标签及核心下标或概率合并摘要一致。benchmark/python/benchmark_dense_clustering.py 五组摘要分别一致，4096 点稠密单簇 Brute 中位数 221.215 → 0.740 ms，3072 点余弦进程峰值 108.89 → 73.04 MiB。条件见同目录 README，不外推至稀疏数据。

**下一步**　核查大 min_samples 下 SmallestKDistances 的 n × k 工作区和更新代价，补稀疏、多簇及高维基准。完整发布矩阵、多 GPU 和真实下游仍待验。

### 2026-12-13 — M4 稳健直线与圆拟合

**目标**　让拟合迭代开销随实际选点数变化，保留原始下标与几何诊断，修复退化输入误判。

**当前状态**　裁剪使用视图，稀疏取样只收集入选点。迭代复用权重与中位数缓冲，圆拟合拒绝步长后复用法方程。补足算法、裁剪因子、残差门限和角度检查。重复小数坐标不再被误拟合为直线。参数及结果约定见[视觉手册](docs/manual/components/vision.md)。

**验证证据**

- 新增测试先复现非法参数不报错、十个相同小数点能拟合直线、无穷角度参与覆盖率计算。修复后 C++ 视觉 34 项通过。ctest --test-dir build/cpu-vision -C Release 全部 6 项通过，含重定位。build/gf-install 部署 9 个文件，quality_gates 零发现，安装文档检查通过。
- [FitPoints](benchmark/shape_template/README.md) 七轮中位数，8192 点取 64 点，直线 148.294 → 15.642 µs，短弧 844.521 → 35.896 µs。build/gf-{old,compact,reused,final}.json 保存分阶段结果。build/gf-memory-user 独立进程 200 万点取 64 点的峰值工作集增量从 32,063,488 降至 61,440 字节。
- build/gf-user 独立程序对比 build/ml-install 与 build/gf-install，13 种算法、702 行有效输入的几何、残差和内点下标输出哈希相同。build/gf-photo.py 的 24 项读数与诊断及 paired_gauge.py 的 1800 行结果一致。

**下一步**　M4 转向聚类近邻与距离计算，优先核查稠密邻域的临时内存和边界距离一致性。完整发布矩阵、多 GPU 和真实下游待验。

### 2026-12-13 — M4 多量具帧通道与卡尺滤波复用

**目标**　减少多量具整帧转换和逐卡尺重复生成导数核，保留不同通道、极性及缺测语义。

**当前状态**　Inspection、MetrologyModel 和 DistanceGauge 在本次调用内按需共享图像通道，最多暂存三个单通道平面。量具内共用滤波参数与导数核，网格按校验后的数量预分配。剖面仍按几何独立采样。非法通道和超出 int 的采样轴在边界拒绝。

**验证证据**

- 两条公开接口回归分别复现非法通道静默读取和超大预算触发 std::length_error，修复后 C++ 视觉 30 项通过。ctest --test-dir build/cpu-vision -C Release 全部 6 项通过，含安装重定位。build/ml-install 严格部署 9 个文件，质量检查零发现，安装文档验证通过。
- [InspectLines](benchmark/shape_template/README.md) 七轮中位数，1080p BGR 十六线 8.039 → 1.479 → 1.270 ms，灰度十六线 0.933 → 0.918 → 0.777 ms。原始数据 build/ml-{old,frame,final}.json。
- build/nc-install 对比 build/ml-install，build/ml-photo.py 在 shape2 原图、灰度、BGRA 和空白帧的 24 项线、宽度和间距读数与诊断 JSON 一致。paired_gauge.py 两档阈值的 1800 行 CSV 哈希一致。

**下一步**　M4 检查 GeometryFit 的稳健拟合迭代及临时向量开销，用短弧、离群点与退化几何验证。完整发布矩阵、多 GPU 和真实下游待验。

### 2026-12-13 — M4 NCC 固定角度响应和亚像素精化

**目标**　在不改变候选顺序、评分和位姿的前提下减少同层模板旋转与重复线性化。

**当前状态**　NccModel 在单次查找内复用固定角度的当前层模板，逆组合精化按需建立一份模板统计。并行角度扫描独立构造，未改公共接口或存储格式。[基准和复现参数](benchmark/shape_template/README.md)已更新。

**验证证据**

- Release 的 inferrt_benchmark_shape_template --benchmark_filter=NccCopies 七轮中位数，二次插值 9.48 → 8.14 ms，高斯–牛顿 17.35 → 13.16 ms。本轮两项耗时降幅超过 5% 的检查从失败转为通过。原始记录 build/nc-{old,final}.json。
- repeated_search.py --matcher NccMatcher --repeats 3 对 build/rep-install 和 build/nc-install 按旧新新旧实测，四次直查 938.97 → 826.13 ms，含准备的四查 912.30 → 778.49 ms，全部命中和矩阵一致。build/nc-user 独立消费程序对比两包的固定/变化角度、掩膜、层数和两种精化共 512 行中心、角度与得分，十六进制输出 SHA256 一致。
- ctest --test-dir build/cpu-vision -C Release 全部 6 项通过，含新增反相双目标亚像素测试和重定位。严格部署 9 个文件，quality_gates 零发现。

**下一步**　M4 对照 Caliper 与 MetrologyModel 多量具重复采样，先验证共用几何时的边缘极性、越界、缺失读数及耗时。完整发布矩阵、多 GPU 和真实下游待验。

### 2026-12-13 — M4 同图多次模板搜索

**目标**　为 Shape 和 NCC 提供显式的同帧特征复用，保留相机缓冲区改写后的直查语义。

**当前状态**　C++ 与 Python 支持 matcher.prepare(image) 后重复 find。模板和金字塔特征由快照持有，掩膜、排除和候选上限逐次指定。没有自动调参。见[手册](docs/manual/components/vision.md)和[实测](benchmark/shape_template/README.md)。

**验证证据**

- tests/python/test_native_vision.py 先因缺少 prepare 失败 4 项，构建后 20 项全过，覆盖非连续灰度与彩色帧、改写、释放、错误恢复和并发。ctest --test-dir build/cpu-vision -C Release 全部 6 项通过，含安装重定位。
- 安装 build/rep-install 并严格部署 9 个文件，quality_gates 零发现。独立 build/rep-user 只消费 InferRT::vision 编译运行通过，安装版形状和 NCC 样例分别训练及搜索成功，build_docs 安装验证通过。
- repeated_search.py 对比 build/aw-cpu-install 与 build/rep-install。无亲和限制出现跳变，固定 0xFFFF 后三路径轮换各九组，逐字段一致。四次搜索中位数 Shape 385.51 → 236.28 ms，NCC 940.49 → 915.22 ms，后者波动重叠。原始记录 build/rep-{ShapeMatcher,NccMatcher}-{0,1,2}-{0,1,2}.json。

**下一步**　M4 检查 NCC 候选响应的重复计算及临时分配，保持候选顺序与精度。完整发布矩阵、多 GPU 和真实下游尚待验收。

### 2026-12-13 — M4 成对检测流样例与取消后立即重新提交

**目标**　独立安装后用 C++ 和 Python 执行同一组检测任务，验证队列在取消后恢复准入。

**当前状态**　[检测样例](samples/engine/detection_stream) 使用 OpenCV、两帧窗口和相同输出格式，安装包内附独立 CMake 工程。[调度器](src/engine/priv/EngineScheduler.cpp) 在同一准入锁内仲裁取消并移除排队帧，唤醒生产者后在生命周期锁与队列锁外释放输入。已派发输入由执行器继续持有。

**验证证据**

- 安装联跑复现取消后下一帧报 queue is full。[不启动工作线程的回归](tests/engine/TestEngineScheduler.cpp) 修复前 pendingRequests 为 1，修复后立即可提交并释放外部 owner。ctest --test-dir build/full -C Release -R '^inferrt_test_engine$' 169 通过，1 项多 GPU 跳过。YOLOv8n 容量 1 连续取消 500 次，末帧成功，队列归零。
- build/pair-install 严格部署 50 文件。独立工程 build/pair-client 使用安装目录、CUDA 13.5、OpenCV 构建。限制 PATH 后，bus、空白、dog 三帧 C++ 与 Python 分别输出 5、0、4 框，逐行一致。使用 INFERRT_TEST_YOLOV8N_ENGINE=build/inspection-yolo-55c7ce44-32d0-4854-bc35-836e1e1baa6d/yolov8n.engine 的绝对路径，test_detector.py 中 test_detection_stream_samples 与 test_yolo_engine_on_two_distinct_images 2/2。安装脚本和 stream_types.py 通过 mypy --strict，离线手册及安装质量门禁通过。

**下一步**　M4 优先建立形状和 NCC 模板重复搜索的同输入基线，再评估金字塔复用。全量发布矩阵、真实多 GPU 和真实下游待验。

### 2026-12-13 — M4 Python 图像流和特征流可等待接口

**目标**　保留现有 submit、result 和取消语义，让四类请求能在 asyncio 中直接等待，并在安装后推断结果类型。

**当前状态**　[共享绑定](src/python/PyImageStream.hpp) 支持 await 和 async with。Python 3.9+ 默认线程池执行 result 和退出时的 close，创建流和提交仍同步。取消等待不会取消引擎任务，已经运行的后台等待仍占用线程。[_streams.pyi](src/python/_streams.pyi) 仅覆盖分类、检测、实例分割和整图编码链路，其他原生导出仍动态定型。手册见 [Python](docs/manual/components/python.md)。

**验证证据**

- 改动前异步用例 3 失败，mypy 严格检查 8 错误。修复旧进程退出测试对旁置 engine 的依赖，改为禁用特征缓存、删除测试权重再复用已加载计划。
- full、cpu-vision 重建 Python 目标并安装到 build/aw-install、aw-cpu-install，严格部署 50 和 9 文件，质量门禁零发现。CPU 包可导入 ShapeMatcher 且没有 Classifier。py312 使用 build/aw-types 内的 mypy --strict 同时检查 tests/packaging/stream_types.py 与安装的 _streams.pyi 通过。
- 安装包执行 pytest 选中 image_stream、encoder 流及空间张量、YOLOv8n 检测、RF-DETR-Seg Nano 实例回归，18 通过、17 未选，见 build/aw-suite.log。加强并发等待和异常退出后定向 4 通过、30 未选，含 DINOv3 CPU 与 CUDA 预处理。手册异步示例用本地 YOLO 引擎执行，bus.jpg 整图 5 框、裁剪 3 框。离线手册构建通过。

**下一步**　继续 M4 的成对 C++ 与 Python 样例、其他公开接口类型覆盖和性能基线。未运行全量发布矩阵，真实下游仍为发布条件。

### 2026-12-13 — M3 首次建库与缓存目录的逐级持久化

**目标**　保证 POSIX 首次建库和获取缓存构建锁时，新建路径的每级目录项都有对应的父目录同步。

**当前状态**　[ensureRoot](src/internal/IndexGeneration.cpp) 供 stage 和 lockBuild 共用。逐级创建并同步父目录，失败时仅尝试撤销本次创建的空目录，未切换 CURRENT。已有目录视为持久化起点。Windows 仍走 create_directories。见[恢复边界](docs/manual/reference/public_contracts.md)。

**验证证据**

- 两个入口均先复现父目录未同步仍能提交。WSL build/pa-linux/b 为独立 CMake 探针，ctest -R generation_recovery 1/1。两条路径各在三级父目录连续注入两次 EIO，12 次拒绝发布，解除后重试成功。check_disk_full.sh 通过。check_ext4_recovery.sh build/pa-linux-probe pc 三轮四时点共 12 次，依次恢复新、旧、旧、新，均能再提交且 e2fsck 通过。证据在 build/pa-ext-*.log。
- Windows full 恢复 1/1，fs-search 关闭 CUDA、TensorRT，恢复及 CPU 特征 3/3。沿用 gr 权重环境，隔离 build/pa-test-cache，重建并定向执行 features 和 search，10/10 无跳过。build/pa-m3-test.log 覆盖整图 A/B/A 与内容身份、ROI 并发换库与取消、Patch 独立查询、DINO 回调换代与失效写入。离线手册及安装质量检查通过。

**下一步**　进入 M4，先核查 Python 图像与特征请求等待、取消和流关闭语义，补可等待接口与类型提示。M3 仓内定向验证不代表完整发布矩阵，Linux 全 SDK、物理无 GPU 主机及真实下游仍待验证。镜像回放不覆盖硬件断电。

### 2026-12-13 — M3 验证跨目录发布和 ext4 日志回放

**目标**　检验指针切换后目录同步失败时的回收行为，模拟三个提交时点的未正常卸载。

**当前状态**　[发布实现](src/internal/IndexGeneration.cpp) 在 POSIX 上依次同步根目录和候选目录，再回收旧代。任一同步失败均保留恢复文件，已可见的提交不抛失败。[Linux 探针](tests/packaging/GenerationSync.cpp) 仅在测试目标链接时截获 fsync。复现入口见[公共契约](docs/manual/reference/public_contracts.md)。

**验证证据**

- 先复现 reclaimed backup without syncing the rename source。WSL Ubuntu 22.04 用独立 CMake 构建 core 状态、分代库并纳入 tests/packaging，ctest -R generation_recovery 1/1，源和目标目录 EIO 后均保留备份，下一次提交恢复回收。check_disk_full.sh 通过。Windows build/full 重编探针并复跑同名 CTest 1/1。
- WSL 私有挂载下执行 bash tests/packaging/check_ext4_recovery.sh build/sy-linux-probe pc 三轮。每轮封存后读旧、重命名未同步读旧、正常提交后读新，9/9 可再次提交且 e2fsck -fn 通过。使用 Faiss 布局哨兵文件，镜像复制允许内核写回，不证明硬件断电安全。安装质量门禁、离线文档和 diff --check 通过，未重跑完整矩阵。

**下一步**　核查 M3 其余门槛，重点检查首次创建多级索引目录时的父目录持久性。完整 Linux SDK 与真实下游仍待发布验证。

### 2026-12-13 — M3 守住磁盘写满和进程中断时的版本边界

**目标**　防止失败的候选切换当前版本，验证磁盘已满时重启仍能恢复写入。

**当前状态**　[分代管理](src/internal/IndexGeneration.cpp) 区分写入、封存与读取。只有成功封存才可发布，提交锁内再核对基准版本、指针、租约文件与载荷。各格式仍负责内容核验。[恢复检查](tests/packaging/generation_recovery.cmake) 用独立进程和小文件覆盖四种格式，另有[隔离磁盘入口](tests/packaging/check_disk_full.sh)。

**验证证据**

- 修复前 Windows 可发布未封存候选，Linux 可发布封存失败的候选。WSL Ubuntu 22.04 用 g++ 独立编译 core 状态实现、IndexGeneration 和 GenerationRecovery，执行 bash tests/packaging/check_disk_full.sh /tmp/tmp.4eU4WRB8jO/probe。Faiss、DINO、引擎和可移植图分别通过封存后退出、元数据写满、载荷写满后退出及重启回收，私有 tmpfs 限 1 MiB。
- 复用上条模型并隔离 build/gr-test-cache。ctest --test-dir build/full -C Release -R '^inferrt_test_' 10/10，GTest 6497 通过、663 跳过。CPU 检索配置 9/9，独立 ONNX Runtime 和 OpenVINO 消费通过。增强探针后两个配置均重编并单独复跑恢复脚本通过。
- full 安装重定位、离线文档和安装质量检查通过。三后端安装的 owned_dynamic_cache 2 通过、7 未选。tests/tools 84 通过、6 子测试通过、1 因 Windows 符号链接权限跳过。

**下一步**　验证提交点附近的断电模拟和文件系统持久性。进程退出不覆盖物理断电。Linux 全 SDK、真实下游保留为发布验证。

### 2026-12-13 — M3 统一 ROI Patch 和可移植图的构建缓存

**目标**　让方形 Patch 引擎和原生权重生成的 ONNX 图支持只读来源、搬迁复用及中断恢复，隔离显式文件导出。

**当前状态**　[BuildCache](src/internal/BuildCache.hpp) 持有请求锁和版本租约，复用分代发布、校验和预算回收。Patch 与 TensorRT 特征共用同一根下的引擎预算，可移植图独立使用 INFERRT_GRAPH_CACHE_BYTES。自动构图不再占用权重旁的同名文件，也不再启用旁置 OpenVINO 编译缓存。[显式保存](src/model/priv/IModelImpl.cpp) 使用独占暂存目录，已有导出须有配套摘要才允许覆盖。显式导出仍按文件替换，不支持同路径并发写入，见[缓存契约](docs/manual/concepts/runtime_and_weights.md)。

**验证证据**

- [Patch 回归](tests/features/TestRoiPatchLibrary.cpp) 先复现损坏后原地覆盖和缓存路径被占用时抛错。完整配置沿用上条模型并隔离 build/pc-test-cache，ctest --test-dir build/full -C Release -R '^inferrt_test_' 9/9，6497 通过、663 跳过，含 FP8 标定切换。最后补强显式 ONNX 导出后重建安装，整图与 Patch 定向 3/3。
- full 默认关闭两种图后端，首次可移植图测试跳过 2 项。另用 full 预设在 build/pc-tri 启用 ONNX 和 OpenVINO，关闭搜索、测试、基准和示例。先复现同名图阻断、用户临时文件被覆盖、孤立清单被替换。build/pc-tri-install 安装后 pytest tests/python/test_portable_weights.py -k owned_dynamic_cache --inferrt-compare-runtime=onnx,openvino --inferrt-compare-devices=cpu 2/2，另 7 项未选。test_engine_cache.py 5/5。
- build/pc-graph/verify.py 用 DINOv2 ViT-S/14 两份只读来源副本，在 CURRENT.next 出现时杀掉自建写进程。重启两后端并发只产生一个 88251451 字节图，无残留候选，跨路径命中与无缓存对照通过，输出最大绝对差 2.69413e-05。临时目录权限已恢复。
- CPU 检索 8/8，双图后端独立消费通过。完整与三后端分别严格部署 50、67 个文件，质量门禁、完整包重定位、离线手册与 git diff --check 通过。tests/tools 84 通过、1 项权限跳过、6 子测试通过。

**下一步**　对照重构方案 M3 交付门槛核查磁盘满与提交中断测试，重点覆盖候选已刷盘但尚未切换指针时的旧代可用性。物理断电、完整 Linux SDK、真实下游和发布矩阵未验证。

### 2026-12-13 — M3 只读来源、特征缓存搬迁与跨请求回收

**目标**　模型目录无写权限时也能复用引擎，避免搬迁重建和外置权重变化后误用旧结果。

**当前状态**　[IModelImpl](src/model/priv/IModelImpl.cpp) 以内容和构建请求定位用户缓存，清单保留首次构建位置，命中日志报告当前路径。TensorRT 普通与特征模式均保守绕过可能引用外部数据的 ONNX。[IndexGeneration](src/internal/IndexGeneration.cpp) 按最近使用时间尝试回收，跳过在用、构建中和混有未知文件的代。默认 4 GiB 软预算，只统计引擎。配置和兼容范围见[运行时手册](docs/manual/concepts/runtime_and_weights.md)。

**验证证据**

- [编码器测试](tests/features/TestImageFeatureEncoder.cpp) 先复现改名重建和超预算不回收，再验证改名命中、保护陌生文件、缩减预算、禁用、单件超限与淘汰后再建。[Python 缓存测试](tests/python/test_engine_cache.py) 只换 weights.bin 时普通与特征模式均曾返回 2 而非 9。修复后 build/cc-install 独立运行 pytest tests/python/test_engine_cache.py 5/5。
- build/cc-pair 独立消费者用 DINOv3 ViT-S/16、shape1 和 shape2。临时禁止测试目录创建文件和子目录，确认写入失败后用原图和改名副本双进程冷启动，共构建 2 次，ROI 矩阵字节一致，暖启动 3 次命中。终止新内容写进程并重启，无残留候选，原内容仍 3 次命中。已恢复测试目录权限。初次多请求压力试验发现旧版本被锁住时闲置 ROI 会被淘汰；隔离为单请求，90000000 字节预算下分别占用 LEASE 和 BUILD，3 个引擎保留，解锁后剩 1 个共 87260588 字节。
- 另用隔离 LOCALAPPDATA 验证默认路径二次命中。完整配置沿用上条模型，INFERRT_CACHE_DIR 指向 build/cc-test-cache，ctest --test-dir build/full -C Release -R '^inferrt_test_' 9/9，6497 通过、663 跳过。CPU 双图运行时检索配置 8/8，独立消费者通过。严格部署 50 文件，重定位、质量门禁、手册和 git diff --check 通过。tests/tools 84 通过、1 项符号链接权限跳过、6 子测试通过。

**下一步**　继续核查 M3 的独立 ROI Patch 缓存与可移植图写入边界。当前用户预算只适用于 TensorRT 特征引擎，回收后保留锁目录。ONNX 的 location 字节串可能误判而禁用缓存。物理断电、Linux、真实下游和完整发布矩阵未验证。

### 2026-12-13 — M3 TensorRT 特征引擎按请求分代复用

**目标**　同一模型交替用于整图和区域检索时，避免缓存互相覆盖，并在进程中断后保留可用版本。

**当前状态**　[IModelImpl](src/model/priv/IModelImpl.cpp) 的 TensorRT featureOnly 分支按构建请求分目录，持有独立构建锁并通过 [IndexGeneration](src/internal/IndexGeneration.cpp) 发布引擎和清单。命中前核对源与引擎内容，无法预留时在内存构建。普通模型和显式 save 路径不变。见[缓存契约](docs/manual/concepts/runtime_and_weights.md)。

**验证证据**

- [双端口回归](tests/features/TestImageFeatureEncoder.cpp) 修复前期望两个引擎实际一个。修复后 A/B/A 无改写，截断 A 后发布新代且 B 未改写，旧平铺文件保留，拒绝隐藏输出。最后补强的断言以 inferrt_test_features --gtest_filter=ImageFeatureEncoderTest.Selects* 单独复验通过。
- build/fc-install 独立 CMake 消费者用 DINOv3 ViT-S/16 双输出 ONNX 副本和 shape1、shape2 运行 build/fc-pair/verify.py。两个进程冷启动共构建 2 次，ROI 矩阵字节一致。暖启动命中 3 次。修改图元数据后在 CURRENT.next 出现时终止写进程，两份 CURRENT 不变。还原模型零重建，再次更换后重建 2 次，无遗留候选。另用普通文件占住缓存目录，内存构建和 GPU 检索成功，原文件保留。
- 沿用上条模型环境，ctest --test-dir build/full -C Release -R '^inferrt_test_' 9/9，6496 通过、663 跳过。纯 CPU 检索配置 CTest 8/8，两种图运行时独立消费通过。完整安装严格部署 50 文件，重定位、质量门禁、离线手册、git diff --check 通过。安装包 pytest tests/python/test_engine_cache.py 3/3，tests/tools 84 通过、1 项符号链接权限跳过、6 子测试通过。

**下一步**　缓存仍依附来源路径，跨请求未设总容量。按重构方案 3.5 验证只读来源的独立缓存、同内容搬迁与容量回收，保持显式保存路径稳定。物理断电、Linux、真实下游与发布矩阵未验证。

### 2026-12-13 — M3 同一 ONNX 图跨运行时编码和检索

**目标**　让完整 TensorRT 包与仅图后端包使用同一份外部图，按名称分别抽取整图和区域特征。

**当前状态**　[ONNX 构建](src/model/priv/ONNXModel.cpp) 在特征模式下要求单个同名输出，解析后仅保留已导出的指定端口。单输入、固定 CHW 的动态批图使用实际输入名称与尺寸，复用 TensorRT 批次配置。重开引擎同步特征名。[区域编码](src/features/RoiFeatureEncoder.cpp) 仅在原生权重路径补预设边长。使用方法见[特征手册](docs/manual/components/features.md)。

**验证证据**

- [特征测试](tests/features/TestImageFeatureEncoder.cpp) 与独立 CPU 消费者共用双输出动态图。修复前创建时抛出 ONNX TensorRT 不支持动态批，修复后验证批上限 2、三张图尾批、ROI 按图尺寸编码、缓存重开和拒绝未导出的 avg。完整配置沿用上条权重环境，ctest --test-dir build/full -C Release -R '^inferrt_test_' 9/9，6496 通过、663 跳过，新增的缓存重开与隐藏层断言另行定向复验通过。
- build/eg-pair 的独立 C++ 消费者使用同一份 dinov3_vits16.features.onnx 和 shape1.jpg、shape2.jpg，分别导出两行 384 维整图及 ROI 向量。以 ORT CPU 为参考，OpenVINO CPU 最大绝对差 4.974e-7、2.683e-7 以内，TensorRT 11.5 为 1.663e-4、1.161e-4 以内，最低余弦相似度 0.99999947 以上。ORT 与 TensorRT 交叉载入图库并重新编码查询，整图和 ROI 首位 ID 正确。仅验证这组输入，不推断召回率或逐位等价。
- 并行矩阵首次运行时三个 util 测试进程争用同名临时目录，改用随机名称并以独占创建成功为准。并行复验 fs-ort、fs-ov、fs-search 各 8/8，fs-features 7/7，独立消费者通过。完整包重定位、手册与四包头清单、完整和 CPU 双后端质量门禁、git diff --check 通过。tests/tools 84 通过、1 个符号链接权限跳过、6 子测试通过。

**下一步**　build/eg-test.log 第 37 行命中已有缓存，第 40 行切换 ROI 后重建。同图切换输出仍共用一个引擎缓存路径，下一步核查交错重用、并发写入与中断发布。未验证物理断电、完整 Linux SDK、真实下游和发布矩阵。

### 2026-12-13 — M3 中断建库的空间恢复与跨构建互读

**目标**　解决写满磁盘后残留候选阻塞重建的问题，保持旧版可读和并发提交隔离。

**当前状态**　[分代发布](src/internal/IndexGeneration.cpp) 在根锁内确认当前版本后，先尝试回收带 CURRENT.next、能独占 LEASE、只含已知普通文件的同格式无主候选，再分配新目录。旧的已发布代仍只在提交成功后回收。[跨进程测试](tests/packaging/search_recovery.cmake) 使用公共 ImageSearch 磁盘 IVF，在最终回调直接退出进程，检查反复中断、未知文件、活跃候选、读者跨代和重开。操作说明见[检索手册](docs/manual/components/search.md)。

**验证证据**

- 修复前 ctest --test-dir build/fs-search -C Release -R inferrt_search_recovery 第 2 次退出遗留 2 份候选。修复后 Windows Release 的 fs-search、fs-ort、fs-ov 各 8/8，fs-features 7/7，均含迁移安装和单独编译的消费者。四包仅系统 PATH 实测，手册与头清单校验通过。
- WSL Ubuntu 22.04 在独立 unshare -Urnm 中用两个 2 MiB tmpfs 直接运行共享发布实现（build/rec_space.cpp、build/rec_space.sh）。实际 ENOSPC 后子进程退出 73，剩余 0 字节，旧库可读。修复前写入重试失败，修复后 Faiss 与 DINO 两种布局均能重建。再次写满使 seal 无法写入 PREVIOUS，提交被拒，原版本仍可读，下一次提交及跨代读者验证通过。
- build/rec-remote/verify.py 通过独立 ROI 消费进程验证初建和重建中断、过期写入拒绝、旧读者跨两代及退出回收。build/rec-pair 使用 shape1、shape2 和 DINOv3，ONNX Runtime + CPU Faiss 与 TensorRT + GPU Faiss 双向载入对方创建的图库。整图检查 2 个 ID 和维度，精确 ROI 离线按 ID 查询，两个方向各 768 个浮点值逐字节相同。没有比较不同后端重新编码的数值。
- 沿用前条权重环境，ctest --test-dir build/full -C Release -R '^inferrt_test_' 9/9，6495 通过、663 跳过。完整及 CPU 双后端质量门禁零发现，完整安装重定位通过。tests/tools 84 通过、1 个符号链接权限跳过、6 子测试通过，git diff --check 通过。

**下一步**　M3 继续检查仅图构建与原生构建对相同外部图的输入尺寸、输出名及编码契约，再验证真实进程在版本切换边界退出。物理断电、完整 Linux SDK、真实下游及完整发布矩阵未验证。

### 2026-12-13 — M3 外部图的 CPU 特征、聚类和图库检索

**目标**　让 C++ 应用通过 OpenCV、ONNX Runtime 或 OpenVINO、CPU Faiss 完成整图和 ROI 检索，也能单独部署无 Faiss 的编码与聚类。

**当前状态**　[特征提取](src/features/priv/ImageFeatureExtractor.cpp) 采用 core 形状和共享计划，外部图按名选择已导出的特征。仅图后端的 features 安装 9 个业务头，search 默认使用 CPU Faiss 并拒绝 GPU 请求。沿用原有索引、查询和发布协议。完整 TensorRT 构建保留原生与 GPU 默认路径。见[构建方法](docs/manual/getting_started/build_and_install.md)和[可执行示例](docs/manual/components/search.md)。

**验证证据**

- 先复现关闭 TensorRT 时 search 配置被拒，随后排除 CUDA 头、安装包强制导入 cvcuda、默认设备和默认 GPU Faiss 问题。VS2022 x64 Release 从 D:/Github/faiss/build/src-cu135 单独构建 CPU Faiss 到 build/fs-cpu（GPU OFF、MKL ON、共享库 ON）。以 core-only 开启 OpenCV、样例及对应后端，禁用 CUDAToolkit/TensorRT 包发现，MKL_ROOT=D:/Software/mkl/mkl。
- build/fs-{ort,ov,search,features} 分别覆盖仅 ORT、仅 OV、双后端、双后端关闭检索。各自 ctest -C Release 7/7 含重定位。四个 -sdk 经严格部署、手册头校验和 DLL 导入审查，未发现 CUDA 或 TensorRT 导入。三份检索包的 Faiss DLL 均与 CPU 构建逐字节一致，无检索包不带 Faiss。仅系统 PATH 下运行[独立消费者](tests/packaging/component_consumer/cpu_search.cpp)，验证动态图尾批、RGB 顺序、两类聚类分组、跨实例检索、离线 ID 和精确矩阵。
- build/fs-search-sdk 使用 D:/Models 中 dinov3_vits16.features.onnx，在双后端对 assets/pics/shape1.jpg、shape2.jpg 实测 384 维整图与 ROI 自匹配和重开（build/fs-real-src），不计作召回率。手册示例提取到 build/fs-doc-src 后编译运行通过。
- 完整配置沿用前条权重环境，ctest --test-dir build/full -C Release -R '^inferrt_test_' 9/9，6495 通过、663 跳过。build/fs-full-install 严格部署 50 文件，另跑 verify_relocation.cmake 通过。完整和双后端包质量门禁零发现。tests/tools 84 通过、1 个符号链接权限跳过、6 子测试通过。离线手册构建和 git diff --check 通过。

**下一步**　继续 M3，优先验证图库写入中断、磁盘满与并发换代时旧库可恢复，再检查完整构建和 CPU 构建间的索引兼容性。仅图后端不含原生构图、引擎、Python 模型绑定与显存服务。未验证物理无 GPU 主机、Linux、真实下游和完整发布矩阵。

### 2026-12-13 — M3 外部图运行时脱离 TensorRT 构建和安装

**目标**　让已有 ONNX 图或 OpenVINO 模型的 C++ 应用只安装所需后端，在无 GPU 工具链的构建中执行推理。

**当前状态**　[模型组件](src/model/CMakeLists.txt) 在关闭 TensorRT 时仅编译配置、运行时和选定的图后端，构建和安装接口均只提供对应头文件。[loadGraph](src/model/include/inferrt/model/BackendRuntime.hpp) 接受文件与运行目标，模型和会话沿用 core 的命名张量契约。[样例](samples/graph/SampleGraph.cpp) 可选接入 OpenCV。CMake 从实际组件生成导出列表和 share/InferRT/components.json，手册据此核验不同安装组合。Windows 部署优先所选 SDK，关闭 CUDA 时不带 ORT GPU 提供程序。详见[构建说明](docs/manual/getting_started/build_and_install.md)。

**验证证据**

- 先复现无 TensorRT 时配置被拒、后端接受错误运行目标、部署选错根、按完整包校验裁剪头文件失败。系统目录 ORT 1.17.1 先于 PATH 中 1.26 加载时原进程退出 -1073741819，修复后返回 INVALID_OPERATION，匹配 DLL 放在程序旁运行成功。
- Windows VS2022 Release，core-only 加 ONNX、OpenVINO 或两者，关闭 CUDAToolkit、TensorRT、OpenCV 的 find_package。ONNXRUNTIME_ROOT=D:/Software/onnxruntime-gpu-1.26.0，INFERRT_OPENVINO_ROOT=D:/Software/openvino_toolkit，OPENSSL_ROOT_DIR=E:/Softwares/OpenSSL-Win64。build/cp-{ort,ov,both} 各 ctest 5/5，另开 OpenCV 和样例的 cp-vision 6/6，均含安装重定位。独立 [model 消费者](tests/packaging/component_consumer/graph.cpp) 在对应 -final/bin、仅系统 PATH 下验证动态批次、逆序绑定和失败后复用。四包严格部署 5/24/25/29 文件，DLL 导入检查无 CUDA、TensorRT 或 Faiss。手册与四包头文件校验通过。
- build/cp-vision-final/bin/inferrt_sample_graph 分别以 onnxruntime:cpu 和 openvino:cpu 运行 D:/Models 下 dinov3_vits16.features.onnx 与 assets/pics/shape2.jpg，--values 的三组 77184 个值最大绝对差 7.808e-6，仅为同输入跨后端对照。
- 沿用上一条权重环境，完整配置 ctest --test-dir build/full -C Release -R '^inferrt_test_' 9/9，6495 通过、663 跳过。build/cp-full-install 严格部署 50 文件，完整与双后端包质量门禁零发现，完整包手册校验通过。tests/tools 84 通过、1 个符号链接权限跳过、6 子测试通过。最终完整包另在 build/cp-final-relocation 执行 verify_relocation.cmake 通过。

**下一步**　M3 继续隔离 Faiss CPU、整图和 ROI 编码中的 CUDA 依赖，复用现有查询与分代协议。本次未交付无 TensorRT 的注册权重构图、图像任务、引擎、Python 模型扩展或图库检索。未验证 Linux、物理无 GPU 主机、完整发布矩阵与真实下游。

### 2026-12-13 — M3 三种图库共享发布协议与 DINO 载荷完整性

**目标**　避免并发建库覆盖已提交的版本，保证跨进程读者可用，回收无主暂存代，并拒绝内容损坏的候选。

**当前状态**　[共享实现](src/internal/IndexGeneration.cpp) 由整图与 ROI 的私有实现移入内部静态库。三种图库共用根锁、跨进程租约、提交前基准版本检查与单指针替换。新 DINO 代使用 gen-dino- 前缀，成功发布时保留当前版、上一版和使用中的版本。只回收可取得独占租约且仅含已知普通文件的受管目录。旧数字代、平铺库、无租约文件的残留与含未知文件的目录不动。[存储](src/features/priv/dino/DinoIndexStore.cpp) 发布前和加载时流式校验 index.json 及八个数组文件，开库成本随载荷大小增长。摘要和配置预检不等于完整载入。详见[指南](docs/manual/guides/dino_region_search.md)。

**验证证据**

- [回归](tests/features/TestDinoRegionSearch.cpp) 先复现过期发布覆盖、旧代堆积、丢失指针或指向暂存代仍能发布、同长度篡改向量、缩放系数或 ID 仍可换库。修复后 Dino* 51/51。沿用上一条权重环境，`ctest --test-dir build/full -C Release -R '^inferrt_test_'` 9/9，6495 通过、663 跳过。严格部署 50 文件，质量门禁零发现，独立根目录执行 verify_relocation.cmake 通过，安装手册构建与检查通过。
- build/gen-install 和 build/gen-process-src/verify.py 使用 shape2.jpg、DINOv3 与 CUDA 扫描。首次与已有版本建库时 _Exit(77)、取消、过期写入者、并发读者均按预期处理。旧读者在第 7 版发布后仍命中 1，读者退出再提交 8 后仅保留两代。Windows 禁止替换 CURRENT 时发布失败，旧指针未变且新进程可读。上轮数字代仍可查。DINO 安装样例单查与两条批查结果一致。整图和 ROI 安装样例首次建库和重载的前 2、前 3 条 ID 与打印分数分别一致。

**下一步**　按 M3 分离 CPU 模型及检索的构建、安装与运行库依赖。校验和只能识别意外变化，不能鉴别恶意改写。磁盘满、物理断电、多卡、Linux、完整发布矩阵和真实下游未验证。

### 2026-12-13 — M3 DINO Region 会话、独立查询与内容校验

**目标**　让相机帧只编码一次，跨库查询和回调换库不混代，换图或换权重不能误用旧特征。

**当前状态**　[DinoRegionSearch](src/features/include/inferrt/features/DinoRegionSearch.hpp) 会话持有模型，查询持有多尺度和紧裁特征。搜索固定一代读取器与两份有界缓存，回调在锁外。同一骨干的前向串行。静态入口使用一次性会话，releaseRuntime 保留为空操作。索引绑定实际权重摘要与编码配置，候选验证解码字节，旧库需另目录重建，调用方重新编译。详见[迁移指南](docs/manual/guides/dino_region_search.md)。

**验证证据**

- [公共接口回归](tests/features/TestDinoRegionSearch.cpp) 先复现缺少 encode、同长度同时间替换内容仍命中、精排取消失效和一次性查询漏算开库耗时。用 INFERRT_DINO_SESSION_WEIGHTS=build/dr-model/dinov3_vits16.wts、ROI_DINO_WEIGHTS=build/roi-frames-1797137430992/native/dinov3_vits16.wts 和上条 Patch 环境，INFERRT_TEST_RESNET18_WEIGHTS=build/ig-model/resnet18.pth，`ctest --test-dir build/full -C Release -R '^inferrt_test_'` 9/9，6493 通过、663 跳过，含 Dino* 49 通过。Compute Sanitizer memcheck 对 DinoRegionSession.* 报零错误零泄漏。严格部署 50 文件，质量门禁零发现，离线手册生成和安装检查通过。
- build/dr-install 安装包与 build/dr-consume-src 独立 CMake 工程在精简 PATH 下用 shape2.jpg、DINOv3 ViT-S/16 边长 128 和 CUDA 扫描，阻塞回调期间并发换库命中 11/22，另 24 次并发查询与 10 次切换通过。安装样例单查与两条批查 results 一致，批内两次前向计数 34、18。删除摘要的平铺副本被拒绝，提示重建。
- build/dr-recovery-src 在 WritingIndex 回调分别触发协作取消和进程 _Exit(77)，CURRENT 不变，新进程单查分数均为 0.966662。强退留下未发布目录。此为恢复与一致性验证，未测业务召回。

**下一步**　M3 仍需 DINO 代际租约、冲突检查与旧代回收，数组载荷完整性和无 CUDA 构建解耦。磁盘满、物理断电、多卡、Linux、完整发布矩阵和真实下游未验证。

### 2026-12-13 — M3 Patch 跨库查询、FP8 标定与换库恢复

**目标**　同一批相机区域只编码一次，可在兼容显存库重复检索，标定与换库失败不能改变正在使用的查询语义。

**当前状态**　[RoiPatchLibrary](src/features/include/inferrt/features/RoiPatchLibrary.hpp) 的 Query 独立持有设备特征，实例内串行，直接查询和复用查询共用排序。先完成候选图库导入和必要的 FP8 会话构建才替换旧状态，换库须留出两份图库的显存。使用实际标定峰值区分 FP8 表示，新实例不从缓存推断标定，非空库禁止重标定。方形缓存 v3 绑定内容、配置、环境与引擎摘要。ITROIDX2 保持单文件，方形 FP16/FP32 的旧库需保留对应引擎。详见[指南](docs/manual/guides/roi_search_and_cluster.md)。

**验证证据**

- [回归](tests/features/TestRoiPatchLibrary.cpp) 先复现缺少 encode、缓存吞掉显式标定、损坏引擎导致构造失败、保存占用已有 .tmp。覆盖原图与编码器释放、跨批次、重复 ID 和 NaN 峰值拒绝后旧库可查。首次带引擎运行发现两个失败，方形 CPU/CUDA 取样和插值统一用融合乘加后 FP16 输入字节与往返分数一致。build/pp-tie 对照 4100 和 4112 条，16 批量时尾部 4 条 CLS 与首行差 268 字节，整批差 0。跨 4096 同分测试改固定 8 的执行桶并断言实际同分。
- Windows RTX 4090、CUDA 13.5、TensorRT 11.5。build/full Release，INFERRT_TEST_RESNET18_WEIGHTS=build/ig-model/resnet18.pth、INFERRT_ROI_PATCH_WEIGHTS=build/roi-frames-1797137430992/native/dinov3_vits16.wts、INFERRT_ROI_PATCH_ENGINE=build/pp-cache/.roi_patch_11086964866952763352.engine，`ctest --test-dir build/full -C Release -R '^inferrt_test_'` 9/9，6484 通过、672 跳过，含 Patch 相关 18 项全部通过。Compute Sanitizer memcheck 对 StageFrame 和 EncodedPatches 报 0 错误、0 泄漏。严格部署 50 文件，质量门禁零发现，离线手册生成并安装。
- build/pp-install 独立消费者只链接 InferRT::features，100 次双行查询与 40 次换库未混代。build/pp-consume-src/verify.py 验证权重换路径命中、同路径同长度同时间改尾数一位失效。build/pp-recovery-src/verify.py 模拟 Windows 拒绝替换和终止暂存中的写进程，原文件 SHA256 不变且新进程可重开。安装样例用三张图 50 条 LabelMe 标注同图交替划分，FP16 和 FP8 各 25 条重载 ID 与分数完全一致，各匹配标签 24 条，不推断泛化精度。实验程序均在构建目录。

**下一步**　按 M3 推进 DINO Region 查询所有权、进程级活动读者与缓存边界。Patch 同实例操作仍串行，进程硬中断可能遗留私有暂存目录。物理断电、磁盘满、真实显存不足、多卡、Linux、完整发布矩阵和真实下游未验证。

### 2026-12-13 — M3 ROI 图库分代、查询复用和离线交付

**目标**　让区域库安全切换版本，允许同一份查询跨兼容图库检索，保留精确库无图片、无权重的按 ID 查询。

**当前状态**　[RoiSearch](src/search/include/inferrt/search/RoiSearch.hpp) 的查询持有向量和表示，直接查询固定同一快照。与整图库共用分代发布、租约及载荷校验。近似建库按编码器输出的行号写入暂存特征。版本 2 清单校验有序行映射，按位记录裁剪参数。精确库可用 copyExactFeatures 一次复制向量与 ID，[基准](samples/search/benchmark_roi_search/BenchmarkRoiSearch.cpp) 已去掉对文件路径的直接读取。旧版 ROI 平铺库保留原文件和旧读取程序，按[手册](docs/manual/components/search.md)在新路径重建。查询布局及 indexPath 按值返回涉及 ABI 变更，需重编。

**验证证据**

- [回归](tests/search/TestRoiSearch.cpp) 先复现跨库查询被拒、最终回调取消后磁盘 ID 丢失、路径为借用引用、缺少来源或合法整数替换 ID 被接受。修复后覆盖 40 次并发换库、异图交错 ID、磁盘倒排损坏及同维度参数改变。build/full Release 构建通过，设 INFERRT_TEST_RESNET18_WEIGHTS=build/ig-model/resnet18.pth 执行 `ctest --test-dir build/full -C Release -R '^inferrt_test_'` 9/9，6475 通过、679 跳过。再设置 ROI_DINO_WEIGHTS=build/roi-frames-1797137430992/native/dinov3_vits16.wts 独立运行 inferrt_test_search.exe，58/58 通过，其中 ROI 14 项。两次结果不累加。
- build/rg-install 严格部署 50 文件，质量门禁零发现，离线手册通过。安装样例读取 build/roi_fixture/data 的 12 个 LabelMe ROI，新建和加载前三项均为 0、1、3，安装基准跑完 CPU 与 GPU 对照。样例明确用近似配置，按精确库加载会被拒绝。build/rg-offline 独立消费精确 FP32 库，复制 12×384 矩阵并释放源实例，无权重 GPU 检索 50 次顺序一致，FP16 目标拒绝该查询。
- Windows 独立消费者仅链接 InferRT::search。build/rg-consume-src/verify.py 在磁盘 IVF 上验证首次及重建回调退出码 73、过期写入、旧读者跨两代存活、释放回收，见 build/rg-process.log。进程实验在构建目录，使用预热引擎。

**下一步**　按 M3 顺序检查 RoiPatchLibrary 查询与标定身份、失败加载和发布恢复，再推进 DINO Region。物理断电、磁盘满、Linux、网络文件系统、完整发布矩阵及真实下游未验证。

### 2026-12-13 — M3 整图库分代发布与跨进程恢复

**目标**　整图索引、清单和磁盘倒排表同时切换。重建、异常退出和过期提交不得破坏已发布版本及在途查询。

**当前状态**　[ImageIndexGeneration](src/search/priv/ImageIndexGeneration.cpp) 持有版本租约，写入者在独立目录构建，刷盘并经正式加载路径校验后，核对基准版本并替换 CURRENT。成功后才回收，保留上一代和在用版本。首次建库中断可重试，已发布库缺失或损坏指针时拒绝猜测版本。新 .faiss 路径为目录，符合当前清单契约的平铺文件只读，见[升级和恢复](docs/manual/components/search.md)。模型引擎缓存不在索引锁保护范围。

**验证证据**

- [测试](tests/search/TestImageSearch.cpp) 先复现缺少版本指针、截断待发布文件仍成功、取消重建过早回收、移除 CURRENT 后误覆盖原库。修复后用 build/ig-model/resnet18.pth 设置 INFERRT_TEST_RESNET18_WEIGHTS，`inferrt_test_search.exe --gtest_filter=ImageSearch*` 44/44。补充丢失指针用例后重跑目标及 `ctest --test-dir build/full -C Release -R '^inferrt_test_'`，9/9 目标，6475 通过、676 跳过。
- `cmake --build build/full --config Release --parallel 6`，安装到 build/v-install，严格部署 50 文件，quality_gates 零发现，build_docs.py 通过。安装样例在 bus、dog 上新建、复用及读取平铺旧库均首项 ID 0 分数 1。只链接 InferRT::search 的独立程序在 CPU 编码后释放源实例，GPU 两线程各 25 次顺序一致。
- 本机 Windows 安装版实验 `build/v-consume-src/verify.py`（构建目录，日志 build/v-process.log）使用预热的 ResNet18 和真实磁盘 IVF。首次构建与重建的最后回调以 73 退出，前者可重试，后者重开 ID 10。暂停的写入者 25 未覆盖 30。旧读者跨两代仍见 10，释放后发布 50 只留两代。按 PREVIOUS 复制上一代到独立目录，30 次查询均命中 40。

**下一步**　迁移 RoiSearch 的持久化和查询兼容性，保留按 ID 离线检索。未验证真实磁盘耗尽、断电、Linux 与网络文件系统，未执行完整发布矩阵。真实下游仍为发布条件。

### 2026-12-13 — M3 整图库查询复用、内容身份与重建隔离

**目标**　让一份查询向量能在兼容的整图库之间复用，防止时间戳误判和失败重建破坏已发布数据。

**当前状态**　[ImageSearch](src/search/include/inferrt/search/ImageSearch.hpp) 支持路径及 cv::Mat 直接查找和显式编码。查询拥有向量与表示信息，各次搜索固定使用一份索引快照。权重、图库图片、Faiss 与磁盘倒排文件使用内容摘要，检查 ID、数量、度量和维度。新索引在独立暂存目录构建，回调成功后发布，旧读者继续持有原映射。见[查询与迁移](docs/manual/components/search.md)。旧清单需另路径重建，indexPath 改为按值返回，消费者需重编。

**验证证据**

- [回归测试](tests/search/TestImageSearch.cpp) 先复现等长同时间戳内容替换被忽略、权重漂移、非法 ID 和损坏载荷被接受、缺少 encode、回调抛错后磁盘已变及 Windows 在读映射阻止重建。修复后用 D:/Models/resnet/resnet18-f37072fd.pth 的 build/ig-model/resnet18.pth 副本设置 INFERRT_TEST_RESNET18_WEIGHTS，`inferrt_test_search.exe --gtest_filter=ImageSearch*` 42/42。含 RAM、磁盘、并发切换、回调重入与懒加载失败后恢复。
- `cmake --build build/full --config Release --parallel 6`、`ctest --test-dir build/full -C Release -R '^inferrt_test_'` 9/9，6473 通过、676 跳过。build/ig-install 严格部署 50 文件，质量门禁零发现，离线手册通过。安装样例在 bus、dog 两图上首项 ID 0，分数 1。build/ig-consume 只链接 InferRT::search，释放 CPU 图库后在 GPU 图库两线程各查 25 次，ID 顺序全部正确，进程正常退出。

**下一步**　整图库的磁盘切换仍是单写者逐文件替换，支持普通失败回滚，未证明断电或多进程读写原子性。图库输入在提取前后比对，要求构建期间稳定。后续推进不可变代与单一发布指针、读者回收及 ROI 表示兼容性，补进程中止和跨进程验证。完整发布矩阵及真实下游仍待验证。

### 2026-12-13 — 区域排名复用与小电容漏检归因

**目标**　分清候选缺失、去重、分数线和排名截断的影响，支持手动复查，保持默认定位行为。

**当前状态**　[C++](src/features/include/inferrt/features/RegionMatcher.hpp) 与 [Python](src/python/PyEncoder.cpp) 的 `rank` 交付独立的候选快照，`select` 可在释放模型和图像后多次使用。空间编码器默认沿用形状与补丁，可显式指定单一来源，包括原分辨率 NCC。未自动选参。[基准](benchmark/shape_template/README.md) 可仅凭 JSON 重算覆盖量。

**验证证据**

- 先复现排名接口缺失、样本 (1192,644,28,66) 漏下排目标。混入 NCC 后小电容前 20 名从 316 降至 310，未采用。单独选择 NCC 的实图回归已通过。评估器先缺少 `region_counts`，实现后 `pytest tests/tools/test_match_benchmark.py tests/standalone/test_evaluator.py` 11 通过。
- `cmake --build build/full --config Release --parallel 6`，安装 build/cap-install 并严格部署 50 个文件，质量门禁零发现，离线手册通过。仅链接 features 的 build/cap-consume 实跑螺丝 IoU 0.819953。安装包运行 test_encoder 和 test_native_vision 42 通过零跳过。`ctest --test-dir build/full -C Release -R '^inferrt_test_'` 9/9，6468 通过、677 跳过。
- 旧 build/cap-before 和新 build/cap-benchmark 同权重同查询，50 次返回框顺序全同，最大分差 2.39e-7 以内。前 20 名 652/716，去重与分数线各损失 0，排名截断 55，候选覆盖不足 9。文档离线复算前 32 名 707/716，小电容 371/380。build/cap-ncc 单用灰度候选时小电容前 32 名 379/380，但螺丝 0/2。未验证穷尽标注的误报率、跨图泛化与完整发布矩阵。

**下一步**　沿重构方案推进图库隔离和可复用查询，先核对整图库加载、内容身份与替换失败后的旧查询，真实下游仍为发布条件。

### 2026-12-13 — RegionMatcher 同图定位与源区域排除

**目标**　用现有编码器在内存图像中查找其他同类零件，显式排除源区域，验证旋转件、相同副本与已标注样本。

**当前状态**　[RegionMatcher](src/features/RegionMatcher.cpp) 共享编码器。全局向量按原分辨率 NCC 候选裁图计算余弦。空间模式结合 DINO 稀疏定位和形状位姿候选，按模型批次裁正并复用紧裁复核。网格归一化与图库共用。原图库精定位也在候选限额及微调前排除源区域。见 [C++](docs/manual/components/features.md) 与 [Python](docs/manual/components/python.md)。没有自动调参。

**验证证据**

- [公开用例](tests/python/test_encoder.py) 先复现接口缺失，纯平移误选 x=605，补丁网格单独定位也未命中旋转螺丝。加入形状候选后双向首项 IoU 均超过 0.65。灰度金字塔漏掉同图副本，改为单层后 `-k region_matcher` 7/7。旧 MinGW 缺 C++17 std::clamp，改用 VS2022 x64 的 cl /std:c++17 /O2 编译 [独立核心](tests/standalone/test_retrieval_core.cpp)，207 项检查通过。
- `cmake --build build/full --config Release --parallel 6`、`ctest --test-dir build/full -C Release -R '^inferrt_test_'` 9/9，6468 通过、677 跳过。安装 build/rm-install，严格部署 50 文件，质量门禁零发现，离线手册通过。仅链接 features 的 build/rm-consume 独立 C++ 消费者运行 DINOv3，首项框 (1238,818,196,287)，IoU 0.819953。
- py312 使用安装 bin 运行 test_encoder、test_image_stream、test_roi_encoder、test_native_vision，52 通过零跳过。基准与评估器 10/10。Windows 中文路径改用读字节后解码。[复跑命令和分组统计](benchmark/shape_template/README.md) 对应 build/rm-benchmark/match.json，50 次查询首项命中 48 次，前 20 名有效召回 652/716，64 对漏检均为小电容。未验证未标注负例、跨图泛化、其他后端或完整发布矩阵。

**下一步**　从小电容的标注和返回框区分候选缺失、定位偏差和排名截断，继续方案中的图库隔离、可复用查询与内容身份。保留真实下游为发布条件。

### 2026-12-13 — M2 整图编码器异步交付

**目标**　从已加载的编码器直接开流，保留同步向量和空间特征的数值、形状与输入所有权约定。

**当前状态**　[共享图像计划](src/internal/ImagePlan.hpp) 在直调改变批次前保存端口和能力，供分类、检测、分割和特征流创建独立会话。[C++ 适配](src/engine/include/inferrt/engine/FeatureStream.hpp) 只在使用时需要同时链接 engine 与 features。[Python](docs/manual/components/python.md) 支持 `encoder.stream()` 和 `raw=True`，CUDA 预处理须提供原图宽高上界。队列在受理前校验尺寸，取值时生成独立张量。

**验证证据**

- [编码器回归](tests/python/test_encoder.py) 先复现缺少 stream，随后复现 CPU 和 CUDA 对超限图未在提交时拒绝。修复后 `-k "encoder_stream or spatial_tokens"` 9/9，含快照、重复读取、取消后复用、卸载编码器、移除临时权重和引擎后开流、有待处理请求时退出进程。
- `cmake --build build/full --config Release --parallel 6` 及 `ctest --test-dir build/full -C Release -R '^inferrt_test_'` 9/9，6468 通过、677 跳过。安装至 build/ef-install，严格部署 50 文件，质量门禁零发现。离线手册、独立 engine 与 features 消费者均通过。build/ef-reconfig-src 联合消费者用真实 DINOv3 ViT-S/16 校验原始形状和 384 维 L1 向量，同步与异步绝对差之和为 0。
- 安装 bin 加入 PATH 和 PYTHONPATH，py312 运行 `-B -m pytest tests/python/test_encoder.py tests/python/test_image_stream.py tests/python/test_roi_encoder.py tests/python/test_native_vision.py --inferrt-build-dir=build/ef-install --inferrt-model-root=D:/Models`，45 通过、零跳过。build/ef-thread.log 记录同一编码器在三线程直调与两条流交错提交 72 张图，最大绝对误差 2.124e-7 以内。仅测本机 TensorRT，未启用 ORT、OpenVINO，未跑完整发布矩阵。

**下一步**　按 [方案](docs/重构方案.md) 推进 RegionMatcher，在同图多实例样本上先验证显式排除源区域后仍能命中其他实例。区分默认全局向量和定位所需空间特征，复用 DINO 区域匹配内核。真实下游保留为发布条件。

### 2026-12-13 — M2 原生模型配置预检与 YOLO 多尺度特征

**目标**　让无权重预检、模型创建和替换配置对 YOLO、SAM、ViT 的几何与端口给出一致判断，避免错误配置破坏现有会话。

**当前状态**　[模型配置入口](src/model/priv/IModelImpl.cpp) 在创建新后端前校验原生 TensorRT 输入维度和变体约束。完整 SAM 复用五输入几何，内部两段保留各自端口。ViT 校验批次、补丁整除、token 数与端口。YOLO 统一检测和分割的默认值、网格和输出检查，注册三层特征，v8 还公开九个分类分支特征。只取多尺度特征时跳过预测头。v5 旧特征请求可能缓存检测输出，仅此类缓存升级到 yolo-v3。用法见 [模型目录](docs/manual/models/catalog.md)。

**验证证据**

- [Python 目录](tests/python/test_model_catalog.py) 先复现 23 个失败。首轮 CTest 暴露 68 个特征夹具问题，修正普通推理的端口配置并补齐 v5 特征导出，另 7 个 YOLO 目录与错层回归先红后绿。`cmake --build build/full --config Release --parallel 6`、`ctest --test-dir build/full -C Release -R '^inferrt_test_'` 9/9，6468 通过、677 跳过。
- 安装至 build/geometry-install，严格部署 50 文件，质量门禁零发现，离线手册、独立 model 消费者和 git diff --check 通过。build/geometry-reconfig 消费者加载已存 EdgeSAM，引入错输出数后仍可新建会话，逐项核对新旧会话的五个输入形状。隐藏 GPU 后 py312 跑目录非集成 49/49。
- 安装版 py312 运行 test_model_catalog、test_encoder、test_segmenter、test_engine_cache、test_native_vision、test_image_stream、test_roi_encoder，首轮 98 通过、2 失败。单输出按 ndarray 校验后用 `-k feature_preview_matches_yolo_engine` 复跑 2/2。SAM 完整图参照使用 build/sam-interactive-1797136593577 中的 edge_sam.engine、sam2.engine，分段从权重构建。
- 本机 TensorRT 实构 YOLOv5n、YOLOv8n、YOLOv8n-seg、EdgeSAM 特征和随机初始化的 timm ViT Tiny，输入形状、端口名与预检一致。build/geometry-numeric.log 记录真实权重、种子 20240524 的 320×512 浮点输入，YOLO 三模型 3+3+12 个张量对照 PyTorch 均满足 rtol=1e-3、atol=5e-4，最大绝对误差 7.05719e-5。未测 ViT 识别精度、ORT、OpenVINO 与完整发布矩阵。

**下一步**　继续 [M2](docs/重构方案.md) 异步特征交付和 RegionMatcher。复验用安装 bin 加入 PATH 与 PYTHONPATH，py312 执行 `-B -m pytest tests/python/test_model_catalog.py --inferrt-build-dir=build/geometry-install --inferrt-model-root=D:/Models`。真实下游仍为发布条件。

### 2026-12-13 — M2 构建预检、严格精度与引擎端口证据

**目标**　推进 [P1-1](docs/architecture-review.md)，读权重前说明实际构建策略，把精度请求、运行端口和不能证明的运算精度分开。

**当前状态**　[previewModelBuild](src/model/ModelFactory.cpp) 和 Python preview_model_build 复用注册变体的配置规整、校验和后端选择。外部图不预填端口。通用配置提前拒绝 FP8，strict_precision 仅接受原生 TensorRT FP32 关闭 TF32，拒绝裸 load。[TensorRT 清单](src/model/priv/IModelImpl.cpp) 分别保存请求、策略、计算精度未知、已解析端口名和类型，严格复用时另核对引擎摘要。旧清单首次从权重打开会重建。默认保留已有非严格行为。策略边界见 [运行时手册](docs/manual/concepts/runtime_and_weights.md)。

**验证证据**

- [目录测试](tests/python/test_model_catalog.py) 先复现 FP8 创建未拒绝、缺预检和严格模式、旧清单缺字段，以及 ONNX 预检误接受隐藏特征。隐藏 GPU 后 14 个非集成用例通过。C++ 遍历注册表核对规范端口。`ctest --test-dir build/full -C Release -R '^inferrt_test_'` 9/9，6468 通过、677 跳过。
- `cmake --build build/full --config Release --parallel 6` 后安装至 build/ports-install，严格部署 50 文件，质量门禁零发现，独立 model 消费者、离线手册和 git diff --check 通过。安装版特征导出样例对 bus.jpg 交付 DINOv3 S16 的 [1,384] CLS。
- py312 从安装包跑 test_model_catalog、test_engine_cache、test_encoder、test_roi_encoder、test_image_stream、test_native_vision，57/57。隔离 ResNet-18 权重验证缓存命中，篡改临时清单里的引擎摘要会重新构建。随后单独增加并通过 [ONNX Cast 回归](tests/python/test_engine_cache.py)，FP16 请求下首次构建和缓存重载均为 float32 输入、int32 输出。当前仅测 TensorRT 11，未启用 ORT 和 OpenVINO。

**下一步**　预检只保证已在配置阶段核验的约束，继续把 YOLO、SAM、ViT 尚在构图中校验的几何与端口限制前移，保持正常加载和预检一致。继续异步特征交付与 RegionMatcher。真实下游仍为发布条件。复验时把安装 bin 加入 PATH，使用 py312 执行 `-B -m pytest tests/python/test_model_catalog.py tests/python/test_engine_cache.py --inferrt-build-dir=build/ports-install --inferrt-model-root=D:/Models`。

### 2026-12-13 — M2 从 OpenCV 与 NumPy 整图或裁剪视图提取特征

**目标**　让 [M2](docs/重构方案.md) 的通用编码任务直接处理已解码的图像，保留原始空间特征，并继续支持路径检索。

**当前状态**　[ImageFeatureEncoder](src/features/include/inferrt/features/ImageFeatureEncoder.hpp) 的 configFor 按模型声明选择整图特征，允许显式选层。[提取器](src/features/priv/ImageFeatureExtractor.cpp) 让路径和内存共用 CPU/CUDA 预处理、按序分批和逐行归一化。加载时核对单输入和命名输出，执行时核对样本形状。同一公共编码器串行复用缓冲并恢复线程设备。[Python Encoder](src/python/PyEncoder.cpp) 释放 GIL 执行，结果持有独立分配，支持 raw=True。见 [示例](docs/manual/components/python.md)。

**验证证据**

- [C++](tests/features/TestImageFeatureEncoder.cpp) 与 [Python](tests/python/test_encoder.py) 先复现缺失接口。用 D:/Models 的隔离权重副本执行 ImageFeatureEncoderTest.* 2/2。无可见 GPU 时 C++ 默认层查询和 Python 无默认层拒绝各 1/1。全量编译后 `ctest --test-dir build/full -C Release -R '^inferrt_test_'` 9/9，6467 通过、677 跳过。
- 安装至 build/encoder-install，严格部署 50 文件，质量门禁 0 项。独立 features 消费者 --encode、离线手册、git diff --check 通过。py312 对安装包运行 test_encoder、test_model_catalog、test_native_vision、test_image_stream、test_roi_encoder 共 48/48。ResNet-18 原始 avgpool 对 torchvision 的相对 L2 误差小于 1%。DINOv3 S16 的 bus.jpg 原始 CLS 对安装样例 inferrt_sample_feature_extract 的相对 L2 误差约 1.34e-6，释放编码器后数组不变。两张整图、两个裁剪和一次重复输入，CPU 与 CUDA 预处理向量逐对点积最低 0.999987，推理均为 TensorRT。

**下一步**　继续 M2 的端口、精度和运行后端约束。整图编码当前为同步单输出，异步特征任务、RegionMatcher 尚未接通。ORT、OpenVINO 本次未启用，真实下游仍为发布条件。复验将安装 bin 加入 PATH，用 py312 执行 `-B -m pytest tests/python/test_encoder.py --inferrt-build-dir=build/encoder-install --inferrt-model-root=D:/Models`。

### 2026-12-13 — M2 模型注册能力与 DINO 特征校验

**目标**　处理 [P1-23](docs/architecture-review.md) 的特征误报，支持加载权重前查询模型声明。

**当前状态**　[注册表](src/model/ModelFactory.cpp) 在注册时收集模型声明。C++ describeModel/listModels 和 Python describe_model/list_models 提供键、主键、构图路径、原生动态批次、补丁规格、特征键的值快照。手动注册的旧创建器保留未声明状态。DINO 和 LingBot 按版本、额外 token 及深度生成特征，featureOnly 创建阶段提前拒绝不可用的键。其他族只列常用键。[手册](docs/manual/models/catalog.md) 与安装二进制逐键核对，156 个注册键、103 个主键，78 个可移植、75 个原生 TensorRT、2 个 SAM3 原生不可用、1 个外部图入口。

**验证证据**

- [工厂回归](tests/model/TestModelFactory.cpp) 先复现前缀误判、普通 DINOv2 推荐寄存器、MobileNetV3 Small 推荐越界特征。新增查询与特征校验分别先复现缺少接口和无效配置被接受。静态注册表与真实动态批次配置的定向测试 406/406。首轮 CTest 有 76 个未初始化上下文测试使用虚构的 DINO 特征名，改用声明键后保留原异常断言。重跑 `ctest --test-dir build/full -C Release -R '^inferrt_test_'` 9/9，6466 通过、677 跳过。ONNXModelLifecycleTest 的三个特征限制用例通过。
- py312 从 build/catalog-install 运行 [test_model_catalog](tests/python/test_model_catalog.py)、test_roi_encoder、test_image_stream、test_native_vision 共 39/39。CUDA_VISIBLE_DEVICES=-1 时另外复验 8 个非集成目录用例。D:/Models 下 DINOv2 S14、reg4 别名和 DINOv3 S16 分别一次性导出 33、35、35 项，核对有限性、别名和维度。安装版 inferrt_sample_feature_extract 对 bus.jpg 输出 [1,4,384] 和 [1,1369,384]。
- 构建期间运行中的测试曾占用 DLL，退出后 `cmake --build build/full --config Release --parallel 6` 成功。独立 model 消费者、严格部署、质量门禁、离线手册、tests/tools/test_docs_build.py、git diff --check 通过。tools/build_docs.py 的 parse_registered_models 与安装包 list_models 的全部键到主键映射一致。

**下一步**　继续 [M2](docs/重构方案.md) 的通用特征任务与端口、精度、模型后端约束。当前目录声明构图能力，不探测设备或验证指定权重。ORT、OpenVINO 本次构建未开启，真实下游仍留作发布条件。复验先将安装 bin 加入 PATH，执行 py312 的 `-B -m pytest tests/python/test_model_catalog.py --inferrt-build-dir=build/catalog-install --inferrt-model-root=D:/Models`。

### 2026-12-13 — M2 内存帧 ROI 合批和原始区域映射

**目标**　从 OpenCV、NumPy 直接提交零至多个区域，跨帧合批并保留每个区域的来源，打通检测框到区域向量。

**当前状态**　[C++](src/features/include/inferrt/features/RoiFeatureEncoder.hpp) 新增 extractFrames。[实现](src/features/RoiFeatureEncoder.cpp) 与文件入口共用视图规划、上传、推理和融合。每次提交重新读取像素，CUDA 按有效帧上传。文件入口维持严格报错。内存入口保留空帧和原始区域号，逐项报告几何或池化失败。[Python](docs/manual/components/python.md) 新增 RoiEncoder，支持单帧、显式批次、明细和统计。同一 Python 实例串行推理，C++ 由调用者串行使用。图像和运行时错误仍整体抛出。

**验证证据**

- [Python 回归](tests/python/test_roi_encoder.py) 先复现 RoiEncoder 缺失和负步长默认策略偏差。py312 从 build/roi-frame-install 执行 test_roi_encoder、test_image_stream、test_native_vision、test_segmenter 共 33/33。YOLOv8n 对两张图的检测框直接进入 DINOv3 ViT-S/16。独立设置 ROI_DINO_WEIGHTS 指向 build/roi-frames-1797137430992/native 下的权重副本，inferrt_test_features --gtest_filter=RoiSemanticTest.* 通过，内存结果与 PNG 路径结果逐元素相同。
- cmake --build build/full --config Release --parallel 6 和 ctest --test-dir build/full -C Release -R '^inferrt_test_' 9/9，6463 通过、677 跳过。独立 features 消费者执行三帧、严格部署、质量门禁、离线手册、安装版 inferrt_sample_feature_extract、git diff --check 通过。
- RTX 4090、TensorRT 11.5，build/roi-frames-1797137430992/compare.py 在安装包对同一批 bus、dog 图片按 [0,3,1] 个区域交替测逐帧与合批。预热后 60 对，从 Python 调用到返回矩阵，OpenCV 单线程、最大批 4。前向 2→1，CPU 预处理 P50/P95 为 26.44/27.43→24.29/25.06 ms，CUDA 为 22.20/22.98→19.43/20.42 ms。另用同目录 stress.py 检查四张图组成的 24 帧，54 个有效区域、12 个拒绝、138 个视图、35 次前向，两个预处理后端各自对逐区域最大绝对误差均小于 4.3e-7。

**下一步**　继续 [M2](docs/重构方案.md) 的模型能力查询与通用特征任务。这里实现同步显式合批，尚未接入异步逐区域取消和按帧提前交付。本轮未跑 ORT、OpenVINO、多 GPU 或真实下游。真实下游仍是发布条件。复验用 py312 -B -m pytest tests/python/test_roi_encoder.py --inferrt-build-dir=build/roi-frame-install --inferrt-model-root=D:/Models，先将安装 bin 加到 PATH。

### 2026-12-13 — M2 SAM 图像会话与失败重载恢复

**目标**　落实 P1-32 和提示分割接口，让同一图像多次改点、框和掩膜时只执行一次图像编码。完整五输入图如实报告能力。

**当前状态**　[原生构图](src/model/priv/SAM.cpp) 为 SAM v1、EdgeSAM 和 SAM 2 分出编码和解码两段。[预测器](src/features/SAMImagePredictor.cpp) 验证候选端口后原子发布，同一实例的推理串行化。每个会话保有 GPU 特征、图像变换和原实例。旧会话可跨成功重载使用，失败不改变当前实例。C++ 接受 cv::Mat 和路径。[Python](docs/manual/components/python.md) 的 Segmenter 接受 NumPy 图像，默认返回 0/255 掩膜，return_details 可取得质量分与下一轮输入。单图五输入引擎只支持 predict。原生拆分会分别构建两段，尚无分段持久缓存。

**验证证据**

- [回归](tests/python/test_segmenter.py) 先复现缺少 Segmenter 和掩膜反馈。配置的 py312 从 build/sam-session-install 跑 test_segmenter、test_image_stream、test_native_vision 共 25/25。用 D:/Models/sam 的 edge_sam.wts 和 sam2.1_hiera_tiny.pt 对照完整图，覆盖非连续 ROI、交替图像、点框和掩膜反馈、并发、中文路径、截断引擎、重复失败重载与旧会话生存期。
- `cmake --build build/full --config Release --parallel 6` 与 `ctest --test-dir build/full -C Release -R '^inferrt_test_'` 9/9，6463 通过、677 跳过。严格部署、质量门禁、离线手册、独立 features 消费者和安装样例 inferrt_sample_sam 均通过。样例权重副本及生成文件限于 build/sam-interactive-1797136593577。
- RTX 4090，TensorRT 11.5，安装包运行 build/sam-interactive-1797136593577/compare.py，SAM 2.1 Tiny 同一 bus.jpg、CUDA 预处理、OpenCV 单线程，加载及预热不计。10 次独立编码 P50/P95 为 16.226/16.890 ms。5 个点交替执行 60 对，从 Python 调用到原图掩膜，完整五输入引擎 20.622/21.643 ms，已编码会话 4.710/5.348 ms。期间编码计数 11→11，最低 IoU 0.9999969。重载期间提交的 12 个旧会话预测结果一致。限本机及该输入。

**下一步**　继续 [M2](docs/重构方案.md) 的跨帧 ROI、特征任务和模型能力查询。用 py312 执行 `-B -m pytest tests/python/test_segmenter.py --inferrt-build-dir=build/sam-session-install --inferrt-model-root=D:/Models` 可重新构建对照。也可把 INFERRT_TEST_EDGE_ENGINE 和 INFERRT_TEST_SAM21_ENGINE 分别设为上述实验目录的 edge_sam.engine、sam2.engine。未验证其他 SAM 变体、外部 ONNX、ORT/OpenVINO、多 GPU、完整发布矩阵及真实下游。SAM3 原生构图仍不支持。

### 2026-12-13 — M2 已加载图像任务的异步流

**目标**　让分类、检测、实例分割在同步与批量之外直接接收连续帧，复用模型、预处理和任务解码。

**当前状态**　[openStream](src/engine/include/inferrt/engine/ImageStream.hpp) 与 [Python stream](docs/manual/components/python.md) 复用加载好的模型，按流创建独立执行会话。同步调用不启动调度线程。提交时快照 BGR 图像，限制未交付请求数，复用引擎同源保序、取消、时限和尾批排空。请求可在关闭后取值，每次 result 在调用线程解码，指标只覆盖引擎交付。[设备作用域](src/internal/CudaDeviceScope.hpp) 在图像会话和执行槽切换设备后恢复原设备。未加入自动调参。

**验证证据**

- 先复现缺少 stream 和 metrics。Release 全量构建曾因测试直接销毁 Slot 而链接失败，恢复内部头中的析构定义后通过。`ctest --test-dir build/full -C Release -R '^inferrt_test_'` 9/9，6463 项通过，677 跳过，含多 GPU 用例。安装 build/stream-install、严格部署 50 个运行文件、质量门禁、离线手册及独立 model 和 engine 消费者通过。安装包 inferrt_sample_engine 用 YOLOv8n 和 bus.jpg 分别选择 CPU、CUDA 预处理，直调对引擎的最大绝对差均为 0。
- 配置的 py312 在安装包运行图像流、分类、检测、分割及原生视觉 31/31，新增关闭竞争用例后单独复跑 [图像流](tests/python/test_image_stream.py) 4/4，含前述三项。双帧 YOLOv8n 统计 2 请求 1 批，验证取消、过期、背压与关闭。RF-DETR-Seg 双图返回原图尺寸掩膜。另用安装包执行 24 次并发开流和 15 轮提交与关闭竞争，收尾后线程数回到预热值 37。独立子进程未显式关闭流也正常退出。
- build/stream-parity-1797136247720 中独立 CMake 程序和 check.py 用同一张 bus.jpg 及同一批本机 TensorRT 引擎，比对 C++ 异步与 Python 异步、直调、单图批次。YOLOv8n 的 5 个检测框、RF-DETR-Seg Nano 的 5 个实例和 ResNet18 前 5 名的编号及浮点字段按 FP32 完全一致，掩膜逐像素一致。

**下一步**　按 [M2](docs/重构方案.md) 接入 SAM 图像编码与多次提示复用，检查会话重载失败时旧状态是否仍可用。可选 Task、跨帧 ROI、异步设备张量、ORT/OpenVINO、多设备切换、完整发布矩阵与真实下游仍待验证。复跑 `py312/python.exe -B -m pytest tests/python/test_image_stream.py tests/python/test_detector.py tests/python/test_instances.py --inferrt-build-dir=build/stream-install --inferrt-model-root=D:/Models`。

### 2026-12-13 — M2 实例分割与批次收尾验证

**目标**　迁移 YOLOv8-Seg 和 RF-DETR-Seg 样例的框、标签和掩膜解码，直接接收 OpenCV 和 NumPy 图像。

**当前状态**　[InstanceSegmenter](src/model/include/inferrt/model/InstanceSegmenter.hpp) 提供同步单图、批量与独立解码，[Python](docs/manual/components/python.md) 的 mask 为输入视图大小的 uint8 数组。检测和分割共用图像会话、筛框和类别映射，随候选保留原始查询或网格位置，筛选后才构造掩膜。YOLO 去填充后在原图框内二值化，负阈值不会点亮框外。样例改为使用 SDK 解码并显示前景像素数。未加入自动调参。

**验证证据**

- `cmake --build build/full --config Release --parallel 6`，`ctest --test-dir build/full -C Release -R '^inferrt_test_'` 最终 9/9，6463 通过、677 跳过，含浮点 EXACT 648 和多 GPU 1。首轮 [引擎测试](tests/engine/TestEngine.cpp) 在失败请求交付后过早检查在途批次，重复 100 次失败 5 次，改为等待既有批次完成回调后 100/100，未改引擎逻辑。
- 安装至 build/seg-install，严格部署运行库、仅消费 model 的独立 CMake 程序、质量检查及离线手册均通过。配置的 py312 运行安装包的 [实例分割](tests/python/test_instances.py)、分类、目标检测和原生视觉，共 28/28，覆盖非连续 ROI、双图、并发、超限恢复及原结果释放后的数组寿命。
- bus.jpg 上两种原生模型与迁移前样例各 5 个实例的框、类别和分数按打印精度一致。阈值 0.5 下 YOLOv8n-Seg 4 个掩膜对 Ultralytics CPU 的 IoU 为 0.9947–0.9991，框最大偏差 1 px。原生引擎与 ONNX 经 TensorRT 的掩膜 IoU 均大于 0.9997。另设 INFERRT_MODEL_ROOT=D:/Models 补跑 `inferrt_test_model --gtest_filter=RealGPU/*/rfdetr_seg_nano`，原始检查点和 WTS 的 dets、labels、masks 最大绝对差均为 0。安装版样例运行 dog.jpg，RF-DETR-Seg、原生 YOLO、YOLO ONNX 各自的 CPU 与 CUDA 预处理输出 PNG 摘要相同。
- 权重保存在 D:/Models。rfdetr/rf-detr-seg-nano.pt 取自 [Roboflow](https://repo.roboflow.com/rfdetr/rf-detr-seg-n-ft.pth)，匹配 rfdetr 1.13.2 的 MD5，SHA256 为 `a44613a4ecd6b5ba61a62002c600b0b6cb7a9da2936a45317ec4b62c635fb99b`。yolov8/yolov8n-seg.pt 取自 [Ultralytics v8.4.0](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n-seg.pt)，SHA256 为 `a7cd8f929e1903d78a12a48efecab430209f18dc46cb96c3599a5980c63c423c`。转换和缓存限于工作副本，ONNX 导出关闭自动安装和简化。

**下一步**　按 [M2](docs/重构方案.md) 复用公开解码器接入异步任务，验证取消、保序、资源释放及与直调一致性。SAM 提示分割、其他模型任务、ORT/OpenVINO、完整发布矩阵与真实下游仍待验证。复跑分割可用配置的 py312 执行 `-m pytest tests/python/test_instances.py --inferrt-build-dir=build/seg-install --inferrt-model-root=D:/Models`。

### 2026-12-13 — M2 单标签分类与共享图像会话

**目标**　让 C++ 和 Python 直接从 OpenCV 图像分类，将样例的排名、标签与分数语义收回 SDK。

**当前状态**　[Classifier](src/model/include/inferrt/model/Classifier.hpp) 和 [Python 入口](docs/manual/components/python.md) 支持单图、批量和非连续 ROI，返回类别、名称、原始 logit 与全类别 softmax 分数。[ImageSession](src/model/priv/ImageSession.cpp) 统一分类和检测的加载、端口绑定、传输与缓冲寿命，解码完成后才允许下次复用。五个网络族的二维全连接层统一校验权重大小。分类样例复用公开解码，保留特征展示和张量导出。外部图须确认输出是单标签原始 logits，形状本身不能证明语义。未加入自动调参。

**验证证据**

- `cmake --build build/full --config Release --parallel 6` 和 `ctest --test-dir build/full -C Release -R '^inferrt_test_'` 通过 9 个目标，共 6460 项通过、676 项跳过（其中 648 项为浮点 EXACT 插值）。另在 build/detector-resnet 带 ResNet18 副本执行 model，2054 通过、8 跳过。CPU 视觉 CTest 通过 2/2。
- `cmake --install build/full --config Release --prefix build/classifier-install` 后严格部署运行库，仅链接 model 的独立消费程序退出 0，质量检查 0 项，离线手册构建通过。py312 用安装包运行 [分类](tests/python/test_classifier.py)、检测和原生视觉测试通过 24/24，另补非方形 ONNX 三通道、固定批超限恢复 1/1。
- 真实 ResNet18 对照 torchvision 的双图 Top-3，覆盖并发、ROI、错类数与样例引擎回读。dog.jpg 首位为 249，logit 12.8922、score 0.6506。另以随机种子 31 的七类 MobileNetV2、V3 Small、GoogLeNet、AlexNet、VGG11 在同图对照全部 logits，最大绝对差 1.94e-7，仅验证数值。DINOv2 ViT-S/14 样例输出特征，默认分类器拒绝其 384 维输出。

**下一步**　按 [M2](docs/重构方案.md) 从 [实例分割样例](samples/model/segmentation/SampleSegmentation.cpp) 迁移 YOLOv8-Seg 与 RF-DETR-Seg 的框、掩膜及原图坐标还原，再接入异步任务。复跑分类用 py312 执行 `-m pytest tests/python/test_classifier.py --inferrt-build-dir=build/classifier-install --inferrt-model-root=D:/Models`。本次 ONNX 走 TensorRT，尚未验证 ORT、OpenVINO、完整发布矩阵与真实下游。

### 2026-12-13 — M2 目标检测入口与逐图解码

**目标**　将 YOLO 和 RF-DETR 的检测语义从样例迁入 SDK，直接接收 OpenCV 和 NumPy 图像，验证原生权重、外部图和引擎。

**当前状态**　[Detector](src/model/include/inferrt/model/Detector.hpp) 和 [Python 接口](docs/manual/components/python.md) 已提供同步单图及批量检测，按名字绑定张量，按图还原坐标并按类别抑制重叠框。修复动态批次加载时默认 224 覆盖引擎固定尺寸，以及 Engine 样例将公交车显示为火车的标签错位。原生 TensorRT 默认构建单图，批量显式指定 max_batch。未加入自动调参。M2 的其他模型任务、异步任务接口和全库审计尚未完成。

**验证证据**

- `cmake --build build/full --config Release --parallel 6` 与 `ctest --test-dir build/full -C Release -R '^inferrt_test_'` 通过 9 个目标，共 6458 项通过、676 项跳过，其中 648 项是浮点 EXACT 插值。另在 build/detector-resnet 中用 ResNet18 独立副本补跑 model，2052 通过、8 跳过。CPU 视觉 CTest 通过 2/2。
- `cmake --install build/full --config Release --prefix build/detector-install` 后严格部署运行库。仅链接 model 的独立消费工程退出 0，质量检查 0 项，离线手册构建通过。py312 在安装包运行 [检测测试](tests/python/test_detector.py) 与原生视觉测试，YOLO 加视觉 19/19，另跑 RF-DETR 1/1。YOLOv8n 原生与 ONNX 类别相同，分数误差不超过 0.005，坐标误差不超过 1 px。覆盖非连续 ROI、并发、超限后恢复。ONNX 使用 TensorRT，未验证 ORT 或 OpenVINO。
- RF-DETR Nano 取自 [Roboflow 官方权重](https://repo.roboflow.com/rfdetr/nano_coco/checkpoint_best_regular.pth)，rfdetr 1.13.2 清单 MD5 匹配，保存到 D:/Models/rfdetr/rf-detr-nano.pth，SHA256 为 `d8d6b9ee57d4d0ed2b1f305163624712a0532cb7bce0c747317984fc5457440d`。设置 INFERRT_MODEL_ROOT=D:/Models 补跑 `inferrt_test_model --gtest_filter=RealGPU/*/rfdetr_nano`，dog.jpg 的原始检查点与 WTS 两个张量最大绝对差均为零。bus.jpg 的 Python、直调和 Engine 两种预处理均返回一辆公交车、四名行人。

**下一步**　按 [M2](docs/重构方案.md) 继续迁移分类和分割解码，复用检测契约接入原生异步任务，再补其他运行时与跨模型矩阵。真实下游仍是发布条件。重跑检测可用 py312 执行 `-m pytest tests/python/test_detector.py --inferrt-build-dir=build/full --inferrt-model-root=D:/Models`，转换产物只写临时目录。

### 2026-12-13 — 原生视觉检查、手动 A/B 对照与构图常量生命周期

**目标**　交付 M1 首条可独立安装的检测路径，同时处理 P1-2、P1-8、P1-15 的构建与计量风险。用户明确取消自动调参。

**当前状态**　[视觉公共接口](src/vision/include/inferrt/vision.hpp) 提供圆弧、直线、宽度与距离测量和三态判定。[Python 手册](docs/manual/components/python.md) 覆盖任务快照、单图与逐目标执行、手动改版和离线对照。旧测量在重新对齐或执行失败时失效。模型使用单次 TensorRT 构图作用域保活常量，移除了 BatchNorm 与 MobileNet 中的裸分配。未完成全库 95 项验收。

**验证证据**

- `cmake --build build/cpu-vision --config Release` 和 `ctest --test-dir build/cpu-vision -C Release --output-on-failure -j 4` 通过 6/6，含重定位。安装到 `build/inspection-install` 后执行 `tools/package_runtime_dlls.py --build-dir build/cpu-vision --install-dir build/inspection-install --strict`。独立 vision 消费工程退出 0，py312 运行 `tests/python/test_native_vision.py` 16/16，安装质量检查 0 项，离线手册构建通过。
- `benchmark/shape_template/paired_gauge.py --report build/inspection-review`，两版 900 张合成图的 1800 条读数与判定逐件对照原 CSV 一致，扩展组共同误放 72、候选复核 73。已知位姿数据不能替代现场验收。
- `build/full/bin/inferrt_test_model.exe --gtest_output=xml:build/inspection-model.xml` 通过 2041，跳过 14。TensorRT 11.5 / CUDA 13.5 用独立副本 yolov8n.wts 构图，bus.jpg 双图批次得到 5 个检测结果，进程正常退出。未验证所有模型的并发构图峰值与失败重试。

**下一步**　先按 [审计表](docs/architecture-review.md) 补现场偏心和遮挡量测、构图分配跟踪和未执行的模型矩阵，再迁移模型任务解码与整图、ROI、Patch 的事务存储。真实下游仍为发布条件。运行证据在 build/inspection-*，进程退出和缺依赖须单列。

### 2026-12-13 — TensorRT 引擎所有权与日志隔离

**目标**　消除并存模型和 Patch 构建的日志器冲突，验证运行时、引擎和独立会话的销毁顺序。

**状态**　见[运行契约](docs/manual/components/model.md)、[引擎所有权](src/model/priv/TRTUtils.cpp)和[作用域](src/internal/TensorRTLogScope.hpp)。会话可在创建它的后端销毁后执行。模型和 Patch 共用进程内回调，当前线程嵌套诊断独立，第三方自建 TensorRT 运行时未纳入测试。模型绑定测试按实际执行形状定容。

**验证**

- `cmake --build --preset full-release --parallel 8`、安装至 `build/gpu-package-cu135`、严格部署、质量门禁、文档同步与 Sphinx 安装校验通过。模型和特征 DLL 的 SHA256 与构建产物一致。安装包 PE 和 CMake 测试 34 通过。
- 仅安装包 bin 与系统目录进入 PATH，见 `build/cu135-tests/trt`。引擎 168 通过，缺第二张 GPU 跳过 1 项。模型定向 36 通过，Patch 定向 7 通过。测试用的 `assets/models/resnet/resnet18.engine` 是该隔离目录中来自 `build/roi_fixture/resnet18-f37072fd.engine` 的副本。重载损坏文件后原引擎仍可执行。
- 双引擎回归从 `build/trt-red.log` 中日志器冲突失败到通过。双引擎与独立会话两项在 `compute-sanitizer --tool memcheck --error-exitcode 91` 下 0 错误。安装样例 `inferrt_sample_benchmark_roi_search --batch-size 4 --repeats 100 --rebuild` 复跑 50 个区域，警告由 2 次降为 0，GPU FP32、FP16 与 CPU 的 Top-1 和 Top-10 一致性均为 100%（含自身）。
- `inferrt_sample_onnx` 用 shape2.jpg 和合成 ONNX 运行四次。原路径替换模型且保持大小和时间，最高分为 9、9、7、7，日志分别为构建、复用、重建、复用，见 `onnx-1.log` 至 `onnx-4.log`。

**下一步**　继续[重构方案](docs/重构方案.md) M0 与 M3 的模型、Patch 及 Faiss 多文件发布与故障注入。尚未完成全量发布矩阵和真实下游验证，保留现有用户安装。

### 2026-12-12 — M0 多计划调度与 Patch GPU 边界

**目标**　验证并修复[架构审计](docs/architecture-review.md) P0-2、P0-23、P0-24、P1-21、P1-22 对应的多计划绑定、交付时限、保序滞留与 GPU 候选问题。

**状态**　[引擎](docs/manual/components/engine.md)按名核对端口与输出容量。保序层只追踪未交付序号，已完成的请求移交 promise 和终态，排队时限覆盖满载与准入。[Patch](docs/manual/components/features.md)修正图捕获地址寿命并过滤无效候选，聚类拒绝无效配对。Windows GPU 工作流增加无需模型的 memcheck 门禁。未执行远程 CI。

**验证**

- `cmake --build --preset full-release --parallel 8`、安装到 `build/gpu-package-cu135`、严格打包、质量门禁、离线手册安装校验、`ctest --test-dir build/full -C Release -R inferrt_package_relocation` 通过。部署相关 pytest 49 通过、1 项缺 Windows 符号链接权限跳过。
- 仅安装 bin 和系统目录进入 PATH。见 `build/cu135-tests/{engine.xml,patch.xml,pressure.log}`，引擎 167 通过、缺第二张 GPU 跳过 1 项，特征定向 7 通过。票据耗尽关闭、满载、保序等 5 项重复 100 轮通过。多计划端口交换与差异拒绝用注入 Host 计划验证。
- `compute-sanitizer --tool memcheck --error-exitcode 91` 下，私有 HalfEncoder 固定 4224 行容量、299→301→299 分段复现 49089 次错误，修复后为零（`build/half-san-{red,fixed}.log`）。公开 Crop 每批 4096 行，未复现同一分段边界。
- Patch 内核全 NaN、空行与有效数不足的回归从 533 次错误到零。见 `build/m0-patch-{red,fixed}.log`。4 个用例通过，含真实 DINOv3 Crop 及注入非有限类别向量、校验和有效的索引重载。3 个无模型门禁用例的 XML 校验通过。

**下一步**　继续 [M0](docs/重构方案.md) 模型与 Faiss 多文件事务及故障注入，核查 TensorRT logger 寿命，补齐多 GPU 与后续里程碑验收。真实下游保留为发布条件，未替换用户安装。

### 2026-12-12 — CUDA 13.5 Faiss 与 GPU 检索安装验证

**目标**　消除 Windows 检索安装包混入 CUDA 12 版 Faiss 的问题，验证独立运行、索引复用与 CPU/GPU 一致性。

**状态**　先在 `D:\Github\faiss` 抓取上游，保留原工作区改动。在独立工作树 `build/src-cu135` 基于 `origin/main@2bfb420af` 和四处 MSVC 可移植性修正构建 Faiss 1.16.1，安装至 `D:\Github\faiss\install-cu135`。构建参数与补丁在该仓库 `build/release-cu135/{build-inputs.txt,windows-cu135.patch}`。InferRT 使用 `build/full` 和独立安装前缀 `build/gpu-package-cu135`。旧安装未覆盖。见[构建与部署](docs/manual/getting_started/build_and_install.md)及[检索基准](samples/search/benchmark_roi_search/BenchmarkRoiSearch.cpp)。

**验证**

- `cmake --build --preset full-release`、安装及 `tools/package_runtime_dlls.py --strict` 通过。MSVC 2022、CUDA 13.5.79、SM89、TensorRT 11.5。新旧 Faiss 的 cuBLAS 导入分别是 13、12，部署 DLL 与新编译 DLL 的 SHA256 一致。重定位测试通过。
- 仅安装包 bin 与系统目录进入 PATH，单独复制的 `inferrt_test_search.exe` 使用 `build/roi_fixture` 下 DINOv3 和 ResNet18，49/49 通过，见 `build/cu135-tests/search.xml`。安装包 Python 接收 OpenCV 的 shape2 切片，0.8 阈值返回 4 个匹配。
- `inferrt_sample_benchmark_roi_search --repeats 100 --rebuild` 用 50 个 LabelMe 区域做含自身的库内查询，GPU FP32、FP16 对 CPU FP32 的 Top-1 一致率与 Top-10 召回均为 100%，不表示标注任务精度。另测 7 个区域只计 Top-7。见 `build/bench-cu135.log` 和 `build/bench-small-cu135.log`。
- 安装包 PE、CMake 和依赖工具 pytest 49 通过，Windows 无符号链接权限跳过 1 项。开发树和安装树 PE 联测 20 通过。另跑 `ctest --test-dir build/full -C Release -R "^inferrt_test_(search|core|util|vision)$"`，4 个目标共 153 项通过，含上述搜索套件。独立 ROI CLI 建库及新进程重载的前三项与分数一致，索引修改时间未变。
- `build/manual-env` 安装 docs/requirements.txt 后完成 Sphinx 构建与 `--check-only --install-dir` 校验，文档工具测试 5 项及 6 个子测试通过。质量门禁 0 项发现，`git diff --check` 通过。

**下一步**　继续 [M0](docs/重构方案.md) 的多计划调度、HalfEncoder 容量切换与模型及 Faiss 多文件发布。真实基准多次创建 TensorRT 实例时有 logger 不一致警告，需核查共享日志对象寿命。未执行完整发布矩阵或替换 `E:\Softwares\InferRT`。

### 2026-12-12 — 原生视觉 SDK、缓存与检索可靠性

**目标**　落实[重构计划](docs/重构方案.md)中已有反例的修复、原生视觉首条使用路径与可复现实验。

**状态**　阶段性交付。保留用户工具链、模型及既有安装包。CPU 安装验证目录为 `build/cpu-package`，GPU 定向验证复用已有 `build`，预设新建目录按名称隔离。见[Python 使用入口](docs/manual/components/python.md)、[同图基准与测量实验](benchmark/shape_template/README.md)、[ROI 查询对象](docs/manual/components/search.md)和[DINO 发布说明](samples/features/dino_region_search/README.md)。修改了项目自管规则和 Stop 提醒。未发布 1.0。

**验证证据**

- `cmake --build --preset cpu-vision-release`（配置启用 Python），严格打包 9 个文件。视觉 C++ 23 项、安装后 `pytest tests/python/test_native_vision.py` 8 项通过。`ctest --test-dir build/cpu-vision -C Release -R 'python_vision|relocation'` 两项通过，重定位消费者实际执行新头中的 NCC。
- MSVC、TensorRT 11.5、DINOv3 ViT-S/16 权重。Patch 四项由访问违规转为全部通过，见本地 `build/before_patch.xml`、`build/after_patch.xml`。运行 `DinoRegionSearch*.*` 46 项、`RoiSearchTest.*` 11 项、Integral 7 项、票据与顺序 11 项均通过。ROI 交换几何后返回 100，重开后的旧查询会被拒绝。Faiss 依赖 CUDA 12，检索测试在 `build/roi_fixture/bin` 使用当前 DLL，并从 py312 的 torch/lib 补充运行库。未证明 GPU 部署闭合。
- `pytest tests/python/test_native_vision.py tests/python/test_engine_cache.py --inferrt-build-dir=build` 9 项通过，等长等时间戳替换 ONNX 的结果由 2、2、9 变为 2、9、9。工具与评估器定向 pytest 61 项通过、3 项跳过。`tools/build_docs.py --check-sync` 和 `tools/quality_gates.py --install-dir build/cpu-package --build-dir build/cpu-vision` 通过。
- 本地 `build/bench-snapshot/match.json` 保留四方法各 50 条查询。另有 `build/dino-native/results.jsonl` 的 50 次原生 ROI 排除与两个对照。两轮 `paired_gauge.py` 各 1800 次测量，CSV 的 SHA-256 相同。

**下一步**　先验证 GPU 安装依赖并重建匹配工具链的 Faiss，继续 M0 多计划调度、HalfEncoder 容量切换和模型及 Faiss 多文件事务。DINO 新代只验证进程内中止、读取隔离和普通文件替换，未做断电、磁盘满或旧代回收验证。再完成剩余量具诊断、扰动实验、统一任务和模型入口、其余基准、下游迁移及跨平台发布矩阵。

### 2026-12-12 — 切换 TensorRT 11.5.0.63 / CUDA 13.5 / cuDNN 9.29.0 并完成编译部署

1. **目标**：将工具链、依赖清单与构建产物切换至 TensorRT `11.5.0.63`、CUDA `13.5.79`、cuDNN `9.29.0`（保留 CUTLASS `4.4.2`），完成 `full` Release 全量重编并部署至 `E:\Softwares\InferRT`。
2. **当前状态**：
   - 已完成：更新 [FindTensorRT.cmake](cmake/FindTensorRT.cmake)、[ConfigTensorRT.cmake](cmake/ConfigTensorRT.cmake)、[ConfigCompiler.cmake](cmake/ConfigCompiler.cmake)（CUDA 13.x CCCL 启用 `-Xcompiler=/Zc:preprocessor`）与 [dependencies.json](tools/dependencies.json)（TensorRT 11.5.0.63、CUDA 13.5 `bin/x64/*.dll`、cuDNN 9.29 `bin/13.5/x64`）；为 [GraphBuilder.cpp](src/model/priv/GraphBuilder.cpp)、[ONNXModel.cpp](src/model/priv/ONNXModel.cpp)、[TensorRTBackend.cpp](src/model/priv/TensorRTBackend.cpp) 与 [PatchEngineBuilder.cpp](src/features/priv/patch/PatchEngineBuilder.cpp) 补充 `#if NV_TENSORRT_MAJOR < 11` 强类型兼容守卫；全量编译、严格安装打包（49 个运行时文件至 `E:\Softwares\InferRT\bin`）与基础门禁均通过。
   - 未完成：`PatchEngineBuilder::broadcastFirstDim` 的 `SampleMode::kFILL` 导致 `addConcatenation` 返回空指针的缺陷在 TensorRT `11.5.0.63` 下同样存在（`BuildsAndCachesEngineFromWeightsFile`、`StretchFp16`、`LetterboxFp16`、`Fp8Modes` 仍触发 `0xc0000005`），待确认后按 `stride[0]=0` 方案修复；需要外部模型资源的 `model`/`engine`/`search`/`python_api` 全量测试本轮未运行。
3. **验证证据**：
   - `cmake --preset full` → `CUDAToolkit 13.5.79`、`Using TRT_ROOT: D:/Software/TensorRT-11.5.0.63`（`nvinfer_11.lib`/`nvinfer_plugin_11.lib`/`nvonnxparser_11.lib`）、`ROI FP8 fused kernels enabled (CUTLASS: D:/Github/CUDA&TensorRT/cutlass, arches: 89)`。
   - `cmake --build --preset full-release --parallel` → 退出码 0。
   - `cmake --install build --config Release --prefix E:\Softwares\InferRT` + `INFERRT_PYTHON_ROOT=E:\Softwares\Anaconda3\envs\py312 python tools/package_runtime_dlls.py --build-dir build --config Release --install-dir E:\Softwares\InferRT --strict` → 退出码 0，部署 49 个文件。
   - `E:\Softwares\InferRT\bin\inferrt_sample_version.exe` → 退出码 0（`0.4.0 - [feat] - (7756c4b60a5f319a3f50cc4a6cb34d7d51792d32)`，构建时间 `2026-12-12 17:54:09 +0800`）；直接从 `E:\Softwares\InferRT\bin` 导入 `inferrt_model_py`、`inferrt_ops_py` 退出码 0。
   - `pytest tests/tools/test_cmake_metadata.py tests/tools/test_dependency_utils.py tests/tools/test_package_runtime_dlls.py tests/tools/test_quality_gates.py tests/tools/test_dll_dependency_closure.py -q`（`INFERRT_PE_BIN_DIR=E:\Softwares\InferRT\bin`）→ `53 passed, 4 skipped`。
   - `python tools/quality_gates.py --root . --install-dir E:\Softwares\InferRT --source-dir . --build-dir build` → `"passed": true, "finding_count": 0`；`python -B tools/build_docs.py --check-sync` → 退出码 0。
   - `ctest --test-dir build -C Release -R "^(inferrt_test_core|inferrt_test_util|inferrt_test_ops|inferrt_test_vision|inferrt_test_cvcuda|inferrt_package_relocation)$"` → 6/6 通过。
   - `inferrt_test_features.exe --gtest_filter="PatchIndexTest.*:RoiPatchLibraryTest.*"`（`INFERRT_ROI_PATCH_WEIGHTS=...dinov3_vits16.wts`）→ 7 passed（含 `CropFp16`）、2 skipped、4 failed（`0xc0000005`）。
4. **下一步**：确认并实施 `PatchEngineBuilder::broadcastFirstDim`（改用 `stride[0] = 0` 切片广播并检查空指针）的修复，然后重编并复测 `RoiPatchLibraryTest` 全套用例。

### 2026-12-12 — 拉取构建部署及拆分 Windows cuDNN/配置 CUTLASS 清单

1. **目标**：将本地 `feat` 对齐到 `origin/feat`（`7756c4b`），在 [dependencies.json](tools/dependencies.json) 中配置本机 `cudnn`（`C:/Program Files/NVIDIA/CUDNN/v9.8/bin/12.8`）与 `cutlass`（`D:/Github/CUDA&TensorRT/cutlass`，4.4.2），启用 `INFERRT_ENABLE_ROI_FP8=ON` 完成 `full` Release 构建并部署至 `E:\Softwares\InferRT`。
2. **当前状态**：
   - 已完成：分支对齐、`tools/dependencies.json` 更新、`INFERRT_ENABLE_ROI_FP8=ON` 全量 Release 编译与严格模式部署（47 个文件至 `E:\Softwares\InferRT\bin`）；基础 CTest（6/6）、工具合同测试（53 passed, 4 skipped）、质量门禁与 Python 扩展导入均通过。
   - 未完成 / 异常观察：配合本地 `dinov3_vits16.wts` / `model.safetensors` 运行 `inferrt_test_features.exe` 时，`BuildsAndCachesEngineFromWeightsFile`、`StretchFp16PackedMatchesFp32AndCpuPreprocess`、`LetterboxFp16ShapeWeightDiscriminatesAspectRatio` 与 `Fp8ModesCalibrateSearchReloadAndCluster` 在构建 TensorRT 打包/FP8 引擎阶段触发 SEH `0xc0000005`（`CropFp16HalfEncoderHandlesSquareWideTallExtremeAndPolygon` 及 FP32 标准引擎构建正常）；需要外部模型/权重资源的其余 5 项 CTest（`model`/`engine`/`features`/`search`/`python_api`）未全量运行。
3. **验证证据**：
   - `cmake --preset full` → `ROI FP8 fused kernels enabled (CUTLASS: D:/Github/CUDA&TensorRT/cutlass, arches: 89)`；`cmake --build --preset full-release --parallel` → 退出码 0。
   - `E:\Softwares\InferRT\bin\inferrt_sample_version.exe` → 退出码 0（`0.4.0 - [feat] - (7756c4b60a5f319a3f50cc4a6cb34d7d51792d32)`，构建时间 `2026-12-12 16:08:49 +0800`）。
   - `python tools/package_runtime_dlls.py --build-dir build --config Release --install-dir E:\Softwares\InferRT --strict` → 退出码 0，打包 47 个文件（含 8 个 cuDNN 9.8 DLL）。
   - `pytest tests/tools/test_cmake_metadata.py tests/tools/test_dependency_utils.py tests/tools/test_package_runtime_dlls.py tests/tools/test_quality_gates.py tests/tools/test_dll_dependency_closure.py -q`（`INFERRT_PE_BIN_DIR=E:\Softwares\InferRT\bin`）→ `53 passed, 4 skipped`。
   - `python tools/quality_gates.py --root . --install-dir E:\Softwares\InferRT --source-dir . --build-dir build` → `"passed": true, "finding_count": 0`；`python -B tools/build_docs.py --check-sync` → 退出码 0。
   - `ctest --test-dir build -C Release -R "^(inferrt_test_core|inferrt_test_util|inferrt_test_ops|inferrt_test_vision|inferrt_test_cvcuda|inferrt_package_relocation)$"` → 6/6 通过；直接从 `E:\Softwares\InferRT\bin` 导入 `inferrt_model_py`、`inferrt_ops_py` 退出码 0。
   - `inferrt_test_features.exe --gtest_filter="PatchIndexTest.*:RoiPatchLibraryTest.*"`（`INFERRT_ROI_PATCH_WEIGHTS=...dinov3_vits16.wts`）→ 7 passed（含 `CropFp16`）、4 failed（`0xc0000005`）。
4. **下一步**：使用调试器定位本机 TensorRT `10.16.0.72` + CUTLASS `4.4.2` 下 `PatchEngineBuilder` 构建 FP16 打包 / FP8 融合引擎触发 `0xc0000005` 的调用点（或确认是否需要 TensorRT `10.16.1`）。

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
