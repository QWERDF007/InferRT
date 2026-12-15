# 工具说明

`tools/` 目录里的依赖链接和运行时打包流程已经改成 Python 脚本。
默认使用的 Python 环境是：

`D:\Software\anaconda3\envs\py312\python.exe`

链接和打包脚本使用 Python 标准库读取[依赖清单](dependencies.json)。项目源码的 JSON 约束见[发布检查](quality_gates.py)；各组件的 DLL 依赖由 [PE 导入表测试](../tests/tools/test_dll_dependency_closure.py)核对。Windows 发布时用 `INFERRT_PE_BIN_DIR` 指定待发布 SDK 的 `bin` 目录。

## 1. 链接依赖

开发阶段使用，把第三方运行时文件链接到所选构建目录的 `bin/`。
- [构建预设](../CMakePresets.json) 分别使用 `build/<预设名>`。所有脚本应指定同一个 `--build-dir`。下文以 `full` 为例。

```powershell
& 'D:\Software\anaconda3\envs\py312\python.exe' tools\link_dependencies.py --build-dir build/full
```

常用参数：

```powershell
& 'D:\Software\anaconda3\envs\py312\python.exe' tools\link_dependencies.py --build-dir build/full --config Release
& 'D:\Software\anaconda3\envs\py312\python.exe' tools\link_dependencies.py --build-dir build/full --config Debug
& 'D:\Software\anaconda3\envs\py312\python.exe' tools\link_dependencies.py --build-dir build/full --mode hardlink
& 'D:\Software\anaconda3\envs\py312\python.exe' tools\link_dependencies.py --build-dir build/full --mode copy
```

说明：

- 示例目标是 `build/full/bin`
- 默认只处理 `release` 配置
- `--mode symlink` 先尝试符号链接，再回退到硬链接和复制
- `--mode hardlink` 只尝试硬链接，失败后复制
- `--mode copy` 复制真实文件，并替换目标处已有的符号链接

需要把构建目录作为可交付运行目录时，使用 `--mode copy`，避免程序依赖开发机绝对路径或符号链接权限：

```powershell
& 'D:\Software\anaconda3\envs\py312\python.exe' tools\link_dependencies.py --build-dir build/full --config Release --mode copy
```

## 2. 打包运行时文件

用于把 `build/full/bin` 里的 InferRT 运行库（DLL）、`.pyd` 和第三方依赖部署到安装目录。

可执行文件等 InferRT 自身安装目标仍由 `cmake --install` 安装；本脚本不参与
CMake 构建或安装钩子。

发布时按以下顺序执行：CMake 只安装 InferRT 自身产物，第三方运行库由用户显式运行 Python 脚本部署。

`cmake` 配置、构建和 CTest 注册不会调用本脚本，也不会从依赖根目录复制
DLL；CTest 只把构建输出目录加入进程搜索路径。运行 CTest 或发布程序前，
请先完成下面对应的显式部署步骤。

```powershell
cmake --install build/full --config Release
& 'D:\Software\anaconda3\envs\py312\python.exe' tools/package_runtime_dlls.py `
    --build-dir build/full `
    --config Release `
    --strict
```

发布包的 CMake 配置默认只解析无第三方依赖的 `InferRT::core`。需要其他模块时，
在 `find_package` 中显式请求组件（例如 `COMPONENTS model`），并提供该组件所需的
第三方开发根；运行时 DLL 仍由上面的打包脚本部署。

ONNX Runtime 和 OpenVINO 是可选后端。是否构建由 CMake preset 决定；只有实际启用
对应后端的包才按 `tools/dependencies.json` 的 `requires` 条件部署运行库。只需
core-only 或 cuda 能力时，不需要部署这两个后端的运行库；后端验收以可行性验证为准，入口见
[`tests/python/test_backend_runtime.py`](../tests/python/test_backend_runtime.py)。

```cmake
find_package(InferRT CONFIG REQUIRED) # core-only consumer
# 或：find_package(InferRT CONFIG REQUIRED COMPONENTS model)
```

CTest 运行前也要显式把同一套第三方运行库部署到构建输出目录；CMake 不会
在构建钩子中复制 DLL。Windows 下这样可以避免系统目录中的同名 DLL 被加载：
```powershell
& 'D:\Software\anaconda3\envs\py312\python.exe' tools/package_runtime_dlls.py `
    --build-dir build/full `
    --install-bin-dir build\full\bin `
    --config Release `
    --strict
```

```powershell
& 'D:\Software\anaconda3\envs\py312\python.exe' tools\package_runtime_dlls.py
```

默认规则：

- 未显式指定 `CMAKE_INSTALL_PREFIX` 时，CMake 使用 `${CMAKE_BINARY_DIR}/InferRT-${PROJECT_VERSION}` 作为默认安装目录
- 已显式指定的安装前缀在后续重新配置时保持不变
- 运行库脚本读取已配置构建树中的 `CMAKE_INSTALL_PREFIX`；没有该缓存或变量时必须传入 `--install-dir`
- 实际复制目标是安装目录下的 `bin`
- 只复制 `build/full/bin` 下的 `inferrt*.dll` 和 `inferrt*_py*.pyd`
- 如果构建缓存包含 `PYTHON_MODULE_EXTENSION`，Python 扩展只部署与该 ABI 匹配的 `.pyd`
- 其余第三方运行时依赖从 `tools/dependencies.json` 读取
- `--strict` 会在已启用依赖的根目录或清单模式缺失时失败，发布验收必须使用该选项
- `--strict` 还会在构建输出目录或项目运行库为空时失败；普通模式只报告警告

常用参数：

```powershell
& 'D:\Software\anaconda3\envs\py312\python.exe' tools\package_runtime_dlls.py --install-dir install
& 'D:\Software\anaconda3\envs\py312\python.exe' tools\package_runtime_dlls.py --install-bin-dir install\bin
& 'D:\Software\anaconda3\envs\py312\python.exe' tools\package_runtime_dlls.py --skip-dependencies
```

## 3. 测试报告门禁

`tools/validate_test_report.py` 是 CTest/pytest JUnit 报告的统一发布门禁。它输出总数、执行数、通过数、失败数、跳过数和跳过原因；未显式允许的 skip、缺失的必需测试目标以及空执行集合都会使命令失败。

```powershell
& 'D:\Software\anaconda3\envs\py312\python.exe' tools\validate_test_report.py `
    --report artifacts\release-gate\ctest.xml `
    --min-executed 1 `
    --require-case inferrt_test_core `
    --json artifacts\release-gate\ctest-summary.json
```

CI 对可选后端和可选资源只通过明确的 `--allow-skip-regex` 规则放行；规则入口见 [`ci.yml`](../.github/workflows/ci.yml)。

## 4. 依赖清单

`tools/dependencies.json` 同时给链接脚本和打包脚本使用。

字段说明：

| 字段 | 说明 |
| --- | --- |
| `name` | 依赖名称，只用于日志 |
| `config` | 可选，`release` 或 `debug` |
| `requires` | 可选，CMake BOOL 变量列表；全部为 OFF 时跳过该依赖 |
| `cmake` | 可选，用于读取对应的 CMake 配置文件 |
| `root` | 依赖根目录，可写直接路径、环境变量名或 CMake 变量名 |
| `<platform>_root` | 可选，覆盖指定平台的 `root`，例如 `windows_root` |
| `default` | `root` 解析失败时的回退路径 |
| `destinations` | 相对 `--build-dir` 的链接目标目录列表 |
| `windows` / `linux` / `macos` | 当前平台的文件模式列表 |
| `all` | 所有平台都使用的文件模式列表 |

文件模式支持 `*` 和 `?`。

## 5. Python 环境

建议直接使用完整路径运行脚本：

```powershell
& 'D:\Software\anaconda3\envs\py312\python.exe' --version
```

### 模板匹配评估

将构建或安装目录中的 Python 包加入 `PYTHONPATH`，从仓库根目录执行

```powershell
python tools/benchmark_match.py --methods shape,ncc,opencv --dataset assets/数据/标注数据 --output build/match
```

每条查询独立运行保留自身和排除自身两次搜索。原始排名的耗时记录在 `raw_timings`，有效排名的耗时记录在 `timings`。报告用 `raw_wall_*` 和 `wall_*` 分别汇总两次搜索的耗时。有效排名使用和召回率相同的一对一匹配，按命中对统计平均 IoU 与中心距离的 P50、P95（像素）。未命中的目标只影响召回率，不给定位误差补零。命中数为零时定位统计为空。比较时保持数据、候选上限、后端与计时范围一致。

运行 DINO Region 时使用 `--methods dino-region --weights <权重路径> --dino-cli <inferrt_sample_dino_region_search程序路径> --profile samples/features/dino_region_search/profiles/dinov3_vits16.json`。建库、两次检索共用临时目录内的权重与配置副本。图像内容须与解析标注时的 SHA256 一致。

## 6. 离线说明文档构建与校验

离线 SDK HTML 手册（Sphinx + MyST + Furo + jieba）的生成、校验与发布契约由 [config/doc_contract.json](../config/doc_contract.json)、[tools/build_docs.py](build_docs.py)、[tools/docs_runtime.py](docs_runtime.py) 与 [tools/docs_integrity.py](docs_integrity.py) 共同维护。

- **Python 环境分工**：
  - `D:\Software\anaconda3\envs\py312\python.exe`：执行 `--check-sync`、`tools/quality_gates.py` 与 `tests/tools` 下纯标准库 / PyYAML 契约测试；
  - `D:\Software\anaconda3\python.exe`（或通过 `INFERRT_DOCS_PYTHON` / `--python` 指定）：运行安装有 [docs/requirements.txt](../docs/requirements.txt) 的 Sphinx 构建、`--output` 发布与 [tests/docs/test_docs_sphinx.py](../tests/docs/test_docs_sphinx.py)。

常用命令：

```powershell
# 校验 README / 文档自动派生区块与组件源码、模型注册、预设及样例清单一致
& 'D:\Software\anaconda3\envs\py312\python.exe' -B tools/build_docs.py --check-sync

# 从零生成并原子部署离线 HTML 手册至目标目录（自动写入 .documentation-output 标记）
& 'D:\Software\anaconda3\python.exe' -B tools/build_docs.py --output F:/tmp/InferRT/doc

# 对已发布的离线手册执行离线完整性与安装目录契约校验
& 'D:\Software\anaconda3\python.exe' -B tools/build_docs.py --check-only F:/tmp/InferRT/doc --install-dir F:/tmp/InferRT
```

## 7. 统一八组性能基准 (`inferrt-benchmark`)

带 Python 绑定的构建与 SDK 将统一基准入口安装在 `bin/`（源码入口位于 [`tools/inferrt-benchmark`](inferrt-benchmark)，实现分布于 [`benchmark_match.py`](benchmark_match.py)、[`benchmark_retrieval.py`](benchmark_retrieval.py) 与 [`benchmark_suites.py`](benchmark_suites.py)）。激活构建配置选定的 Python 环境（`D:\Software\anaconda3\envs\py312\python.exe`）后按组运行，各组输出独立 `.json`、`.csv` 与 `.md` 报告，不给出推荐结论或加权总分：

```powershell
& 'D:\Software\anaconda3\envs\py312\python.exe' tools/inferrt-benchmark <group> --build-dir build/full --output <OUTPUT_DIR>
```

支持的 8 个 `<group>`：

- `match`：标注图库目标定位（`shape`、`ncc`、`opencv`、`region-matcher`、`dino-region`）
- `retrieval`：已知候选框特征检索（`roi`、`patch-stretch`、`patch-letterbox`、`patch-crop`）
- `index`：精确向量近邻一致性与延迟（`exact-numpy`、`gallery-cpu`、`gallery-gpu`）
- `features`：DINOv2 / DINOv3 等骨干特征提取延迟与尺寸检查
- `metrology`：量具与几何拟合（`circle-gauge`、`line-gauge`、`width-gauge`、`fit-line`、`fit-circle`）
- `image`：CPU / OpenCV / CVCUDA 图像算子及 `cuda-ops-cpp` 稳态分配计数
- `runtime`：同模型 `direct` / `batch` / `stream` 执行延迟与数值一致性对照
- `ops`：聚类、样条/贝塞尔拟合、`nms-cpu` / `nms-cuda` / `nms-cuda-stateful`、`roi-align-cpu` / `roi-align-cuda`

### 7.1 已知候选框检索示例 (`retrieval`)

```powershell
& 'D:\Software\anaconda3\envs\py312\python.exe' tools/inferrt-benchmark retrieval --dataset assets/数据/标注数据 --weights D:/models/dinov3_vits16.wts --methods roi,patch-stretch,patch-letterbox,patch-crop --top-k 20 --output build/retrieval
```

`roi` 使用 `RoiEncoder` 和 NumPy 精确内积，`patch` 系列使用 `PatchGallery`。`retrieval.json` 保留查询排名，CSV 和 Markdown 提供汇总。以同标签、不同查询 ID 的有向对为正例。`raw` 取前 K 项，`effective` 先按 ID 去掉自己再补足 K 项，同图其他框可命中；该实验不测全图定位或跨图泛化。实现与检查见 [`benchmark_retrieval.py`](benchmark_retrieval.py) 与 [`tests/tools/test_match_benchmark.py`](../tests/tools/test_match_benchmark.py)，其余 6 组回归检查见 [`tests/tools/test_benchmark_suites.py`](../tests/tools/test_benchmark_suites.py)。
