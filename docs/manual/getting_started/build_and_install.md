(getting-started-build-and-install)=
# 构建、预设与运行库部署

InferRT 采用 **CMake Presets + 显式 Python 打包** 分离模式：CMake 只负责编译与安装 InferRT 自身产物，第三方运行时（CUDA、TensorRT、OpenCV、Faiss/MKL、可选 ONNX Runtime / OpenVINO 与 `zlibwapi.dll`）均由 `tools/` 下的 Python 脚本显式链接或部署。

## CMake 构建预设矩阵

仓库根目录 `CMakePresets.json` 定义了四组标准 Release 预设，分别使用 `${sourceDir}/build/${presetName}`。下文以 `full` 为例。

<!-- AUTO_PRESETS_TABLE -->

未指定安装前缀时，默认安装到各构建目录中的 `InferRT-<版本>`。重新配置会迁移由项目管理的历史默认前缀，显式指定的前缀保持原值。旧构建树应先重新配置并检查缓存，安装时优先显式指定空目录。

### 只部署 CPU 推理

以下命令在 Windows 上构建不依赖 CUDA、TensorRT、Faiss 和 OpenCV 的 C++ 图运行时。将 SDK 根目录替换为本机路径。两个后端可分别开启，部署前请使用空的安装前缀。

```powershell
cmake --preset core-only -B build/graph -DINFERRT_BUILD_TESTS=OFF -DINFERRT_BUILD_ONNX=ON -DONNXRUNTIME_ROOT=D:/Software/onnxruntime-gpu-1.26.0 -DINFERRT_BUILD_OPENVINO=ON -DINFERRT_OPENVINO_ROOT=D:/Software/openvino_toolkit
cmake --build build/graph --config Release
cmake --install build/graph --config Release --prefix build/graph-sdk
python tools/package_runtime_dlls.py --build-dir build/graph --config Release --install-dir build/graph-sdk --strict
```

将应用放入安装包的 `bin`，或把匹配的运行库部署到应用旁。Windows 系统自带的旧版 `onnxruntime.dll` 可能先于 PATH 中的版本加载。遇到 API 版本错误时检查应用目录和实际装载版本。关闭 CUDA 后，部署脚本只选取 ONNX Runtime 主库。OpenVINO 使用工具包自带的插件和 TBB。

需要图像样例时，另建构建目录，改用 `cpu-vision` 预设并保留上述后端选项。安装和部署后运行 `inferrt_sample_graph onnxruntime:cpu features.onnx shape2.jpg`。样例用 OpenCV 读取 BGR 图像，直接缩放并按 ImageNet 均值和标准差写入 RGB 平面。仅支持单张三通道、固定空间尺寸的 NCHW 浮点输入与 FP32 输出。每行显示端口名、元素数和前四个值，追加 `--values` 打印全部值。

### 在 CPU 上编码、流水线与检索

开启 OpenCV 和任一图后端即可构建 [engine](../components/engine.md)（CPU 图推理流水线）、[features](../components/features.md) 的整图与 ROI 编码、聚类以及 [task](../components/task.md) 的特征流 `FeatureStream`。要持久化图库、精确检索或运行 `Task` / `TaskStream` 组合任务，再开启 [search](../components/search.md)。开启 Python 时同步提供图像任务、特征编码与异步流水线接口；仅 CUDA/TensorRT 专有能力（`cvcuda`、原生权重构图与 GPU `RoiPatchLibrary`）仍需要 TensorRT 构建。

下面使用 ONNX Runtime。将 `Faiss_HOME` 指向单独安装的 CPU 共享库（`FAISS_ENABLE_GPU=OFF`、`BUILD_SHARED_LIBS=ON`），并指定匹配的 MKL。GPU 版 Faiss DLL 可能在加载时请求 CUDA，即使查询只使用 CPU。

```powershell
cmake --preset cpu-vision -B build/cpu-search -DINFERRT_BUILD_ONNX=ON -DONNXRUNTIME_ROOT=D:/Software/onnxruntime-gpu-1.26.0 -DINFERRT_BUILD_SEARCH=ON -DFaiss_HOME=D:/Github/faiss/install-cpu -DMKL_ROOT=D:/Software/mkl/mkl
cmake --build build/cpu-search --config Release
cmake --install build/cpu-search --config Release --prefix build/cpu-search-sdk
python tools/package_runtime_dlls.py --build-dir build/cpu-search --config Release --install-dir build/cpu-search-sdk --strict
```

消费端使用 `find_package(InferRT CONFIG REQUIRED COMPONENTS search)` 并链接 `InferRT::search`。提供 OpenCV 开发包即可编译应用，Faiss、MKL 和模型运行库随应用部署。

### 完整构建

```powershell
# 查看全部预设
cmake --list-presets

# 以完整预设配置并编译 Release（开启 ONNX Runtime / OpenVINO 可附加 -D 开关）
cmake --preset full
cmake --build --preset full-release
```

```{note}
CUDA 算子要求启用 OpenCV，TensorRT 要求启用 CUDA。ONNX Runtime 与 OpenVINO 可独立启用。检索要求 OpenCV、Faiss 和至少一个模型后端。
```

## 外部依赖清单与开关控制

外部依赖的默认位置、平台库文件名模式与启用条件统一集中声明在 `tools/dependencies.json`，同时供 CMake 依赖配置与 Python 运行库脚本消费：

<!-- AUTO_DEPENDENCIES_TABLE -->

若开发机上的依赖路径与清单默认值不同，可通过 `-D<ROOT_VAR>=<path>` 或环境变量传入；在启用对应能力且未找到依赖时，CMake 配置阶段会立即报错终止。

### Windows 下切换 Faiss GPU

为每套 CUDA 工具链单独安装 Faiss。先在 x64 开发者终端用对应的 `nvcc` 构建 Release，共享库需要 `BUILD_SHARED_LIBS=ON` 和 `FAISS_ENABLE_GPU=ON`。将 `CMAKE_CUDA_ARCHITECTURES` 设为目标显卡架构，例如 RTX 4090 使用 `89`。只用 C++ 时可关闭 `FAISS_ENABLE_PYTHON`。

```powershell
cmake --preset full -T "cuda=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8" -DFaiss_HOME=F:/Github/faiss/install-cuda12.8 -DMKL_ROOT=D:/Software/dev/mkl/mkl
cmake --build --preset full-release
```

`Faiss_HOME` 应同时包含 `include/faiss/Index.h`、`lib/faiss.lib` 和 `bin/faiss.dll`。切换工具链后向空目录部署，避免旧 DLL 影响验证。完成下方严格部署后，将 `INFERRT_PE_BIN_DIR` 设为安装包的 `bin` 目录，运行 `python -m pytest tests/tools/test_dll_dependency_closure.py` 检查运行库版本和缺失依赖。

#### 从官方标签构建 CUDA 12.8 C++ SDK

在 InferRT 仓库根目录运行以下 PowerShell 命令。示例使用 VS 2019 v142、MKL LP64 和 SM89。请为新工作树、构建目录和安装目录选择未使用的路径。补丁仅用于该工具链，处理 NVCC 对 C++20 模板的限制、Windows 宏冲突和 MSVC 的位计数兼容问题。主机 C++ 保留上游标准，CUDA 编译单元使用 C++17。无需改动 Python 环境中的 Faiss。

```powershell
$repo = 'F:/Github/faiss'
$src = "$repo-v1.16.1"
$build = "$repo/build-cuda12.8"
$patch = (Resolve-Path tools/patches/faiss-v1.16.1-msvc.patch).Path
$env:CUDA_PATH = 'C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8'
$env:MKLROOT = 'D:/Software/dev/mkl/mkl'
$env:LIB = "$env:MKLROOT/lib;D:/Software/dev/mkl/compiler/lib;$env:LIB"
$env:PATH = "$env:CUDA_PATH/bin;$env:MKLROOT/bin;D:/Software/dev/mkl/compiler/bin;$env:PATH"
git -C $repo fetch origin tag v1.16.1
if ((git -C $repo rev-parse 'v1.16.1^{commit}') -ne '44f29b1cbd60a48af764a37d2eacf3fbe3bd004f') { throw 'Unexpected Faiss revision' }
git -C $repo worktree add --detach $src v1.16.1
if ($LASTEXITCODE) { throw 'Cannot create clean worktree' }
git -C $src apply $patch
if ($LASTEXITCODE) { throw 'Cannot apply MSVC patch' }
cmake -S $src -B $build -G "Visual Studio 16 2019" -A x64 -T "cuda=$env:CUDA_PATH" `
  "-DCUDAToolkit_ROOT=$env:CUDA_PATH" -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_STANDARD=17 `
  -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared -DBUILD_SHARED_LIBS=ON -DBUILD_TESTING=OFF `
  -DFAISS_ENABLE_GPU=ON -DFAISS_ENABLE_PYTHON=OFF -DFAISS_ENABLE_EXTRAS=OFF `
  -DFAISS_ENABLE_CUVS=OFF -DBLA_VENDOR=Intel10_64lp "-DCMAKE_INSTALL_PREFIX=$repo/install-cuda12.8"
cmake --build $build --config Release --target faiss --parallel 6 -- /p:CL_MPCount=6
cmake --install $build --config Release
```

## 开发期与发布期运行库部署

### 1. 开发构建树链接（调试 / 本地运行 CTest）

```powershell
# 将匹配当前 build/full/CMakeCache.txt 的第三方运行库链接至 build/full/bin
python tools/link_dependencies.py --build-dir build/full --config Release

# 若需把 build/full/bin 当作独立可拷贝目录，改用 copy 模式替换符号链接
python tools/link_dependencies.py --build-dir build/full --config Release --mode copy
```

### 2. 发布包安装与严格部署（三步标准流程）

```powershell
# 第一步：CMake 安装 InferRT 自身头、库、CMake 包与示例（默认前缀为 InferRT-<version>）
cmake --install build/full --config Release --prefix <INSTALL_PREFIX>

# 第二步：按 build/full/CMakeCache.txt 启用开关严格收集 DLL 与匹配 ABI 的 .pyd 至 bin/
python tools/package_runtime_dlls.py `
    --build-dir build/full `
    --install-dir <INSTALL_PREFIX> `
    --config Release `
    --strict

# 第三步：使用装有 docs/requirements.txt 的 Python 构建并原子部署离线说明文档至 <INSTALL_PREFIX>/doc
python -B tools/build_docs.py --output <INSTALL_PREFIX>/doc
python -B tools/build_docs.py --check-only <INSTALL_PREFIX>/doc --install-dir <INSTALL_PREFIX>
```

### 3. 通过 CMake 选项直接构建离线文档

当需要由构建系统驱动文档生成时，可开启顶层开关 `INFERRT_BUILD_DOCS=ON` 并指定装有 `docs/requirements.txt` 的 Python 解释器：

```powershell
cmake --preset full -DINFERRT_BUILD_DOCS=ON -DINFERRT_DOCS_PYTHON="<DOCS_PYTHON>"
cmake --build build/full --config Release --target inferrt_docs
```

```{important}
Windows 下运行 CTest 之前也必须先部署第三方运行库到 `build/full/bin`（使用 `--install-bin-dir build/full/bin`），否则可能意外加载系统目录中版本不匹配的同名 DLL。
```
