(getting-started-build-and-install)=
# 构建、预设与运行库部署

InferRT 采用 **CMake Presets + 显式 Python 打包** 分离模式：CMake 只负责编译与安装 InferRT 自身产物，第三方运行时（CUDA、TensorRT、OpenCV、Faiss/MKL、可选 ONNX Runtime / OpenVINO 与 `zlibwapi.dll`）均由 `tools/` 下的 Python 脚本显式链接或部署。

## CMake 构建预设矩阵

仓库根目录 `CMakePresets.json` 定义了四组标准 Release 预设，共享 `${sourceDir}/build` 构建树（MSVC 输出扁平化至 `build/bin` 与 `build/lib`）：

<!-- AUTO_PRESETS_TABLE -->

```powershell
# 查看全部预设
cmake --list-presets

# 以完整预设配置并编译 Release（开启 ONNX Runtime / OpenVINO 可附加 -D 开关）
cmake --preset full
cmake --build --preset full-release
```

```{note}
CMake 依赖图约束（由顶层 `CMakeLists.txt` 强制校验）：开启 `INFERRT_ENABLE_CUDA` 必须同时开启 `INFERRT_ENABLE_OPENCV`；开启 `INFERRT_BUILD_TENSORRT` 必须开启 `INFERRT_ENABLE_CUDA`；开启 `INFERRT_BUILD_SEARCH`、`INFERRT_BUILD_ONNX` 或 `INFERRT_BUILD_OPENVINO` 均要求 `INFERRT_BUILD_TENSORRT=ON`。
```

## 外部依赖清单与开关控制

外部依赖的默认位置、平台库文件名模式与启用条件统一集中声明在 `tools/dependencies.json`，同时供 CMake 依赖配置与 Python 运行库脚本消费：

<!-- AUTO_DEPENDENCIES_TABLE -->

若开发机上的依赖路径与清单默认值不同，可通过 `-D<ROOT_VAR>=<path>` 或环境变量传入；在启用对应能力且未找到依赖时，CMake 配置阶段会立即报错终止。

## 开发期与发布期运行库部署

### 1. 开发构建树链接（调试 / 本地运行 CTest）

```powershell
# 将匹配当前 build/CMakeCache.txt 的第三方运行库链接至 build/bin
python tools/link_dependencies.py --config Release

# 若需把 build/bin 当作独立可拷贝目录，改用 copy 模式替换符号链接
python tools/link_dependencies.py --config Release --mode copy
```

### 2. 发布包安装与严格部署（三步标准流程）

```powershell
# 第一步：CMake 安装 InferRT 自身头、库、CMake 包与示例（默认前缀为 InferRT-<version>）
cmake --install build --config Release --prefix <INSTALL_PREFIX>

# 第二步：按 build/CMakeCache.txt 启用开关严格收集 DLL 与匹配 ABI 的 .pyd 至 bin/
python tools/package_runtime_dlls.py `
    --build-dir build `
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
cmake -S . -B build -DINFERRT_BUILD_DOCS=ON -DINFERRT_DOCS_PYTHON="<DOCS_PYTHON>"
cmake --build build --config Release --target inferrt_docs
```

```{important}
Windows 下运行 CTest 之前也必须先部署第三方运行库到 `build/bin`（使用 `--install-bin-dir build/bin`），否则可能意外加载系统目录中版本不匹配的同名 DLL。
```
