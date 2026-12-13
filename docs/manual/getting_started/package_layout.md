(getting-started-package-layout)=
# 安装包目录结构与重定位

InferRT 安装包为绿色可重定位目录结构：安装配置文件中不包含源码树或构建树的绝对路径，整目录复制到其他路径或目标机器后可直接通过 `find_package(InferRT CONFIG REQUIRED ...)` 被下游发现。

## 目录组织与所有权边界

![InferRT SDK 安装树目录边界](../_images/install_layout.svg)

| 路径 | 写入来源 | 内容与作用 |
| --- | --- | --- |
| `bin/inferrt_*.dll`、`bin/inferrt_sample_*.exe` | `cmake --install` | 已启用组件的共享库与示例可执行文件。 |
| `bin/inferrt_*_py*.pyd` | `cmake --install` 和 `package_runtime_dlls.py` | 基础绑定由 Python 开关控制，模型扩展依赖完整引擎。部署按 `PYTHON_MODULE_EXTENSION` 过滤 ABI。 |
| `bin/*.dll`（第三方） | `package_runtime_dlls.py` | 依据 `tools/dependencies.json` 与 `CMakeCache.txt` 启用开关按需收集，杜绝未启用后端污染安装包。 |
| `include/inferrt/<component>/` | `cmake --install` | 各组件公共头文件，以及构建期生成的 `Export.h` 和 `core/VersionDef.h`；私有 `priv/` 与 `detail/` 头绝不安装。 |
| `lib/inferrt_*.lib` | `cmake --install` | 9 个组件的导入库；不包含 `3rdparty/` 中的静态测试或工具库。 |
| `lib/cmake/InferRT/` | `cmake --install` | `InferRTConfig.cmake`、`InferRTConfigVersion.cmake` 及按启用组件拆分的 `InferRT_<comp>Targets.cmake`。 |
| `share/InferRT/components.json` | `cmake --install` | 从实际导出目标生成。每个 C++ 组件对应完整公共头目录（`null`）或明确的头文件子集。手册校验据此识别缺失、过期或多装的头文件。 |
| `share/licenses/` | `cmake --install` | 随原生模型构建编入的第三方源码许可文件（如 `miniz-LICENSE`）。 |
| `doc/` | `build_docs.py` | 本离线 HTML 说明手册、离线搜索索引与绑定公共头 SHA-256 的 `doc_manifest.json`。 |

## 安装包质量门禁

发布包须通过以下三类独立校验（对应 `.github/workflows/ci.yml` 中的发布门禁）：

1. **安装树重定位与组件隔离测试（`inferrt_package_relocation`）**：
   - 验证已安装的 `.cmake` 文件不含源码路径、构建路径或 `faiss`/`rapidjson`/`tensorrt`/`nvml` 等私有依赖泄漏；
   - 将安装目录整体移动（`file(RENAME)`）到新路径后，分别验证默认 `core` 消费与全部已启用组件的独立编译、链接及 `PATH` 隔离运行。
2. **PE 导入表闭合检查（`tests/tools/test_dll_dependency_closure.py`）**：
   - 通过环境变量 `INFERRT_PE_BIN_DIR` 指定安装包的 `bin/` 目录；
   - 检查 CPU 组件（`core`/`util`/`ops`/`vision`）的 DLL 导入表不意外拉入 CUDA/TensorRT/Faiss，且非系统依赖均在安装包内闭合。
3. **静态质量门禁（`tools/quality_gates.py --install-dir <SDK>`）**：
   - 扫描公共头文件是否泄漏 `NvInfer` / `priv`、CMake 脚本是否违反构建约定、CUDA 分配是否使用 RAII 所有者，并复核安装目录 `.cmake` 文件无路径泄漏。
