(components-index)=
# 组件参考总览

InferRT 按能力拆分为 10 个 C++ 共享库组件与 1 组 Python 扩展绑定模块。下游 CMake 工程通过 `find_package(InferRT CONFIG REQUIRED [COMPONENTS ...])` 按需导入目标；未指定 `COMPONENTS` 时默认仅加载无第三方依赖的 `InferRT::core`。

## 组件矩阵与依赖闭包

下表与各组件页的公共头文件清单均在构建离线文档时直接从 `cmake/InferRTConfig.cmake.in` 与 `src/*/include/` 实时派生：

<!-- AUTO_COMPONENT_OVERVIEW -->

## 公共契约约定

1. **安装头路径**：C++ 组件公共头安装于 `include/inferrt/<component>/`，包含方式为 `#include <inferrt/<component>/<Header>.hpp>`。安装树另含构建期生成的 `Export.h`（及 `core/VersionDef.h`），`detail/` 与 `priv/` 不安装。
2. **第三方运行库**：安装 CMake 目标不自带第三方 DLL/SO；部署可执行应用前请按 {doc}`../getting_started/build_and_install` 运行 `tools/package_runtime_dlls.py --strict`。
3. **跨模块状态与异常**：所有 C++ 公开类与自由函数失败时抛出 `irt::Exception`（继承 `std::exception`，携带 `irt::Status`），C 风格入口（如 `irt::cvcuda` 自由函数）返回 `IRTStatus` 并写入线程局部错误状态，详见 {doc}`../reference/error_codes`。
