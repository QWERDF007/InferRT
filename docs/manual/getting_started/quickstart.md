(getting-started-quickstart)=
# 快速上手

本节介绍使用 InferRT SDK 从选型编译到下游消费与运行库部署的标准六步工作流，并给出最小 CMake 下游接入示例。

## 端到端使用流程

![InferRT SDK 选型构建与部署六步全景](../_images/sdk_workflow.svg)

1. **选定构建预设**：纯基础契约与 CPU 聚类/拟合选 `core-only`，需要 OpenCV 卡尺/测量/形状匹配选 `cpu-vision`，仅需 GPU 图像算子选 `cuda`，完整推理与 Python 绑定选 `full`。
2. **配置编译与安装**：通过 `cmake --preset <名称>` 与 `cmake --build --preset <名称>-release` 编译后，使用 `cmake --install` 导出头文件、导入库与 CMake 包配置。
3. **准备模型或权重**：分类、ViT、DINOv2/v3、LingBot-Vision、RF-DETR、YOLOv5/v8 与 SAM/SAM2 可使用 `.wts`、单文件 `.safetensors` 或匹配张量检查点直载；外部 ONNX / OpenVINO IR 走通用图路径。
4. **下游 CMake 接入**：外部工程通过 `find_package(InferRT CONFIG REQUIRED COMPONENTS ...)` 链接所需 `InferRT::<component>` 目标。
5. **显式部署运行库**：CMake 不隐式拷贝第三方 DLL/SO，发布前必须显式执行 `tools/package_runtime_dlls.py --strict`。
6. **验证与文档同步**：运行安装重定位测试、静态质量门禁与 `tools/build_docs.py --check-only` 校验一致性。

## 最小 CMake 下游消费示例

无 `COMPONENTS` 时默认仅加载无第三方依赖的 `InferRT::core`；若需要模型推理、CPU 视觉或特征检索，须显式声明组件：

```cmake
cmake_minimum_required(VERSION 3.25)
project(MyVisionApp LANGUAGES CXX)

# 仅需张量契约与版本查询：
find_package(InferRT CONFIG REQUIRED)

# 或按需请求特定组件（例如 model 与 vision）：
# find_package(InferRT CONFIG REQUIRED COMPONENTS model vision)

add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE InferRT::core)
```

对应的最小 C++ 调用：

```cpp
#include <inferrt/core/Version.h>
#include <inferrt/core/Tensor.hpp>
#include <iostream>

int main() {
    std::cout << "InferRT version: " << irt::GetFullVersionString() << "\n";
    irt::TensorDesc desc(224, 224, 3); // 默认 F32, NCHW, HOST -> {1, 3, 224, 224}
    std::cout << "Tensor bytes: " << desc.byteSize() << "\n";
    return 0;
}
```

配置下游工程时通过 `CMAKE_PREFIX_PATH` 指向 SDK 安装目录：

```powershell
cmake -S my_app -B my_app/build -DCMAKE_PREFIX_PATH="<INFERRT_INSTALL_DIR>"
cmake --build my_app/build --config Release
```

## 立即运行随包示例

若已安装完整版 SDK 并部署运行库，可在安装目录 `bin/` 下直接运行版本探针或图像推理示例：

```powershell
# 查看当前 SDK 版本、Git 分支与构建时间
.\bin\inferrt_sample_version.exe

# 查看分类推理或异步 Engine 示例帮助
.\bin\inferrt_sample_classification.exe --help
.\bin\inferrt_sample_engine.exe --help
```

## 下一步阅读

- 需要配置外部依赖并执行完整 Release 构建与打包，请参阅 {doc}`build_and_install`。
- 需要了解安装目录中各子目录边界、重定位规则与 DLL 闭合检查，请参阅 {doc}`package_layout`。
- 需要直接查看某个组件（如 `engine`、`vision` 或 `features`）的公共头与 API，请参阅 {doc}`../components/index`。
