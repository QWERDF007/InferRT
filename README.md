# InferRT

InferRT（当前版本 `0.4.0`）是模块化 C++20 / Python 视觉推理、几何检测与特征检索运行时：通过统一执行契约封装 TensorRT、ONNX Runtime、OpenVINO 模型推理、CVCUDA GPU 预处理、CPU 几何测量匹配、DINO 区域检索、HDBSCAN/DBSCAN 聚类与 pybind11 绑定。

工程规范、组件边界与验证入口唯一总索引见 [docs/README.md](docs/README.md)。

## 快速构建与部署

```powershell
# 1. 按预设配置与构建（core-only / cpu-vision / cuda / full）
cmake --preset full
cmake --build --preset full-release

# 2. 安装产物并显式部署第三方运行库
cmake --install build/full --config Release --prefix F:/tmp/InferRT
& 'D:\Software\anaconda3\envs\py312\python.exe' tools/package_runtime_dlls.py --build-dir build/full --install-dir F:/tmp/InferRT

# 3. 运行静态质量门禁与工具契约测试
& 'D:\Software\anaconda3\envs\py312\python.exe' tools/quality_gates.py --install-dir F:/tmp/InferRT
& 'D:\Software\anaconda3\envs\py312\python.exe' -m pytest tests/tools -v

# 4. 校验文档同步并构建离线 HTML SDK 手册
& 'D:\Software\anaconda3\envs\py312\python.exe' -B tools/build_docs.py --check-sync
& 'D:\Software\anaconda3\python.exe' -B tools/build_docs.py --output F:/tmp/InferRT/doc
& 'D:\Software\anaconda3\python.exe' -B tools/build_docs.py --check-only F:/tmp/InferRT/doc --install-dir F:/tmp/InferRT
```

## 文档与工程入口

| 入口 | 用途 | 位置 |
| --- | --- | --- |
| 工程与文档总索引（SSOT） | 组件矩阵、构建预设、门禁、公共契约与仓库认知索引 | [docs/README.md](docs/README.md) |
| 离线 SDK 手册源码 | 面向使用者与接入方的 Sphinx/MyST 文档入口 | [docs/manual/index.md](docs/manual/index.md) |
| 构建预设配置 | `core-only` / `cpu-vision` / `cuda` / `full` 预设参数 | [CMakePresets.json](CMakePresets.json) |
| 工具与运行库说明 | 依赖清单、DLL 部署、质量门禁与离线文档脚本用法 | [tools/README.md](tools/README.md) |
| 任务账本与验证记录 | 当前交付状态、实测命令证据与待裁决事项 | [WORKLOG.md](WORKLOG.md) |
