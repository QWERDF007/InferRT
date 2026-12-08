(reference-troubleshooting)=
# 常见故障与排查指南

本节归纳构建、运行库部署、权重直载、异步 Engine、多后端推理与区域检索中的高频问题及根因定位入口。

## 1. 构建与运行库部署问题

| 现象 | 常见根因 | 处理方案 |
| --- | --- | --- |
| 运行 CTest 或可执行程序报找不到 DLL / 加载错误版本 DLL | CMake 不负责拷贝第三方运行库；Windows 可能优先命中系统目录同名 DLL。 | 运行 `tools/package_runtime_dlls.py --build-dir build --install-bin-dir build/bin --config Release --strict`（或发布到安装目录 `bin/`），并用 `pytest tests/tools/test_dll_dependency_closure.py` 校验闭合。 |
| Python 脚本 `import inferrt_model_py` 报 DLL load failed 或版本陈旧 | `sys.path` 命中了 `build/lib` 中未配齐 DLL 的旧扩展，或使用了不匹配的 Python ABI。 | 将部署齐备 DLL 的 `bin/` 目录置于 `sys.path` 首位，并确认 `.pyd` 后缀与当前 Python ABI（如 `cp312-win_amd64`）一致。 |
| `package_runtime_dlls.py --strict` 报错缺失 `zlibwapi.dll` 等 | `tools/dependencies.json` 中某依赖项根目录或文件模式在当前机器路径不匹配。 | 检查 `CMakeCache.txt` 中的依赖路径变量或覆盖对应根目录变量，切勿忽略 `--strict` 报错。 |

## 2. 权重直载与模型构建问题

| 现象 | 常见根因 | 处理方案 |
| --- | --- | --- |
| 直接传入 YOLO `.pt` 报错或无法加载 | Ultralytics `.pt` 检查点包含 Python 类对象；`TorchPickle` 出于安全与独立性禁止执行 pickle 对象反序列化。 | 先用 `samples/model/python/detection_gen_wts.py` 导出 `.wts` 或 `detection_export_onnx.py` 导出 `.onnx`。 |
| `sam3` 调用 `build()` 返回 `ERROR_NOT_IMPLEMENTED` | SAM3 原生 TensorRT 主干构建器尚未实现。 | 使用 `sam_export_onnx.py` 导出 5 输入 3 输出 `.onnx` 图后交由 ONNX Runtime / OpenVINO / TensorRT ONNX 路径运行。 |
| 更改了模型参数或 `featureOnly` 却看似仍用旧模型 | 若手动传入 `.engine` 而跳过清单校验，可能加载与当前配置不符的旧缓存。 | 传权重文件由 `buildOrLoad` 自动管理 `.manifest.json`（不同 `engineCacheVersion` 与配置隔离），或手动删除旧 `.engine` 重建。 |
| OpenVINO GPU FP16 数值偏差较大 | OpenVINO 内部 FP16 推理精度与用户 FP32 I/O 张量类型相互独立。 | 对精度敏感的模型优先使用 TensorRT 或 OpenVINO CPU FP32，并对照 PyTorch 参考实测数值门限。 |
| 只读模型目录运行示例报错无法写出 `.engine` | 多数示例默认在权重文件同目录生成 `.engine` 与 `.manifest.json`。 | 将权重文件复制到可写工作目录后再运行示例，或显式指定可写缓存目录（如 `RoiPatchConfig::cache_dir`）。 |

## 3. Engine、DINO 与检索运行时问题

| 现象 | 常见根因 | 处理方案 |
| --- | --- | --- |
| `InferenceEngine` 进入 `EngineState::Failed` 后无法继续提交 | 发生致命 CUDA/执行槽错误后，Engine 禁止原地重置 CUDA 上下文。 | 销毁当前 `InferenceEngine` 实例，检查 `faults()` 故障队列后重新创建并 `start()`。 |
| 大分辨率 RF-DETR 多 Slot 启动时显存不足（OOM） | 例如 `1024x1024` batch=8 单 context 显存占用约 6.9 GB，多 slot 会成倍放大。 | 将 `execution_slots` 设为 `1`，并合理设置 `device_memory_limit_bytes` 与 `max_batch_size`。 |
| `DinoRegionSearch` 请求 CUDA 扫描报错 `ERROR_DEVICE` | `scan_backend=Cuda` 在 CUDA 归约不可用时显式报错，绝不静默回退 CPU。 | 确认 CUDA 设备可用，或显式将配置改回 `DinoScanBackend::Cpu`。 |
| 移动 CPU 磁盘 Faiss 索引后加载失败 | 磁盘 IVF-Flat 索引依赖旁路 `.faiss.ivfdata` 与 `.manifest.json`。 | 移动 `.faiss` 时必须一并复制同名 `.faiss.ivfdata` 与 `.manifest.json`。 |
| `ops::dbscan` / `hdbscan` 使用 `Cosine` 报参数错误 | `KDTree` 与 `BallTree` 不支持余弦距离。 | 使用 `ClusteringMetric::Cosine` 时必须同时将 `algorithm` 设为 `ClusteringAlgorithm::Brute`。 |
