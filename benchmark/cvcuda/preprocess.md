# CPU / CUDA 图像预处理基准

Windows 11 (22631)，i7-12700K，RTX 4060，WDDM 驱动 596.36，CUDA 11.8，TensorRT 10.16.1.11，OpenCV 4.8.0（20 线程）。Release，基于提交 `3d39693` 加本工作树。以下是本仓库实测；对照方法参考 LearningCUDA `8c86202`，不使用该项目的耗时。

## 主机图像到模型输入

单位为毫秒，每格是 **P50 / P95**。同一随机 U8 BGR 图、线性 Letterbox、F32 CHW、batch=1。每组预热 20 帧、重复三轮；表中是三轮各自逐帧分位数的中位数。计时截至目标位置数据可读，不含解码、推理或首次工作区分配。CPU 使用 vision 的单遍 LUT 写入器，GPU 使用同一数值规格。

| 输入 → 输出 | CPU → Host | CUDA → Host | CPU → Device | CUDA → Device |
|---|---:|---:|---:|---:|
| 32×32 → 32² | 0.0009 / 0.0010 | 0.0663 / 0.1671 | 0.0085 / 0.0307 | 0.0347 / 0.0593 |
| 1280×720 → 224² | 0.3457 / 0.5570 | 0.5739 / 0.9350 | 0.1867 / 0.2332 | 0.4224 / 0.5659 |
| 1280×720 → 518² | 1.1467 / 1.6796 | 0.7537 / 0.9775 | 1.4826 / 2.2464 | 0.3970 / 0.5283 |
| 1280×720 → 640² | 1.9155 / 2.7271 | 0.8549 / 1.1193 | 2.0248 / 2.8412 | 0.4115 / 0.5598 |
| 1280×720 → 1024² | 5.3674 / 6.0577 | 1.4487 / 1.7494 | 5.3241 / 6.8890 | 0.4378 / 0.5919 |

CUDA 从普通主机图像复制到可复用的 pinned 缓冲，再上传；1280×720 输入每帧 H2D 2,764,800 B。输出在设备时没有 D2H；输出在主机时每帧另传 `3 × edge² × sizeof(float)`，1024² 为 12,582,912 B。CPU → Device 上传同样大小的 F32 张量。全部 20 组预热后 staging 扩容计数为 0；该计数不涵盖 OpenCV 临时对象或最终 Host 结果的内存。

在本机，小图写入主机的固定传输开销超过 CPU 计算；输出留在 GPU 时，是否值得上传原图取决于尺寸和批次。

## 批量与单图多 ROI

1920×1080 BGR → 224² F32 Device；DirectResize；普通源与锁页源分别计时。每格为三个独立重复的每组平均墙钟时间的中位数（ms），不与上表逐帧 P50 混用。整图基准重复输入同一图像，每张都走上传；ROI 基准使用同图不同的 320×240 窗口，CUDA 只上传一次原图。

| 工作负载 | 数量 | CPU → Device（普通源） | CUDA → Device（普通源） | CUDA → Device（锁页源） | CUDA H2D 字节/组 |
|---|---:|---:|---:|---:|---:|
| 整图 | 1 | 0.352 | 1.827 | 0.642 | 6,220,800 |
| 整图 | 4 | 0.973 | 4.089 | 2.539 | 24,883,200 |
| 整图 | 8 | 2.067 | 8.043 | 5.554 | 49,766,400 |
| ROI | 1 | 0.249 | 2.362 | 0.611 | 6,220,800 |
| ROI | 8 | 1.992 | 2.269 | 0.719 | 6,220,800 |
| ROI | 32 | 6.842 | 3.034 | 1.309 | 6,220,800 |
| ROI | 64 | 21.009 | 3.035 | 1.902 | 6,220,800 |

普通源需暂存；锁页源通过 `uploadPinned` 按行距直接 H2D。两者都传输相同字节数。28 组的预热后 staging 扩容均为 0；ROI 基准复用同一次整图上传。

## 设备常驻与完整推理

- CUDA Event 单独计时，不含 PCIe：1920×1080 BGR → 640² Letterbox 21.8 µs；1024² 单通道积分图 128.8 µs；1024² 单通道 5×5 均值自适应阈值 40.0 µs。数字是五轮平均耗时的中位数，不是逐帧尾延迟。
- ResNet18、`bus.jpg`、224²、TensorRT 静态 batch=1、`max_wait=0`：Engine CPU 同步 P50/P95 **1.968/2.627 ms**，CUDA 同步 **2.279/3.126 ms**；各 100 帧，inflight=4 的异步吞吐分别为 **915.05 / 798.19 图/秒**。两个配置均无失败或丢弃。计时包含共享预处理、调度、推理和结果交付，不能用上表的预处理差值预测端到端收益。

## 复现

在依赖 DLL 可见的 Release 构建目录运行，替换实际路径：

```powershell
cmake --build build --config Release --target inferrt_benchmark_cuda_ops inferrt_benchmark_engine
./build/bin/inferrt_benchmark_cuda_ops --benchmark_filter=BM_ImagePreprocess --benchmark_min_time=0.10s --benchmark_repetitions=3 --benchmark_report_aggregates_only=true --benchmark_out=preprocess.json --benchmark_out_format=json
./build/bin/inferrt_benchmark_cuda_ops --benchmark_filter=BM_GroupedPreprocess --benchmark_min_time=0.10s --benchmark_repetitions=3 --benchmark_report_aggregates_only=true
./build/bin/inferrt_benchmark_cuda_ops '--benchmark_filter=BM_InferRT(Integral|LetterBox|AdaptiveThreshold)/' --benchmark_min_time=0.15s --benchmark_repetitions=5 --benchmark_report_aggregates_only=true
./build/bin/inferrt_benchmark_engine --example resnet18 --engine samples/model/classification/resnet18_1x3x224x224_1000.engine --image assets/pics/bus.jpg --preprocess both --batch-min 1 --batch-opt 1 --batch-max 1 --max-wait-us 0 --warmup 20 --repeat 100 --inflight 4
```

[基准实现](preprocess/BenchmarkPreprocess.cpp)输出每帧 H2D/D2H 字节、每秒帧数和工作区扩容次数；[数值契约](../../docs/manual/concepts/preprocess_geometry.md)单独定义正确性。这里没有测量显存不足时的退化、多机差异或 7×24 小时长稳行为。
