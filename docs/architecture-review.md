# InferRT 全库架构审计与下一代架构提案

本文保留审计基线和提案。现行 [视觉入口](manual/components/vision.md) 与 [手动 A/B 对照](manual/components/python.md) 以组件手册为准。复现实验可运行 `python benchmark/shape_template/paired_gauge.py --report <空目录>`。报告按给定的两版参数运行，不生成、推荐或发布参数。审计项 P1-2 的构图常量所有者见 [BuildWeights](../src/model/priv/Weights.hpp)，P1-8 与 P1-15 的反例见 [测量生命周期](../tests/vision/TestMetrology.cpp) 和 [卡尺测试](../tests/vision/TestCaliper.cpp)。

**建议先交付一个能回答“这件为什么放行，换个条件会误伤谁”的视觉 SDK。** 以一件工件为单位，把原图坐标、定位、读数、使用的模型和图库、最终判定连在一起。开发者可以从一次同步调用开始，同一份任务可接相机、离线复核或跑候选版本对照。只需要一个算子时，仍可以直接调用它。

最值得先解决的三件事有共同根源。换了权重仍可能执行旧引擎，换了框仍可能搜到旧区域，两条不同的边都可以给出漂亮的圆拟合。三处都能给调用者一个貌似正确的数字，却缺少足够的信息说明**算的是哪个对象、依据哪一版、证据够不够**。把这三件事做对，比先统一目录或换调度器有价值。

[使用体验与反例](#ch1) · [全库诊断](#ch2) · [实验依据](#exp-baseline) · [95 项逐条审查](#ch3) · [目标架构](#ch4) · [分步迁移](#ch5) · [Agent 规则和技能](#ch6)

| 决策 | 建议 | 直接依据 |
| --- | --- | --- |
| 最先修什么 | 并行处理构图、错误复用、数值与交付阻断。每条修复独立合并 | [P0 组](#p0) 中有进程失败，也有更难观察的成功错算 |
| 第一个新产品切片 | 在 cpu-vision 上跑模板定位、卡尺量孔、判定和对照。无需权重、显卡或服务 | [同心边实验](#paired)能同时检验几何、测量、状态和重放是否有用 |
| 第一条跨模块接缝 | 用一份不可变发布清单把任务、标定、模板、权重、标签和索引代次绑定起来 | [换图与换框实验](#exp-baseline)表明文件名和业务 ID 不能证明内容相同 |
| 暂缓什么 | 暂缓通用图编辑器、分布式编排、自研全功能模型编译器和对所有接口的重写 | 原有执行计划、会话、算子和专用索引已经能承担大部分工作 |

**范围与可信度**　审计基线为 2026-12-12 的 Windows 工作树，HEAD `7756c4b` 加本地工具链和源码改动。通读本报告原稿、项目规则及 AOCI 完整索引。按 Git 清单扫描 11 个源码目录里的 361 个 C++/CUDA 文件（含 86 个 include 下的头）及 150 个测试目录文件，沿下表调用链精读关键实现、配置和测试。核对了构建、安装、CI、样例、手册、基准、Hook 和个人工程技能。622 条索引覆盖其受管范围，测试需另查。未逐行验证每个实现和第三方库，未跑全量测试。以下保留实验条件，明确区分已有记录、复跑、静态推断和目标行为。没有可支持“全部缺陷已穷尽”的证据。

<a id="ch1"></a>

## 1　使用者只需要描述要检查什么

### 1.1 从一次错放开始

质检员在复核台点开一件误放的零件。理想界面第一屏叠加在原图上的应当是三件东西，分别是模板实际使用的轮廓、卡尺真正可检峰的区间和最终入选的边。把鼠标移到读数上，可以看见未入选的另一圈。在调参面板切换选边策略，所有留样同步更新，先列出**原先正确、现在变错**的工件。

下面是建议的交互原型，数值取自同一张洁净的合成图。圆心已知，外环灰度 110，内孔半径 18 px。这里的工艺规则明确要求从内往外量第一条正边，合格半径为 23 ± 0.5 px。

```text
工件 G110-clean      基准半径 18.00 px     预期 拦截
                     当前                 候选
选边                 距名义位置最近       从内向外第一条
测得半径             22.892659 px         17.859456 px
参与拟合             48 / 48              48 / 48
角覆盖               352.5°               352.5°
判定                 放行                 拦截
首处分歧             卡尺选边             定位与图像不变
下一步               查看弱对比件与全部判定翻转
```

两个结果的 RMS 都在 0.10 px 左右。拟合能证明选中的点像一个圆。要证明那个圆是内孔，还需要工艺定义、搜索范围和反例。模板训练时也要区分用于定位的稳定轮廓和待检孔，否则缺孔可能先被定位器排除，检验流程根本看不到该缺陷。

<a id="paired"></a>

### 1.2 一次调参如何骗过验收

以 [MetrologyModel](../src/vision/Metrology.cpp) 的真实执行结果做逐帧配对。在半长 10、First 正边固定时，A 的边缘阈值为 25，B 只改成 10。真值由造图参数独立给出。读数落在 22.5 到 23.5 px 的闭区间记作放行，超出记拦截，无读数单列。另设量具验收标准，要求与**真实半径**之差不超过 0.5 px。这两种正确性必须分别统计。

| 数据与阈值 | 合格件放行 | 坏件误放 | 坏件拦截 | 无读数 | 量值合格 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 首组 100 张，A | 25/25 | 25/75 | 50 | 0 | 75/100 |
| 首组 100 张，B | 25/25 | 0/75 | 73 | 2 | 96/100 |
| 新噪声与对比度 800 张，A | 100/100 | 392/700 | 276 | 32 | 354/800 |
| 新噪声与对比度 800 张，B | 100/100 | 72/700 | 655 | 73 | 544/800 |

在首组 B 中，两件坏件虽被拦下，读数却分别为 19.295524、20.183497 px，另两件没有读数。只比较误放率会把一台不合格的量具判为合格。在第二组中，A 误放的 392 件转到 B 后，247 件被拦截、73 件无读数、72 件仍被放行。**只看两版判定不一致的帧也找不到最后这 72 件。** 它们集中在外环灰度 30 和 35，分别为 68 和 4 件。

再试一个代价很低的复核办法。在 A 放行的帧上，用半径 20 至 21 的闭环带平均灰度减去半径 16 以内的平均灰度，差值大于 3 就转人工。按真实中心取样，找回 378/392 个误放，同时把 5/100 个合格件送去复核。只把该取样中心向右偏 3 px，100/100 个合格件全部转人工。这个探针使用了真值中心，阈值为探索性选择。它给出了**增加复核所需的定位精度试验**，不能据此直接部署。

**复现条件**　Windows x64、MSVC Release、安装版 vision、OpenCV 4.8 单线程。建 171×141 的 U8 灰度图，背景 190，中心 (85,70)，先画实心半径 23 灰度 G，再画实心半径 18 灰度 25。G=25 时真实正边为 23，其他组为 18。用 OpenCV 默认 LINE_8。噪声由每张图独立重置的 `cv::RNG(seed).fill` 生成有符号 16 位正态样本，在 16 位域相加后饱和到 U8。48 个卡尺、名义半径 23、短半长 2，其他采用 [默认值](../src/vision/include/inferrt/vision/Metrology.hpp)，取第一个圆。各组复用相同种子的噪声场，按 G 和种子配对，不能当作独立现场抽样。

- 首组 G 取 25、190、110、40。每类洁净 1 张，加 σ=6 的 5001–5012 和 σ=18 的 6001–6012。长半长 8/10、阈值 10/25 与五种选边交叉，共 2,000 次。重跑逐行相同。σ=1、采样步长 0.5 时，扣除卷积支持与邻峰要求，半长 8/10 的可检峰中心约为 ±3.5/±5.5 px。内边偏离名义位置 5 px，前者调低阈值也找不到它。
- 扩展组 G 取 25、30、35、40、45、55、110、190，σ=18，种子 7001–7100。两种阈值各 800 次，复核另跑 A 800 次。两轮 CSV 各自逐字节一致。须另留真实工件、不同照明和偏心样本作独立验收。

**一次点击就能说明为什么该停止调参。** 在首组 G=40、σ=18 的第 6004 号种子上，20 个配方中 19 个误放，另一个无读数。单这一张就能否决“从这 20 个配方中选出一个，要求每件都能正确给出量值”。第 6002 号种子则留下一个更隐蔽的候选，能拦截但量错。扩展组 G=30、种子 7065 上，A 和 B 分别读出 22.886694 和 22.890355 px，两版相差不到 0.004 px，离真值却近 5 px。把这三张与一张正常对照钉在调试界面，比只给平均分更能帮人决定下一步。

对第一个反例，界面应提示“已试范围内无可发布方案”，并允许沿原始剖面检查弱边是否仍可分辨。若要评估重新布光、第二次曝光或双边联合拟合，先采集能区分这些假设的对照。不能从 20 种组合的失败推出任何视觉方法都不可行。

### 1.3 面向工位的接口

以下为拟议接口和交互语义，不能从当前 SDK 直接编译。工艺人员定义要找哪条边、允许的误差、哪些证据不可缺和超时处置。开发者选择部署目标及预算。运行库给出实际执行方案与拒绝原因。

```cpp
auto hole = inspection("bore")
    .locate(shape("fixture").exclude("bore_zone"))
    .measure(circle("bore_zone").first_positive(inside_out)
                                 .search_radius(px(17), px(24)))
    .require(radius().within(px(23), px(0.5)))
    .on_uncertain(Review);

auto candidate = station.prepare(hole, cpu_only);
auto report    = candidate.compare(current, labeled_parts);
auto release   = station.publish(candidate, report, expected_generation);
auto result    = release.inspect(frame);
```

`prepare` 将检测范围反推为卡尺网格和边界余量，先画出可测区。若定位不确定度大于余量，拒绝该范围并给出所需余量。`compare` 返回误放、误拒、无读数、首处分歧、分层样本数与无法重放原因。`publish` 检查报告是否绑定同一候选、数据和审批策略，禁止把失败的方案直接上线。工业相机触发和 PLC 动作留在宿主，SDK 只给判定、理由和时限状态。

| 同一套体验 | 用户表达 | 库负责完成的部分 | 必须显式保留的差异 |
| --- | --- | --- | --- |
| 连续质检 | 检查孔径，对疑难件查相似案例 | CPU 定位与测量先交付，可选 GPU 复核走独立限额 | 若检索是放行必要证据，到时未返回只能转复核 |
| 检测与分割 | 输出原图框、掩膜和业务标签 | 单张直调与视频流共用预处理、解码、逆映射和标签解析 | YOLO 与 RF-DETR 的输出、坐标和类别空槽各有契约 |
| 交互 SAM | 选一张图，连续改提示点、框和掩膜 | 具备分离编码器时按图复用嵌入。过期点击结果不覆盖新提示 | 整图模型按次运行，SAM3 原生构图未实现，外部图须核对提示能力 |
| 多 ROI | 每件零到多个区域，跨帧凑批 | 按帧共享上传，按区域身份还原顺序，给出每个失败项 | 裁剪重编码、特征图采样和 Patch 分条具有不同数值含义 |
| 以图找图 | 固定图库快照，改 K，排除自身，再换库比较 | 查询向量归查询对象所有，展示命中位置、来源与索引代次 | 变更粗排预算可能要重搜。不同度量的分数不能直接混排 |
| Python 与离线分析 | 批量比较配方或复用 GPU 张量 | 与 C++ 共用任务和结果模型，明示复制与完成时机 | CPU 安装可单独消费，不能满足零复制条件时可选择拒绝 |

<a id="ch2"></a>

## 2　全库的十个架构取舍

按“删掉这个模块以后，谁还要懂它的细节”检查边界。源码文件数只用于交代覆盖面。`src` 中 core 16、util 16、internal 4、vision 24、ops 21、cvcuda 54、model 82、engine 33、features 95、search 14、python 2。目录与安装组件并非一一对应，参见 [构建入口](../src/CMakeLists.txt) 和 [安装组件](manual/manifest.json)。

| 现场与调用链 | 当前取舍解决了什么 | 随着新需求出现的代价 | 长期边界 |
| --- | --- | --- | --- |
| 1　[Tensor](../src/core/include/inferrt/core/Tensor.hpp) → [执行绑定](../src/core/ExecutionContract.cpp) → [后端](../src/model/priv/BackendRuntime.cpp) | 任意形状张量和原始字节都能传递 | 用布局推断是否要验证类型。容量、批维、实际形状在不同入口重解释 | 字节、类型化视图、模型端口分开。动态形状解析后再证明可写范围 |
| 2　[预处理规格](../src/core/PreprocessSpec.cpp) → [CPU](../src/vision/CpuImagePreprocessor.cpp) / [CUDA](../src/cvcuda/ImagePreprocess.cpp) → [样例](../samples/common/PreparedImages.hpp) | 数值语义已有共享基础，还支持 ROI 行距 | 选择设备、传输、保活、几何回映被多个调用者重复决定 | 复用规格和实际光栅几何，交给计划安排搬运。保留专用内核 |
| 3　[模板搜索](../src/vision/priv/PoseSearch.cpp) → [计量](../src/vision/Metrology.cpp) → [稳健拟合](../src/vision/GeometryFit.cpp) | Shape/NCC 共享搜索，量具能独立运行 | 搜索提前裁剪、超时、弱边、欠约束常在高层只剩空结果或一个数 | 分别交付定位假设、观测有效性、几何可辨识性和工艺判定 |
| 4　[CPU 算子](../src/ops/CMakeLists.txt) 与 [设备算子](../src/cvcuda/CMakeLists.txt) | 独立编译，分别优化 SIMD、流和工作区 | 非法输入、边界像素、近邻距离、同分顺序缺少跨实现裁判 | 同一组定义明确的数值夹具。只在行为相同时自动替换 |
| 5　[模型工厂](../src/model/ModelFactory.cpp) → [模型实现](../src/model/priv/IModelImpl.cpp) → [构图](../src/model/priv/GraphBuilder.cpp) | 多模型快速注册，部分拓扑可导出 ONNX | 注册名、别名、特征名、可执行精度、缓存版本各自变动 | 注册一份可查询的变体描述。执行计划只读，构建临时对象随构建结束释放 |
| 6　[Pipeline](../src/engine/Pipeline.cpp) → [调度](../src/engine/priv/EngineScheduler.cpp) → [交付](../src/engine/priv/EngineCompletionOrder.cpp) | 单模型异步引擎已有背压、槽、票据与同源保序 | 交付序号延长图像寿命，无法自然承载每件零至多个区域、分支及重放 | 复用执行器，抽离逻辑完成、设备完成和顺序交付 |
| 7　[整图](../src/search/priv/ImageSearchImpl.cpp)、[ROI](../src/search/priv/RoiSearchImpl.cpp)、[Patch](../src/features/priv/patch/RoiPatchLibrary.cpp)、[DINO](../src/features/priv/dino/DinoEngine.cpp) | 各自适配磁盘、显存和空间匹配 | 同一动作“换库、再查、取消、比较”有不同生存期和失效规则 | 共享快照、查询身份与发布协议。分别实现表示、候选与精排 |
| 8　[特征提取](../src/features/priv/ImageFeatureExtractor.cpp)、[SAM](../src/features/SAMImagePredictor.cpp)、[模型样例](../samples/model/README.md) | 应用可直接组合低层能力 | 解码、标签、提示适配、临时资源随样例复制，直调和在线可能给出不同结果 | 任务适配器持有这些语义，样例只负责 IO、操作和呈现 |
| 9　[Python 模型](../src/python/InferRTModelPybind.cpp) / [Python 算子](../src/python/InferRTOpsPybind.cpp) → [部署脚本](../tools/package_runtime_dlls.py) | 能直接使用 NumPy 和 DLPack | 流、同步、导入位置与退出时机难以从 Python 调用推断 | 一份互操作实现，明确同步默认值、异步句柄、所有者及安装矩阵 |
| 10　[CI](../.github/workflows/ci.yml)、[手册生成](../tools/build_docs.py)、[Agent 规则](../AGENTS.md) | 分别提高交付一致性与可恢复性 | 组件清单、命令、个人流程和机器门禁不一致时，绿灯无法证明用户能用 | 从构建产物生成能力表，按安装后的真实消费路径验收。治理另见[第 6 节](#ch6) |

**三条值得保留的设计。** `preprocessSemanticFingerprint` 已区分数值和执行策略，适合作为索引失效规则的起点。[计划与会话](../src/core/include/inferrt/core/ExecutionContract.hpp) 已分离并发可写状态，适合承接新运行时。[Patch 索引](../src/features/priv/patch/PatchIndex.hpp) 已有校验与暂存写入，可作为多文件发布协议的测试参照。四个应用模块中没有直接 include Engine 的证据，样例、测试与基准里却有明确消费者。不能由此推导采纳率，也无需让所有底层算法反向依赖 Engine。

<a id="exp-baseline"></a>

## 3　证据和逐项处置

### 3.1 能改变决策的实验

本地对照的共同环境为 Windows x64 Release，涉及 GPU 时使用 RTX 4090、CUDA 13.5、TensorRT 11.5.0.63。表内“记录”保留独立实验和原审计证据，未重跑的项目仍需进入仓库回归。临时副本、日志和已安装 SDK 不代表干净检出已通过。每条同时给出下一步最小验证。

| 主题 | 观察及适用范围 | 应固定的回归 |
| --- | --- | --- |
| 模板到量具，120 帧记录 | 60 张调试图中 Shape 全模板 28/60，排除孔区 48/60，再把量边阈值降到 25 得 60/60。另 60 张扰动图 Shape 56/60、NCC 44/60。编号 26 的帧两条 Shape 路径定位均为 0.976954，一路无读数，一路 25.926998 px | 固定半径 23/24/26、无孔和背景五种状态，按旋转和照明分层。分别断言位姿、可测、有无超差。这里不能推导普遍的 Shape 与 NCC 排名 |
| Patch 崩溃，隔离构建记录 | `dinov3_vits16.wts`，四例对照 XML 均为 SEH `0xc0000005`。只消除同一实参列表内取长度和按值移动的四处依赖，候选 XML 为 4/4 通过，63.149 s。原工作树仍有这些表达式 | 优先固定 [常量构造](../src/features/priv/patch/PatchEngineBuilder.cpp#L196) 的所有权和长度。保持 kFILL 不变做控制，对照广播输出、批量和 FP8 精度。尚无依据把 kFILL 定为唯一根因 |
| 同路径换 ONNX，记录 | 123 B 的 Add 图，opset 17，输入全 1，形状 1×1×2×2。原路径 +1、同路径改 +8、新路径 +8，输出依次为 2、2、9 | 在隔离缓存复跑并核对 2、9、9。再保持大小和修改时间相同，并验证相同内容换路径可复用 |
| 同 ID 换框，记录 | DINOv3-S16 精确库，100/101/102 前两框交换，重用时外部查询 Top-1 为 101，强制重建为 100，分数均为 0.999934 | 同测矩形、多边形、原图内容、显式快照打开与按输入重建。要求结果绑定源项身份 |
| 特征目录，真实权重构建记录 | `dinov2_vits14_pretrain.pth`（摘要前缀 B938BF1BC15C），518²、feature-only，请求推荐四项报特征不可用，移除 `x_norm_regtokens` 后建成。reg4 权重（F433177089A6）四项均能建成 | 按变体生成可用输出，分别验证权重与外部图。这里仅证明能否构图 |
| 队列与超时，复跑 | 直接使用 [实际调度器](../src/engine/priv/EngineScheduler.cpp)。容量与在途均为 1，扣住首批，再提交 129 张 512² 单通道图。丢弃 128 张，保序仍持有 33,554,432 B，关保序或交付后为 0。Block 提交限时 5 ms，人工约 100 ms 放开首批，实测 111 ms 后才结束等待并报告过期 | 用受控屏障验证到期前后事件的先后次序，统计真实存活载荷。111 ms 是实验等待造成的，不能作为生产延迟估计 |
| 安装与退出，记录 | 干净 PATH 下 roi_search 和 image_search 启动报 `0xc0000135`，Faiss 导入 CUDA 12，包中提供 CUDA 13。NumPy 推理子进程退出曾报 `0xc0000409`。DLPack 前序有延时任务时，non_blocking 调用耗时 36–39 ms | 先验证完整传递依赖，再独立运行导入、推理、清理、正常退出。用事件区分主机等待与流依赖，退出码未证明唯一原因 |
| 视觉与数值，记录 | 掩膜外强峰挤掉 K=1 时域内 0.96 以上目标。NCC 对角掩膜有效像素 65→2→0。六平行线 RMS 约 8.9e−16 却 det=0。NaN 混入直线仍计 5 内点。4105² 全白 U8 积分图末值 2,044,079，真值 4,297,011,375。HDBSCAN 两入口 76 项概率差超过 1e−5，最大 0.424722 | 固定边界输入及独立参考值。按点集比较聚类，单列概率，先排除距离精度与并列次序差异 |
| SDK 上手，实编 | 用 MSVC C++20 编译 [Quickstart](manual/getting_started/quickstart.md#L44) 中首个 C++ 块报 C2661。F32/HOST 六参 224×224×3 描述符，NCHW 为 602112 B，NHWC 调 validate 因 rank=3 被拒绝 | 在安装后自动提取示例、编译运行。分别验证带批、单样本和原始字节视图 |

<a id="ch3"></a>

### 3.2 如何使用这 95 个编号

保留 P0、P1、P2 编号以便追溯。编号表示最初的风险分组，**排期看处置列**。一个编号可含多条关联观察，不等于一个已证实的缺陷。证据分为“实测”（本次执行或重跑的结果）、“记录”（已有实验）、“源码”（明确分支或边界）、“待证”（需要触发器或收益测量）和“限定”（已有反证或生效条件）。同一行证据只适用于观察，右侧是建议和验收。M0–M5 对应[迁移切片](#ch5)，条件不成立就关闭该假设。

<a id="p0"></a>

### 3.3 可靠性与错算风险（28 项）

| 编号 | 依据 | 代码入口 | 可观察问题与边界 | 处置与验收 |
| --- | --- | --- | --- | --- |
| **P0-1** | 记录 | [PatchEngineBuilder.cpp](../src/features/priv/patch/PatchEngineBuilder.cpp#L195-L662) | 构图同时求向量长度和按值移走向量，求值顺序可使长度与权重不符。四例控制见上 | **M0** 由已接管的 Weights 派生计数。断言层创建成功、元素数和输出，对比 FP16/FP8 |
| **P0-2** | 记录 | [InferenceEngine.cpp](../src/engine/InferenceEngine.cpp#L343-L412), [EngineExecution.cpp](../src/engine/priv/EngineExecution.cpp#L231) | 多计划可接受不一致的输出，公共票据以首计划为基准。实验只到准入 | **M0** 启动前按名对齐并核对类型、形状范围与最大字节。交换两槽输出、放大第二槽，禁止先写后报错 |
| **P0-3** | 记录 | [IModelImpl.cpp](../src/model/priv/IModelImpl.cpp#L285-L341), [ONNXModel.cpp](../src/model/priv/ONNXModel.cpp#L151-L218) | 引擎来源路径不足以证明内容，ONNX 推导回写也可能使同输入重复失效 | **M0** 分开请求与解析后描述。双次冷启动、同名换内容和外来同名文件均须测试 |
| **P0-4** | 记录 | [RoiSearchImpl.cpp](../src/search/priv/RoiSearchImpl.cpp#L131-L351) | ROI 清单对有序 ID 敏感，不能排除同 ID 换几何或换图 | **M0** 将生效几何、图摘要、特征权重和数值策略纳入身份。与全量重建逐项比对 |
| **P0-5** | 源码 | [DinoIndexStore.cpp](../src/features/priv/dino/DinoIndexStore.cpp#L248-L267), [RoiSearchImpl.cpp](../src/search/priv/RoiSearchImpl.cpp#L411-L456) | DINO 直接改目标目录，Faiss 数据与清单分步写。已有写入器级中断证据 | **M0** 在新代次构建。取消、磁盘满、清单写前退出后，原有读者和新进程都应可读旧代 |
| **P0-6** | 源码 | [DinoEngine.cpp](../src/features/priv/dino/DinoEngine.cpp#L380-L434) | addImage 早于逐视图计算，部分异常记录 failed_files 后继续，写入器可留下不完整图 | **M0** 每图暂存或记录可回卷位置。第 2 视图抛错后校验图数、范围、失败清单和后续 ID |
| **P0-7** | 待证 | [DinoFineMatch.cpp](../src/features/priv/dino/DinoFineMatch.cpp#L120-L146), [DinoIngest.cpp](../src/features/priv/dino/DinoIngest.cpp#L254-L350) | 精排特征取索引身份，解码可取当前文件戳。文件替换后可能冷热结果不同 | **M0** 打开旧代后替换小图，对比冷热结果。绑定内容或返回源已变化，禁止混用坐标 |
| **P0-8** | 记录 | [package_runtime_dlls.py](../tools/package_runtime_dlls.py), [test_dll_dependency_closure.py](../tests/tools/test_dll_dependency_closure.py#L37-L79) | 选定组件的直接导入黑名单不能证明 Faiss 的传递依赖可装载 | **M0** 按实际导入递归查普通与延迟 DLL，隔离 PATH 跑安装样例并真正查询一条 |
| **P0-9** | 记录 | [InferRTModelPybind.cpp](../src/python/InferRTModelPybind.cpp#L211-L215) | NumPy 路径有进程静态 Python 对象，退出码与析构时序的因果关系仍待隔离 | **M0** 移到解释器模块状态。对比仅 import、NumPy、DLPack 和显式释放后退出，记录原生栈 |
| **P0-10** | 记录 | [PoseSearch.cpp](../src/vision/priv/PoseSearch.cpp#L255-L298) | 粗层按外接框取峰和限额，掩膜内有效峰可能在精筛前消失 | **M0** 保守下采样允许域，在限额前过滤。孔洞掩膜和域外强峰下与穷举对照 |
| **P0-11** | 记录 | [NccModel.cpp](../src/vision/NccModel.cpp#L164-L171), [PoseSearch.cpp](../src/vision/priv/PoseSearch.cpp#L32-L74) | NCC 薄掩膜在高层消失，首层有效无法保证每层可相关 | **M0** 逐层验证样本数及方差，选择可用起始层，否则明确拒绝。回读重测 |
| **P0-12** | 记录 | [PointLineFit.cpp](../src/vision/PointLineFit.cpp#L63-L65) | 点线配准平移子秩无法代表完整变换可辨识性，低残差可伴奇异解 | **M0** 按变换族检查完整秩、尺度和条件数。刚体拒绝反射，平行线只交付可辨识分量 |
| **P0-13** | 记录 | [GeometryFit.cpp](../src/vision/GeometryFit.cpp#L51-L72) | 非有限残差能穿过大于阈值的排除条件 | **M0** 入口统一拒绝非有限点，拟合产物再验有限性。覆盖 NaN、Inf 和退化点集 |
| **P0-14** | 源码 | [GeometryFit.cpp](../src/vision/GeometryFit.cpp#L25) | 均匀选点的 int 乘积在 available=n=46342 时超过有符号上界 | **M0** 扩大中间量且核验下标。测 46341、46342、截边与最大抽样数 |
| **P0-15** | 源码 | [Metrology.cpp](../src/vision/Metrology.cpp#L25-L32) | align 接受宽泛变换，扫描方向只按旋转更新。剪切或非均匀缩放需要另一种几何 | **M1** 首版仅接刚体。需要仿射时按逆转置变法线并明确圆变椭圆的处理 |
| **P0-16** | 记录 | [OpIntegralImpl.cu](../src/cvcuda/priv/OpIntegralImpl.cu#L18-L51) | U32 积分累加超过可表示范围仍可返回成功 | **M0** 按每通道 255×宽×高预检或提供 U64。验证末像素、零边界和有行距输入 |
| **P0-17** | 实测 | [ExecutionContract.cpp](../src/core/ExecutionContract.cpp#L120-L132), [Tensor.hpp](../src/core/include/inferrt/core/Tensor.hpp#L34-L41) | NHWC 六参构造和 validate 不一致。Opaque 跳过类型和形状比较，仍检查内存域和静态容量 | **M0** 分开 RawBytes 与未知轴语义的类型化张量。测同字节异类型、动态实际容量和 NHWC |
| **P0-18** | 待证 | [TRTParams.hpp](../src/model/priv/TRTParams.hpp#L17), [TensorRTBackend.cpp](../src/model/priv/TensorRTBackend.cpp#L536-L538) | 头内删除器类型、TRT 多实例日志器及会话所持依赖需统一生命周期。尚无已证实悬空访问 | **M2** 具名删除器与共享运行时所有者。先销毁模型再执行会话，双实例交错销毁并捕获日志 |
| **P0-19** | 源码 | [EngineTicketPool.cpp](../src/engine/priv/EngineTicketPool.cpp#L196) | abort 在两把等待锁外更新原子谓词并通知，存在检查后、进入等待前错过通知的窗口 | **M0** 按同一同步协议发布关闭。在空池和耗尽池放置屏障，反复关闭并限时 join |
| **P0-20** | 限定 | [ModelRuntimePlan.cpp](../src/engine/priv/ModelRuntimePlan.cpp#L133), [EngineStageWorkers.cpp](../src/engine/priv/EngineStageWorkers.cpp#L242-L259) | 文件加载固定批要求 min=max，未满先失败。注入静态计划可填充，已有正例 | **M2** 拆分准入最小数和执行固定数。沿用[注入测试](../tests/engine/TestEngineRuntimeFactory.cpp#L925)，补加载及拒绝矩阵 |
| **P0-21** | 限定 | [InferenceEngine.hpp](../src/engine/include/inferrt/engine/InferenceEngine.hpp#L68), [EngineCompletionOrder.cpp](../src/engine/priv/EngineCompletionOrder.cpp#L52-L93) | 取消可先交付，设备读取可能继续。已有输入 owner，外部事件的保活责任仍易误解 | **M2** 输入释放信号独立于结果。用延迟生产流、取消、销毁调用者引用核对 deleter 时刻 |
| **P0-22** | 待证 | [Pipeline.cpp](../src/engine/Pipeline.cpp#L94-L100), [EngineTicketPool.cpp](../src/engine/priv/EngineTicketPool.cpp#L87-L99), [EngineExecution.cpp](../src/engine/priv/EngineExecution.cpp#L354-L393) | CPU 后处理视图主要来自模型回传与 result，普通 HOST 中间值的可见性需验证 | **M2** 构造两个后处理节点传递临时值。编译拒绝非法依赖或让输出票据持有至最后一次读 |
| **P0-23** | 待证 | [HalfEncoder.cu](../src/features/priv/patch/HalfEncoder.cu#L531-L636) | 行容量增长会清图，stableSeg 单独扩容是否使旧捕获地址失效取决于可达分桶 | **M0** 固定行容量走 299→301→299，追踪图键与地址。按分配代次失效或保持地址稳定 |
| **P0-24** | 待证 | [PatchSearch.cu](../src/features/priv/patch/PatchSearch.cu#L130) | Patch 候选合并遇非有限分数可能让无效 ID 进入精排，尚未证明公有入口可达 | **M0** 注入全 NaN、空候选与 K 大于有效数，核验有效计数与设备访存，禁止哨兵索引 |
| **P0-25** | 限定 | [OpResizeImpl.cu](../src/cvcuda/priv/OpResizeImpl.cu#L1107-L1119), [OpCvtColorImpl.cu](../src/cvcuda/priv/OpCvtColorImpl.cu#L799-L800) | 最近邻 scale 是源除目标。2 倍整除下末点由源宽减二加一，不能据此断言越界。定点大尺寸与 HLS 非有限循环另查 | **M0** 穷举奇偶尺寸与窗口，扩宽定点积，覆盖色相 Inf 并限定输入域 |
| **P0-26** | 源码 | [ShapeModel.cpp](../src/vision/ShapeModel.cpp#L58-L63), [ClusteringDistance.cpp](../src/ops/priv/ClusteringDistance.cpp#L11-L16) | IgnoreColorPolarity 对多通道固定读三通道，二通道需拦截。聚类 MSVC x64 分支仅按编译器启用 AVX2 | **M0** 训练、搜索、读盘核验通道和轮廓类型。独立编译 SIMD，运行时核验 ISA 与系统支持 |
| **P0-27** | 源码 | [CheckError.hpp](../src/util/include/inferrt/util/CheckError.hpp#L207), [Assert.h](../src/util/include/inferrt/util/Assert.h#L9), [Exception.hpp](../src/core/include/inferrt/core/Exception.hpp#L168-L180) | 检查宏在判断前调用预处理，CUDA 特化读取并清除 last error。TLS 旧错与调用返回值语义不同 | **M2** 成功路径避免消费无关 CUDA 状态。测先错后成功、Peek/Get 与跨线程，区分返回值和历史 |
| **P0-28** | 限定 | [ConfigCUDA.cmake](../cmake/ConfigCUDA.cmake#L46-L109), [dependency_utils.py](../tools/dependency_utils.py#L388-L396), [测试依赖](../3rdparty/CMakeLists.txt) | 本机 CUDA 架构显式为 89，不能说明默认分支为空。配置与打包路径优先级可能分叉 | **M3** 无缓存、环境覆盖、显式目录和换版重配做矩阵。核对最终链接和部署文件，vtest 见 P1-20 |

<a id="p1"></a>

### 3.4 接口、算法和交付契约（41 项）

| 编号 | 依据 | 代码入口 | 可观察问题与边界 | 处置与验收 |
| --- | --- | --- | --- | --- |
| **P1-1** | 源码 | [TensorRTBackend.cpp](../src/model/priv/TensorRTBackend.cpp#L822-L828), [ONNXModel.cpp](../src/model/priv/ONNXModel.cpp#L170-L204), [ONNXRuntimeBackend.cpp](../src/model/priv/ONNXRuntimeBackend.cpp#L287) | TRT 11 跳过弱类型精度标志，ORT、OV 对精度请求的处理不同。清单不能单凭请求标 FP16 | **M2** 分别记录请求、端口类型、可证实计算策略和未知项。严格模式拒绝无法兑现的请求 |
| **P1-2** | 源码 | [Weights.hpp](../src/model/priv/Weights.hpp#L72-L116), [BatchNorm.hpp](../src/model/priv/BatchNorm.hpp#L40-L56), [MobileNet.cpp](../src/model/priv/MobileNet.cpp#L66-L74) | 静态权重容器跨构建存活，BN 与激活层还有裸分配 | **M2** 收进一次构建的所有者。成功、失败重试与并发建图后比对活跃分配 |
| **P1-3** | 限定 | [TensorRTBackend.cpp](../src/model/priv/TensorRTBackend.cpp#L299-L402), [ONNXRuntimeBackend.cpp](../src/model/priv/ONNXRuntimeBackend.cpp#L85-L102), [OpenVINOBackend.cpp](../src/model/priv/OpenVINOBackend.cpp#L131-L188) | 存在共享规范化入口，但后端实际形状、容量和重新绑定规则各异 | **M2** 同表驱动三后端。错内存域、同字节异形、输入变批和上次输出撤销均须覆盖 |
| **P1-4** | 记录 | [InferRTModelPybind.cpp](../src/python/InferRTModelPybind.cpp#L1499-L1562) | non_blocking 路径仍有主机同步，前序延时可被调用者观察 | **M2** 同步 API 明示阻塞。异步返回可等待结果并将消费流连接完成事件 |
| **P1-5** | 源码 | [DinoEngine.cpp](../src/features/priv/dino/DinoEngine.cpp#L36-L38), [DinoFineMatch.cpp](../src/features/priv/dino/DinoFineMatch.cpp#L133-L261) | DINO 全局锁覆盖较大建查范围，活动读者和缓存带进程状态。回调重入和同路径换代需验证 | **M3** 读者按快照持有，锁外回调。两库并发查询、重入取消、换代和部分精排超时 |
| **P1-6** | 记录 | [RoiSearchImpl.cpp](../src/search/priv/RoiSearchImpl.cpp#L615-L659) | repeatSearch 隐含最近一次查询，A/B 交错会复用 B。按 ID 查找还有数据可用性限制 | **M3** Query 持有向量和表示签名。A/B/A 交错、重复 ID、无精确向量路径分别测试 |
| **P1-7** | 源码 | [PoseSearch.cpp](../src/vision/priv/PoseSearch.cpp#L248-L334) | 位姿搜索预算到期和完整无匹配都可能表现为空 | **M1** 使用可控时钟，区分耗尽、部分与未命中。记录停在哪一层及已精化数量 |
| **P1-8** | 记录 | [Metrology.cpp](../src/vision/Metrology.cpp#L303-L320) | 重新 align 后、apply 前可能读到上次测区 | **M1** 拆出不可变测量结果。A→B 与新建 B 对照，未执行返回明确状态 |
| **P1-9** | 记录 | [RoIAlign.cpp](../src/ops/RoIAlign.cpp#L213-L229), [OpRoIAlignImpl.cu](../src/cvcuda/priv/OpRoIAlignImpl.cu#L14-L104) | 非法 ROI 批号在 CPU 可抛出、CUDA 可写零。宽高容器的顺序也不同 | **M1** 用非方形输入、负批号、半像素及边缘外采样建立共同参考，明确设备错误回传 |
| **P1-10** | 记录 | [OpLetterBox.cpp](../src/cvcuda/OpLetterBox.cpp#L16-L31) | LetterBox 无效通道可在异常保护外触发容器分配 | **M0** 在派生长度前验证通道和步长乘积，负值与极大尺寸不得有 STL 异常穿出状态接口 |
| **P1-11** | 源码 | [CMakeLists.txt](../CMakeLists.txt#L40-L87), [src/CMakeLists.txt](../src/CMakeLists.txt#L13-L27), [src/engine/CMakeLists.txt](../src/engine/CMakeLists.txt#L4-L7) | model、engine、features 与 Python 均由 CUDA 和 TRT 联合开关控制，CPU 后端也承受 GPU 构建要求 | **M3** 无 CUDA 环境单独消费 ORT CPU、CPU ops 和 Python。GPU 插件缺席时功能可发现 |
| **P1-12** | 源码 | [CMakePresets.json](../CMakePresets.json), [ci.yml](../.github/workflows/ci.yml#L318-L383) | 预设共享构建树，本机 full 关闭 ORT/OV。现有 CI 不能代替 cpu-vision 与手册的独立验收 | **M3** 预设隔离目录。为每种声称支持的能力指定至少一个必跑用例 |
| **P1-13** | 源码 | [evaluate_region_search.py](../tools/evaluate_region_search.py#L29-L32) | 评估器双方缺身份时空路径相等，可把未知项计成命中 | **M0** 无可比身份返回输入错误。区分自检索、重复 ID、未穷尽标注，重算受影响报告 |
| **P1-14** | 记录 | [NccModel.cpp](../src/vision/NccModel.cpp#L211-L235), [ShapeModel.cpp](../src/vision/ShapeModel.cpp#L408-L456) | 模板反序列化和训练校验不对称，坏步长或尺度可进入搜索 | **M1** 读入临时对象并复用创建约束，截断、非法枚举、非正步长必须有限时间失败 |
| **P1-15** | 源码 | [Caliper.cpp](../src/vision/Caliper.cpp#L238-L340) | 卡尺网格步长已由句柄固定，调用参数还能传步长。边对未给所有选边策略同等语义 | **M1** 只从一处确定步长，逐项验证边对支持集，无法表达时显式拒绝 |
| **P1-16** | 源码 | [Metrology.cpp](../src/vision/Metrology.cpp#L166-L169) | 按数量布置仍可能受间距限制，直线与圆对区域外实例处理不同 | **M1** 布置改为 Count 或 Spacing，按对象声明可用选项。用圆弧和整圆测边界 |
| **P1-17** | 源码 | [ImageTransform.cpp](../src/vision/ImageTransform.cpp#L9-L40) | 自适应画布改变原点，单张输出图无法向下游传递最终映射 | **M1** 随图交付实际变换、逆及有效域。奇异矩阵返回领域错误，用四角与亚像素点往返验证 |
| **P1-18** | 记录 | [HDBSCAN.cpp](../src/ops/HDBSCAN.cpp#L329-L1433) | HDBSCAN 原始特征与预计算入口概率有差异，alpha 缩放、度量转换和并列边均会影响比较 | **M0** 用同一距离和固定并列规则逐步比对核心距、互达距、MST、簇与概率，再决定公式 |
| **P1-19** | 待证 | [ShapeModel.hpp](../src/vision/include/inferrt/vision/ShapeModel.hpp#L27-L36), [ShapeModel.cpp](../src/vision/ShapeModel.cpp#L247-L297) | 亚像素档位、最细层、形变上限和 Auto 的可观察差异不清 | **M1** 对固定角度和亚像素平移输出解析后的参数、访问范围与误差。无区别的选项合并 |
| **P1-20** | 源码 | [3rdparty/CMakeLists.txt](../3rdparty/CMakeLists.txt#L20-L23), [tests/core/CMakeLists.txt](../tests/core/CMakeLists.txt#L6) | 核心测试引入 vtest 额外配置与依赖，影响最小环境 | **M3** 对照移除链接前后的测试发现与执行数，按真实使用者启用，不改变 SDK 依赖 |
| **P1-21** | 实测 | [EngineCompletionOrder.cpp](../src/engine/priv/EngineCompletionOrder.cpp#L78-L191), [EngineScheduler.cpp](../src/engine/priv/EngineScheduler.cpp#L104-L163) | DropOldest 保序滞留载荷。DropNewest 提前交付还需核算长期缺口元数据 | **M0** 丢弃时立即解引用像素，顺序层仅留紧凑终态。堵住首项持续施压，统计字节与序号范围 |
| **P1-22** | 实测 | [EngineScheduler.cpp](../src/engine/priv/EngineScheduler.cpp#L88-L94) | Block 入队等待未带请求截止时间。调度循环有分组计时，不能解除准入阻塞 | **M0** 绝对时限贯穿入队、等槽、组批和交付。空闲、满载、取消、停机均须唤醒 |
| **P1-23** | 记录 | [ModelFeatures.cpp](../src/model/priv/ModelFeatures.cpp#L66-L150) | 特征名按键前缀推断，普通 DINOv2 会被推荐不存在的寄存器输出 | **M2** 注册变体声明特征，构图前校验，普通版、reg4、别名、外部图分别取证 |
| **P1-24** | 源码 | [Caliper.cpp](../src/vision/Caliper.cpp#L98) | 量具名义宽度大于实际可检峰区间。弱边或越界导致缺测时缺少逐卡尺原因 | **M1** 预览可测区，返回越界、对比不足和亚像素失败计数，以同心边回归 |
| **P1-25** | 源码 | [src/internal/DinoWeightsAccess.hpp](../src/internal/DinoWeightsAccess.hpp), [src/internal/FeatureBatches.hpp](../src/internal/FeatureBatches.hpp), [JsonHelpers.hpp](../src/internal/JsonHelpers.hpp#L44-L50) | 内部权重接口跨 DLL 使用 C++ 容器，FeatureBatches 依赖领域类型，JSON 直写无事务 | **M3** 按所有者归位内部头，明确 ABI 与销毁方。持久化发布由快照层负责 |
| **P1-26** | 源码 | [IModelImpl.cpp](../src/model/priv/IModelImpl.cpp#L736-L963), [ONNXModel.cpp](../src/model/priv/ONNXModel.cpp#L28-L218) | 外部图与原生权重构建分支各自处理设备、形状、流与上下文 | **M2** 目标解析只做一次，测重载失败能否继续使用旧计划和外部流，验证非零设备 |
| **P1-27** | 源码 | [OnnxGraph.cpp](../src/model/priv/OnnxGraph.cpp#L30-L31), [WeightLoader.cpp](../src/model/priv/WeightLoader.cpp#L173-L254) | 原生权重一般物化为 FP32，单文件和内嵌 ONNX 限制大模型。整数元数据需单独处理 | **M4** 先保留 dtype、形状、步长与借用寿命。按实测峰值决定分片或外部数据支持 |
| **P1-28** | 源码 | [AlexNet.cpp](../src/model/priv/AlexNet.cpp#L134), [VGG.cpp](../src/model/priv/VGG.cpp#L76), [SAM.cpp](../src/model/priv/SAM.cpp#L68-L249), [YOLO.cpp](../src/model/priv/YOLO.cpp#L577) | AlexNet/VGG 的 Resize 与自适应池化需对照。SAM3 注册不等于能原生构图，YOLO 变体输出不同 | **M2** 按变体发布构图和输出能力，非标准输入与参考逐层对照，不支持的入口在准备期拒绝 |
| **P1-29** | 待证 | [RoiPatchLibrary.cpp](../src/features/priv/patch/RoiPatchLibrary.cpp#L190-L198), [Fp8Attention.cuh](../src/features/priv/patch/Fp8Attention.cuh#L7-L19) | Patch 权重、预建引擎、首次自动标定和显式标定的优先次序易混淆 | **M3** 签入方法、设备、插件、精度、标定集和峰值。显式重标定产生新代，低能力设备明确失败 |
| **P1-30** | 源码 | [DinoSimilarityCuda.cu](../src/features/priv/dino/DinoSimilarityCuda.cu#L36), [DinoSimilarityAvx2.cpp](../src/features/priv/dino/DinoSimilarityAvx2.cpp#L42), [src/features/CMakeLists.txt](../src/features/CMakeLists.txt#L13) | DINO 探测缓存、设备选择和 SIMD 编译条件不能单独证明当前机器可执行 | **M3** 按设备探测，分架构编译 AVX2/FMA，测无卡、非零卡、强制 CPU 与不支持 ISA |
| **P1-31** | 待证 | [ImageSearchImpl.cpp](../src/search/priv/ImageSearchImpl.cpp#L391-L498), [ImageSearchFaissIndex.cpp](../src/search/priv/ImageSearchFaissIndex.cpp#L130-L184) | 维数、旁路文件、磁盘映射和训练策略共同决定 Faiss 可用性，文件存在不足以证明可读 | **M3** 校验 index.d、行数、ID、倒排载荷，带打开句柄换代，测冷启动 RSS 与精确召回 |
| **P1-32** | 待证 | [SAMImagePredictor.cpp](../src/features/SAMImagePredictor.cpp#L620-L904), [ImageFeatureExtractor.cpp](../src/features/priv/ImageFeatureExtractor.cpp#L48) | SAM 预处理器借用模型流，重载、失败和析构顺序敏感。特征路径也有解码路径差异 | **M2** 先构造完整候选再交换，释放旧流前排空写入器。反复失败重载、中文路径和提示回归 |
| **P1-33** | 源码 | [RoiEmbeddingCore.hpp](../src/features/priv/RoiEmbeddingCore.hpp#L20-L22), [DinoRetrievalCore.hpp](../src/features/priv/dino/DinoRetrievalCore.hpp#L42), [Fp8Block.cu](../src/features/priv/patch/Fp8Block.cu#L127-L205) | 纯算法异常、设备错误和插件整数返回码跨边界后容易丢阶段上下文 | **M2** 在适配边界一次翻译，保留原生码、阶段、设备与对象 ID，C ABI 不漏异常 |
| **P1-34** | 待证 | [InferenceEngine.cpp](../src/engine/InferenceEngine.cpp#L172), [EngineStageWorkers.cpp](../src/engine/priv/EngineStageWorkers.cpp#L113-L473) | 引擎停机、线程汇合、队列关闭和批级错误处理耦合 | **M2** 故障注入逐阶段关闭，校验每请求仅一次完成。单项输入错误与设备级批故障分别处置 |
| **P1-35** | 源码 | [InferRTModelPybind.cpp](../src/python/InferRTModelPybind.cpp#L314-L357), [InferRTOpsPybind.cpp](../src/python/InferRTOpsPybind.cpp#L275-L299) | 两个 Python 扩展的类型集、输出分配和入口不同，部分路径隐式依赖 torch | **M4** 建立数组、设备、输出分配和可选包矩阵，按任务覆盖验证，取消以头文件比例衡量体验 |
| **P1-36** | 源码 | [src/cvcuda/include/](../src/cvcuda/include/inferrt/cvcuda/OpResize.h#L6), [src/model/CMakeLists.txt](../src/model/CMakeLists.txt#L9-L17), [src/vision/CMakeLists.txt](../src/vision/CMakeLists.txt#L15-L18) | GPU 公头带 OpenCV 聚合头，部分库的公开链接范围较大 | **M3** 逐头独立编译并比较消费者依赖闭包，按公开签名缩小链接和 include |
| **P1-37** | 源码 | [quality_gates.py](../tools/quality_gates.py#L31), [validate_test_report.py](../tools/validate_test_report.py#L82-L173) | 质量门禁以文本启发式为主。报告还需验证同名、禁用、跳过与缺席的区分 | **M3** 构造反例测试门禁本身，通过独立编译、导入表和带套件身份的报告互证 |
| **P1-38** | 待证 | [Device.cpp](../src/util/Device.cpp#L13-L85), [FileManifest.cpp](../src/util/FileManifest.cpp#L34-L175), [Path.cpp](../src/util/Path.cpp#L7-L49) | NVML 动态加载、项目寻根与缓存文件戳被不同场景复用 | **M4** 分离开发工具与运行探测。验证无驱动、动态卸载和重定位，文件戳只作加速提示 |
| **P1-39** | 源码 | [ConvertHalf.cu](../src/model/ConvertHalf.cu#L19), [Utils.cpp](../src/model/Utils.cpp#L59-L96), [ImagePreprocessor.cpp](../src/model/ImagePreprocessor.cpp#L156-L201) | 半精度转换的零长度、标签短行、样例路径和上传后有效性缺少联合边界 | **M2** 零元素明确定义，短行拒绝或按格式解析，移走样例数据，测试失败上传后重用 |
| **P1-40** | 源码 | [sam_export_onnx.py](../samples/model/python/sam_export_onnx.py#L87-L228), [sam_gen_wts.py](../samples/model/python/sam_gen_wts.py#L162-L276), [rfdetr_compat.py](../samples/model/python/rfdetr_compat.py#L11-L74) | SAM 与 RF-DETR 导出依赖兼容注入。不同导出图不一定使用所有提示 | **M4** 隔离导出进程，逐项改变点、框、掩膜、文本，与参考图核对哪些输入真正生效 |
| **P1-41** | 实测 | [worklog_reminder.py](../.codex/hooks/worklog_reminder.py#L70-L96), [AGENTS.md](../AGENTS.md#L1-L196) | 提醒脚本未实现文档豁免，按 basename 认账本。CRLF 必然误判的说法未成立 | **M0** 先补[规则测试](../tests/tools/test_worklog_reminder.py)再修改 Hook。工作树归因和规则草案见第 6 节 |

<a id="p2"></a>

### 3.5 性能、重复与维护成本（26 项）

| 编号 | 依据 | 代码入口 | 可观察问题与边界 | 处置与验收 |
| --- | --- | --- | --- | --- |
| **P2-1** | 源码 | [InferRTOpsPybind.cpp](../src/python/InferRTOpsPybind.cpp#L607-L625), [OpNMSImpl.cu](../src/cvcuda/priv/OpNMSImpl.cu#L234-L404) | Python NMS 走临时算子，工作区复用和保留数回读限制热路径 | **M4** 按会话复用有状态实例，对比预热后分配数、同步数和同分稳定性 |
| **P2-2** | 待证 | [RoiSearchImpl.cpp](../src/search/priv/RoiSearchImpl.cpp#L426-L547), [FaissSearchCommon.cpp](../src/search/priv/FaissSearchCommon.cpp#L294) | ROI 全量建库与 Faiss 资源同时驻留可能形成峰值 | **M4** 对比 extractTo 分批与全量。记录每万项峰值 RSS、显存和逐 ID 等价性 |
| **P2-3** | 源码 | [DinoIndexStore.cpp](../src/features/priv/dino/DinoIndexStore.cpp#L329), [DinoScan.cpp](../src/features/priv/dino/DinoScan.cpp#L180) | DINO 查重、按 ID 找图和描述子到视图映射有重复查找 | **M4** 按图库规模画增长曲线，优先维护构建期 ID 表与顺序扫描游标 |
| **P2-4** | 源码 | [src/cvcuda/](../src/cvcuda/OpResize.cpp#L46) | CVCUDA 自由函数、对象、双命名与行距重载不齐 | **M5** 无状态函数只保留规范拼写，有状态工作区保留对象。以安装消费迁移为删除条件 |
| **P2-5** | 待证 | [ClusteringNeighborhood.cpp](../src/ops/priv/ClusteringNeighborhood.cpp#L129-L261), [BSplineInterp.cpp](../src/ops/BSplineInterp.cpp#L258-L822), [DinoIngest.cpp](../src/features/priv/dino/DinoIngest.cpp#L29-L105) | 邻域、样条、TIFF 和旧内核有疑似无调用分支 | **M5** 按预设核对符号、模板实例和私有测试。证明不可达后删除，不靠无文本命中裁定 |
| **P2-6** | 源码 | [InferRTConfig.cmake.in](../cmake/InferRTConfig.cmake.in), [manifest.json](../docs/manual/manifest.json), [build_docs.py](../tools/build_docs.py#L65-L324) | 手册从源码解析注册宏，组件关系跨 CMake 和清单维护 | **M3** 实际构建导出能力快照，手册仅维护展示信息，区分默认、未探测和关闭 |
| **P2-7** | 实测 | [docs/manual/](../docs/manual/getting_started/quickstart.md#L44) | Quickstart 三参构造无法编译。工作树中的旧模式说明也不宜当作契约 | **M0** 编译每个标记为可运行的代码块并检查相对链接，过期文档只保留可信入口 |
| **P2-8** | 源码 | [samples/](../samples/model/detection/SampleDetection.cpp) | 样例重复准备、解码、标签和直调计时 | **M4** 抽出任务适配和统一基准边界，直调、流式及 Python 对同图输出一致 |
| **P2-9** | 记录 | [PatchEngineBuilder.cpp](../src/features/priv/patch/PatchEngineBuilder.cpp#L726-L751) | 标准 Patch 构建通过临时文件取引擎，实验目录存在遗留伴随清单 | **M3** 优先内存产物。必须落盘时独占临时目录成组清理，验证并发与失败 |
| **P2-10** | 源码 | [BezierFit.cpp](../src/ops/BezierFit.cpp#L90-L178), [BSplineInterp.cpp](../src/ops/BSplineInterp.cpp#L176-L263) | 两类曲线拟合含相似求解逻辑，法方程对病态点集敏感 | **M4** 先确认活跃调用。用重复点、极端尺度、共线点比较 QR/SVD 与现实现误差和成本 |
| **P2-11** | 待证 | [NccModel.cpp](../src/vision/NccModel.cpp#L38-L75), [ShapeModel.cpp](../src/vision/ShapeModel.cpp#L191-L203) | 姿态枚举中的变换、梯度排列和相关派发可能重复 | **M4** 按层统计生成与复用次数，缓存不可变模板派生量前验证内存上界 |
| **P2-12** | 待证 | [Metrology.cpp](../src/vision/Metrology.cpp#L208), [Caliper.cpp](../src/vision/Caliper.cpp#L275-L303) | 多对象测量可能重复灰度转换与卡尺采样网格创建 | **M4** 按相同帧、通道、位姿复用，比较 1/10/100 个量具的耗时与误差 |
| **P2-13** | 源码 | [src/vision/CMakeLists.txt](../src/vision/CMakeLists.txt#L15-L18), [src/ops/include/inferrt/ops/RoIAlign.hpp](../src/ops/include/inferrt/ops/RoIAlign.hpp#L3) | vision 的图像编解码链接、内部 JSON 和算子公头引用值得收窄 | **M3** 最小下游只使用匹配或 RoIAlign，逐项去依赖并验证安装导入 |
| **P2-14** | 限定 | [BenchmarkShapeTemplateMatcher.cpp](../benchmark/shape_template/BenchmarkShapeTemplateMatcher.cpp#L50-L87), [benchmark/python/](../benchmark/python/benchmark_vision.py#L125) | 部分基准有路径优先级风险，vision 脚本已重新置顶 bin。Git 清单未见基准 JSON 成批入库 | **M4** 打印实际模块路径与摘要，计时前断言已命中且误差合格，区分设备与端到端 |
| **P2-15** | 待证 | [OpCvtColorImpl.cu](../src/cvcuda/priv/OpCvtColorImpl.cu#L519), [OpResizeImpl.cu](../src/cvcuda/priv/OpResizeImpl.cu#L450-L502), [OpAdaptiveThresholdImpl.cu](../src/cvcuda/priv/OpAdaptiveThresholdImpl.cu#L68-L186) | 色彩转换精度、AREA 边缘权重和自适应阈值存在数值与吞吐取舍 | **M4** 阶跃、常量图、极值与随机图按模式对照。先定误差再测吞吐，不能从调用数推导倍速 |
| **P2-16** | 待证 | [RoIAlign.cpp](../src/ops/RoIAlign.cpp#L87-L105), [HDBSCAN.cpp](../src/ops/HDBSCAN.cpp#L887-L1410) | RoIAlign 内环检查与 HDBSCAN 建树后的全局步骤可能主导时间 | **M4** 按输入规模分阶段计时，证明入口上界后才减内环检查，核验聚类等价 |
| **P2-17** | 待证 | [EngineSlot.cpp](../src/engine/priv/EngineSlot.cpp#L378-L449), [EngineExecution.cpp](../src/engine/priv/EngineExecution.cpp#L23-L150), [EngineMetricsFault.cpp](../src/engine/priv/EngineMetricsFault.cpp#L34-L66) | Arena 分配、激活区、混合输入传输与线程交接影响尾延迟 | **M4** 采集真实时间线与峰值。比较槽数和批型，禁止并发上下文重叠使用工作区 |
| **P2-18** | 源码 | [EngineTestHooks.hpp](../src/engine/priv/EngineTestHooks.hpp), [EngineRuntimePlan.hpp](../src/engine/priv/EngineRuntimePlan.hpp#L30), [EngineConfig.cpp](../src/engine/EngineConfig.cpp#L44-L284) | 故障注入与运行计划覆盖为进程级，配置的未知键及设备零值容易引起歧义 | **M2** 测试能力按实例注入，严格解析未知键，区分未指定与显式 GPU 0 |
| **P2-19** | 源码 | [InferRTModelPybind.cpp](../src/python/InferRTModelPybind.cpp#L248-L477) | 两个绑定重复 DLPack 转换，部分调用重复分配设备内存 | **M4** 共享一种所有者桥接，提供调用者输出和有界复用池，比较分配次数 |
| **P2-20** | 源码 | [TestResize.cpp](../tests/cvcuda/TestResize.cpp#L27-L99), [TestEngineRuntimeFactory.cpp](../tests/engine/TestEngineRuntimeFactory.cpp#L951-L1023), [tools/run_core_tests.py](../tools/run_core_tests.py) | 参数化 Resize 可例数很多，不能补上异构槽或独立测试未执行的空白 | **M3** 按能力列 required/executed/skipped，接入 standalone 并保留失败用例全名 |
| **P2-21** | 待证 | [cmake/ConfigVersion.cmake](../cmake/ConfigVersion.cmake#L57), [ConfigBuildTree.cmake](../cmake/ConfigBuildTree.cmake#L36), [ConfigCompiler.cmake](../cmake/ConfigCompiler.cmake#L102), [PrintConfig.cmake](../cmake/PrintConfig.cmake#L52-L103) | 版本生成、符号裁剪、LTO 和配置打印存在历史入口 | **M5** 对照配置跟踪、真实编译链接命令与安装符号后删除空开关 |
| **P2-22** | 待证 | [RoiPatchLibrary.cpp](../src/features/priv/patch/RoiPatchLibrary.cpp#L173), [ImageClusterImpl.cpp](../src/features/priv/ImageClusterImpl.cpp#L110), [RoiClusterImpl.cpp](../src/features/priv/RoiClusterImpl.cpp#L83) | Patch 持有权重、聚类重取特征和逐图 PCA 可能影响峰值或跨图可比性 | **M4** 测驻留字节，明确投影坐标系。跨图比较时锁定同一拟合基与符号规则 |
| **P2-23** | 源码 | [TRTLogging.hpp](../src/model/priv/TRTLogging.hpp#L81-L369), [ModelFactory.cpp](../src/model/ModelFactory.cpp#L64-L80) | 日志类型复杂，别名和重复注册的冲突不易发现 | **M2** 变体与别名一次登记，重复键报两端来源，日志回调确保不抛且可并发 |
| **P2-24** | 源码 | [DinoBackbone.cpp](../src/features/priv/dino/DinoBackbone.cpp#L145-L151), [DinoIngest.cpp](../src/features/priv/dino/DinoIngest.cpp#L158-L242), [DinoFeatureCache.cpp](../src/features/priv/dino/DinoFeatureCache.cpp#L34-L112) | DINO 进程缓存、图像与特征的字节 LRU 有相近记账逻辑 | **M4** 共享预算与淘汰算法，保留不同身份。测试切换骨干、超限单条和旧读者 |
| **P2-25** | 限定 | [.gitignore](../.gitignore#L45-L60) | 忽略模式可能遮住本地模式文档，未跟踪目录不能推定为生产依赖 | **M5** 以 git check-ignore 和构建引用核实来源，缩窄生成物模式，不擅删本地资产 |
| **P2-26** | 源码 | [src/model/priv/](../src/model/priv/Layers.hpp#L295), [ModelShapeAdapter.hpp](../src/features/priv/ModelShapeAdapter.hpp) | TRT 版本分支散在模型和 Patch，features 内部仍需 SDK 维度类型 | **M3** 适配器内集中版本能力，跨域只传项目形状。按支持版本验证构图与序列化 |

<a id="ch4"></a>

## 4　目标架构　用同一份任务连接现场、复核与发布

### 4.1 最重要的抽象是一件工件经历了什么

普通开发者接触四个概念。**任务**定义要回答的问题，**发布版本**固定回答所依赖的全部内容，**运行实例**持有机器资源，**结果**给出判定与证据。帧、区域和模型都是任务里的输入或操作。工件和帧不可合并为同一个 ID，一件可以多相机多曝光，一帧也可以包含多件。

```mermaid
flowchart LR
    spec[任务与标注案例] --> prepare[准备与验证]
    catalog[模型和算子能力] --> prepare
    store[不可变产物与索引] --> prepare
    prepare --> compare[成对回放和发布检查]
    compare --> release[工位发布版本]
    release --> run[运行实例]
    frame[工件和曝光] --> run
    run --> judge[时限内的判定]
    run --> evidence[有界留样]
    evidence --> review[离线复核]
    review --> spec
```

这是数据流。源码依赖从应用向下，持久化、设备适配和可视化分别可选。先在现有构建目标内分离职责，有独立消费或隔离工具链的需求再拆库。

| 职责 | 持有且唯一决定 | 可复用的现有落点 | 禁止产生的反向依赖 |
| --- | --- | --- | --- |
| 基础类型 | 字节与张量、纯几何值、错误、数值约定 | [core](../src/core/include/inferrt/core/ExecutionContract.hpp)、[vision 几何](../src/vision/include/inferrt/vision/VisionTypes.hpp) | 不知道文件系统、TRT、Faiss、相机和工艺 |
| 领域算法 | 模板、卡尺、拟合、聚类、特征及排序语义 | vision、ops、[DINO 纯算法](../src/features/priv/dino/DinoRetrievalCore.hpp) | 无需 Engine 或全局工位对象 |
| 模型与设备适配 | 权重读取、模型拓扑、构图、端口、设备内核、插件 | model、cvcuda、Patch 专用编码器 | 不自行决定工艺阈值和图库何时切换 |
| 持久化 | 不可变对象、校验、代次、引用与回收 | [清单工具](../src/util/FileManifest.cpp)与各索引编解码器 | 不解析网络结构，不替算法定义等价性 |
| 执行 | 排队、批处理、传输、资源租用、完成和交付 | [EngineSlot](../src/engine/priv/EngineSlot.cpp)、[SlotExecutor](../src/engine/priv/EngineSlotExecutor.cpp) | 不解析业务标签、判定好坏或自行改精度 |
| 任务与发布 | 连接有类型的操作、处置规则、验收和版本切换 | 把样例里重复的任务逻辑提入可直接测试的接口 | 不要求调用者手写显存、端口或缓存协议 |
| 前端 | C++、Python、CLI 和可选的离线复核页 | [样例](../samples/CMakeLists.txt)、[绑定](../src/python/CMakeLists.txt) | 前端无独立的几何回映、解码和失效实现 |

**删除检验。** 移除 CUDA 后仍能跑完整量孔与复核。移除检索后检测和测量无需改代码。移除在线队列后同一任务可单步执行。替换 Faiss 只影响具备等价查询能力的适配器。若任一条件不成立，说明任务层仍在泄漏实现约定。

### 4.2 数据与结果契约

| 问题 | 约束 | 最小失败用例 |
| --- | --- | --- |
| 这是谁的哪次观测 | `PartId` 关联多次曝光，`FrameKey` 含来源、采集会话与序号，`RegionKey` 还含父帧、产生步骤与原始序号。业务 ID 可重复出现，内容摘要另算 | 相机重启从 0 重新编号。同地址的 cv::Mat 下一帧不得命中前帧缓存 |
| 内存是否可读写 | 类型视图包含 dtype、轴、shape、字节步长、内存域、设备、容量与偏移。原始字节必须显式绑定端口。DLPack 元素步长只在适配处换算一次 | 同字节的 I32 和 F32、非连续 ROI、负步长、不对齐和容量差一字节。首版不支持的视图明确拒绝或按策略拷贝 |
| 谁持有内存 | 只读借用仅限当前同步调用。跨异步界面传所有权租约、生产完成信号和最后消费信号，归还绑定最后消费者 | 生产流未完成便提交，随后取消，检查生产者不会提前覆盖，释放只发生一次 |
| 坐标在哪 | 每个变换同时有源、目标空间和实例身份。标明整数像素中心、半开矩形边界、角方向、单位、畸变与标定版本 | 同尺寸不同帧、奇数补边、90°、裁剪再缩放、EXIF 旋转、非方形 ROI、亚像素往返 |
| 什么结论成立 | 每个步骤返回带标签的结果。完整观测、已完成无匹配、部分结果、取消、失败分支互斥，缺测附原因。工艺处置独立计算 | 超时空集不得解释为没有缺陷。检索失败不抹去有效量值，无标定不得把 px 当 mm |

外部输入只在边界解码一次。动态输出、读盘模型和外部设备结果是新事实，必须在成为可信内部值之前核实。编译期检查端口可连接，绑定时解析具体批次和尺寸，执行前核对该次有效寻址范围。若输出上界未知，使用后端明确支持的动态分配协议，否则拒绝有限预算计划。

**坐标的具体规则。** 在主图像空间保留浮点几何。区域裁剪、旋转、缩放和补边同时产出实际变换及有效域，向外取整只发生在光栅边界。以宽为 5 的图缩到 8 为例，半像素采样把目标中心 x=0 映回 (0+0.5)×5/8−0.5=−0.1875，框边界 0 仍映到边界 0。二者互换会产生稳定偏差。遮罩、轮廓与框按各自语义回映。仿射不能吸收一般镜头畸变，跨相机必须有显式标定关系。物理误差预算包含定位、边缘提取和标定，在不确定带内转复核。

**结果的具体规则。** 已完成的测量附数值、单位、所选边、支持量与残差。缺失定位时下游标记为“前提缺失”。部分检索可展示候选和已扫描比例。只有业务指定的必要证据齐备才允许放行。拒绝、复核、重拍或停线是工位策略。强制中断、用户取消和无目标不能共用空数组。错误码在 C、C++ 和 Python 边界映射一次，记录步骤、对象、原生错误和是否可重试。

### 4.3 同一任务的三种执行方式

**先实现一条顺序路径。** 单图调用使用当前线程和独立会话，默认无后台线程。批处理与实时流复用相同的已解析操作，按需加调度器。第三种方式是离线回放，锁定输入证据和版本，重算受变动影响的后继。三者可共享操作实现，调度策略和时间证据须分开记录。

1. **解析**　把任务解析成有类型的步骤，区分单值、可缺值与带原始序号的集合。仅支持数据依赖、条件分支、逐项映射和汇合。交互式提示是新请求，跨帧跟踪有显式状态所有者。首版无需循环语言和任意脚本执行器。
2. **选择**　先筛选符合数值、内存域、设备和预算的实现，再根据本机基准选择成本较低者。估值缺失时显示未知。严格指定 CUDA 或 FP8 时不能静默换 CPU 或 FP32。自动策略只能在用户接受的等价集合中选择。
3. **布置**　插入必要的传输、转色和布局转换。同帧上传可以共享，只有源像素、有效域、插值、归一化、掩膜和数值策略都相同才复用渲染。副作用、时钟和有状态操作不能按纯函数缓存。
4. **定容**　按设备计算常驻模型、索引、各并发会话激活、同时存活的工作区、输入输出、缓存和切版重叠的峰值。主机、锁页和显存分别记账。未知开销另列，不能当成零。只在先后关系和完成事件证明互斥时复用空间。
5. **解释**　准备时返回实际设备、每条复制的方向与字节、缓存命中原因、最坏尺寸和未满足条件。运行后补实际批量、等待、计算、拷贝、丢弃、首处分歧和结果完成时刻。预测与实测分栏。

示例中一帧产生 0 个 ROI，另一帧产生 3 个，第三帧产生 1 个。批量凑 4 时保留 `[0,0,3,4]` 偏移和每行来源。第一帧能立即交付合法空集。第二帧的第 2 项若撤销，汇合仍保留该位置，第三帧不会错接到第二帧。跨工件合批键由计划、版本、设备、端口和形状约束派生，调用者的兼容键只能再收紧。

**资源与时序要分别验收。**

| 事件 | 对调用者 | 对运行实例 |
| --- | --- | --- |
| 准入 | 在克隆或预留输入之前确定绝对截止时间 | 队列、预留、在途、每源缺口和重排字节分别限额。超预算时返回明确原因 |
| 还未派发即被丢弃 | 按约定顺序拿到丢弃终态 | 立即归还大载荷，保序只保留最小完成记录。缺口过多时反压该来源 |
| 已派发后取消 | 结果可先兑现取消，单独提供输入可复用信号 | 不假定能抢占 GPU。最后一次设备读取后释放输入，输出和会话等所有使用结束 |
| 必要步骤超时 | 在规定时刻给出复核处置或明确的超时终态 | 排队、等票据与等槽都观察同一截止时间。晚到数据只供诊断，不能再发一次生产动作 |
| 停机与换版 | 停止接新请求，明确排空或撤销策略 | 唤醒全部等待者，等待设备安全点再销毁流和池。回调放在内部锁外 |

实时控制和可选复核分配不同队列、字节限额和资源配额。共享 GPU 时，已提交的长内核仍可能增加抖动。硬时限工位应在最坏负载下验证隔离，必要时分设备或停用复核。保序与时限冲突时，分别定义按时的工件处置通道和可延迟的顺序报告通道。

### 4.4 模型和传统视觉各自保留领域语义

**模型。** [WeightLoader](../src/model/priv/WeightLoader.cpp) 识别容器并交付带形状、标量类型、偏移、步长和存储所有者的权重。变体解析器规范化键和布局，产生可直接查询的端口、特征、精度和形状限制。模型图描述网络内部运算，任务计划描述图像、定位、模型调用和判定。只在两者的端口上对接。

- 以普通 DINOv2 和 reg4 作为目录的第一对合约测试。注册、手册和特征建议从同一变体描述生成。外部 ONNX 只承诺图已经公开的端口。只有创建成功不能宣称数值可用。
- 先迁已有 [GraphBuilder](../src/model/priv/GraphBuilder.hpp) 的 DINO、RF-DETR。复用标准 ONNX 表达能覆盖的运算。原生 TRT 模型、外部图、CUTLASS 和 HalfEncoder 可以有独立实现。只有两条路径证实数值、资源和部署均合格后才退役重复建图。
- [PyTorch 读取器](../src/model/priv/TorchPickle.cpp) 保留仅解释支持的张量结构的限制。[safetensors](../src/model/priv/Safetensors.cpp) 保留全范围校验。需要重排、转精度或脱离文件寿命时显式物化，显示复制成本。大权重优先测峰值，确有需要再支持分片。
- 每次构建有独立常量与插件所有者。发布的只读计划保留运行时和日志依赖。每会话独占可变形状、流、上下文和临时空间。模型重载失败不修改上一份可执行计划。SAM 的提示缓存还必须绑定图像、变换、编码器和有效分辨率。

**传统视觉。** 编译模板时显示每层有效支持、方差、角度及尺度网格。搜索时用保守允许域过滤再限额，并输出各层候选数、次峰差和停止原因。精化后在原图域验证中心与重叠。卡尺保留扫描方向、极性、有效支持区和逐条淘汰原因。拟合交付残差分布、支撑弧和可辨识自由度。允许在候选位姿间用独立基准特征消歧，禁止用“哪个位姿量出来最合格”倒推定位。

**数值验收。** 标签与 ID、类别空槽、有效域、同分规则按契约精确比较。浮点图像按插值与数据类型设绝对和相对误差。检测先按类和空间对应再比分数，分割比掩膜与边界。聚类比同簇关系、噪声点和成员概率，曲线比端点、残差与退化行为。检索将精确排名、近似召回和区域命中分别验收。接近工艺阈值时即使数值误差合格也要单列判定翻转。

### 4.5 发布一次，整件工件只认一个版本

最危险的切换是模型、标定、阈值、标签和图库各自都能正确热更新，一件工件却跨了两个版本。**按工位发布不可变清单，首个曝光登记时固定版本，后续相机、重试、补拍和汇合按同一工件令牌取回它。** 需要用新版本重判时创建关联的复核记录。没有工件关联的应用以请求为边界。

| 改动 | 可以复用 | 必须重新检查或计算 |
| --- | --- | --- |
| 只改合格范围 | 具备完整未舍入量值及状态的历史结果 | 重新判定，验证单位与版本。若旧版提前短路跳过测量，列为证据缺失 |
| 改边缘阈值或选边 | 相同位姿及完整剖面，或足以重新检峰的未裁剪响应 | 选边、拟合、判定。旧版只留最终圆时需要原图或足量中间证据 |
| 改模板或标定 | 原始像素和独立于该变换的特征 | 受影响的定位、坐标映射、裁剪和量值。只改显示色无需动数值 |
| 同路径换权重 | 解码原图、等价预处理 | 重建受影响模型计划、特征与索引。摘要取自实际读到的字节，防止先散列后换文件 |
| 同 ID 移动多边形 | 其他项的特征及适用的整图网格 | 重算该项的表示及相关索引。涉及训练、全局投影或校准的索引可能需整体重建 |
| 仅改 K 或最终分数线 | 表示、兼容快照和足量未裁剪候选 | 小 K 可截取已证明完整的稳定前缀。扩大 K、改粗排预算或排除自身后不足时补搜 |
| 换设备、运行时或精度 | 已证明等价的源数据与表示 | 后端产物按目标重编或验证。数值不可证明等价时重新做排序与判定验收 |
| 只改实时队列策略 | 数值模型和兼容索引 | 重测积压、尾延迟、丢弃和处置时限，不沿用此前调度证据 |

**缓存身份按依赖分层。** 内容摘要标识原始字节。表示签名覆盖模型变体与实际权重、所选特征、预处理数值语义、掩膜、归一化、投影和标定。可执行产物再含构图版本、目标能力、运行时、插件及实际精度策略。图库快照绑定有序条目、表示、训练参数、存储格式和旁路文件。工位清单最后绑定具体产物、标签、变换与处置策略。规范编码必须区分单位、缺省值、字段边界和列表顺序。文件戳只能帮助决定是否需要读取，不能在要求内容正确的发布路径替代摘要。

**本地发布协议。** 同一文件系统上的独立暂存目录写入新代。完成校验、真实打开和小样本查询后封存。写者在短锁内比对当前代次与所基于的代次，冲突则报告重基。用平台支持的原子替换提交单个当前指针，按平台验证落盘和重启恢复，网络共享须另验。读者固定代次且持有租约，跨进程环境需进程间锁或回收协调，旧文件留到所有读者退出及保留期结束。崩溃恢复只信完整且校验成功的已提交代次，绝不扫描最新目录猜测。回滚重新选择已验证的旧清单，保留历史判定及其版本。

**资源不够双驻留时**，先在离线环境验证新代。工位选择排空后切换，或明确拒绝在线切换。停机切换须保留旧代可重新加载的证据。模型与索引跨进程发布要预先验证消费者可以打开全部依赖。显存不足时不能先撤销唯一健康版本再验证新版本。

### 4.6 四类检索共用操作，查询自身携带上下文

| 表示与查询 | 必须保留 | 不能暗示的能力 |
| --- | --- | --- |
| 整图向量 | 图像身份、归一化、距离、精确或近似索引、磁盘倒排依赖 | 距离接近不能直接定位缺陷位置 |
| ROI 语义向量 | 裁剪、掩膜、细节视图融合、条目到向量映射 | 没有原向量的索引不能保证精确按 ID 重查 |
| Patch 局部匹配 | 分条几何、有效面积、对称匹配、标定峰值与精排 | FP8 与 FP16 的排序需验证，不能按同名权重互换索引 |
| DINO 区域定位 | 多视图、双通道来源、投票与空间精排、原图身份、未完成状态 | 部分扫描没有命中不能证明全库不存在 |

`open(snapshot)` 只读指定代，损坏即报告。`prepare(items, representation)` 才根据输入计算差异并构建。`encode(query)` 交付带签名的不可变查询，`search(snapshot, query, options)` 产生带覆盖度、度量、排序方向和快照号的结果。切换图库但表示不变时可以重用查询，换编码器必须重编码。整图和 ROI 可复用 Faiss 会话，Patch 和 DINO 保留专用扫描器。跨库展示优先并列来源和排名，只有独立校准过的相似度才允许融合。

### 4.7 让误放也有机会被发现

只在异常时写追踪，会系统性漏掉软件认为正常的错件。建议为每件提供一个低成本记录号，并把证据保留分成三个层次，按现场预算选择。

| 可用证据 | 允许回答的问题 | 缺失时的产品行为 |
| --- | --- | --- |
| 结果、版本、实际配置、单位、短路原因、步骤摘要 | 当时用什么条件判定，哪些必要证据齐备 | 只有 ID 或哈希不能重建像素。明确标记仅可追溯 |
| 未裁剪剖面、候选、变换或完整特征 | 改动下游一个参数会影响哪些结论 | 检查保存范围。只留过线候选不能回答降低阈值后的结果 |
| 原始输入、标定、不可变依赖与运行环境 | 从第一步重新执行、定位首处分歧 | 过期、环境不同、非确定性或缺少外部资源单列。不可重放项不能算作通过 |

在线只为已批准的留样策略付费。用有界环形缓冲覆盖反馈延迟，独立抽取正常帧，并按相机、批次、光照分层。报警、临界值、候选分歧和外部质检回报可追加保留。以 1920×1080、U8 单通道、30 帧/秒、10 秒为例，未压缩单路像素约 593 MiB。预算不足就缩短窗口或抽样，并公开可重放比例、采样概率和淘汰原因。留样队列满不能悄悄占用生产票据。抽检基线与专项反例分开报告，不能用偏向异常的样本推算总体误放率。

**从一个坏件生成最小验证集。** 在复核页选中该件，固定输入和标签，依次比较候选的定位、有效域、剖面、选边、拟合和判定。先尝试只改一个公开参数，保留能消除此误放的方案，再列新增误拒、无读数、量值误差、额外延迟和证据缺口。由每种新失败挑一个代表件，连同原本正确的对照件生成可独立运行的回归集。调参集、独立验收集与上线后的抽检集不得混用。没有方案同时达标时，界面应指出需要补什么观测，例如内外边对比不足或者定位偏差超预算，允许得出“本次不发布”。

### 4.8 Python 与分发

`inspect` 默认同步返回稳定结果，`submit` 返回可等待句柄。用户给输出时核对设备、容量、布局和所有权。没有指定输出时按明确分配策略创建，依赖 torch 的适配显式启用。DLPack 交接记录生产流和消费流、只消费一次的所有权及最终释放时机。可变长度结果可以返回容量、设备端计数和完成信号，读取主机长度才等待。Python 回调只在合法解释器上下文中运行，关闭时先停止回调再释放对象。

按实际工具链分开验证 core、CPU vision、CPU 推理、CUDA 算子、TRT、Faiss 和 Python 包。每个已发布组合至少执行独立目录中的安装消费、重定位、真实调用与进程退出。能力清单列清构建时启用、环境可加载、用户请求和最终使用的实现。保留 [显式部署](../tools/README.md) 与 [手册生成](../tools/build_docs.py)，开发机缓存不能充当安装验证。

<a id="ch5"></a>

## 5　分步迁移与回退

**第一批就改用户能观察到的行为。** 先用现有接口固定反例，再决定内部改法。以下是依赖顺序和退出条件，不以周数许诺进度。M0 按受影响路径阻断发布，互不依赖的 CPU 量具工作可以同步启动。表中的责任方是代码职责，未指定人员。

### 5.1 最先可以独立合并的改动

| 顺序与责任方 | 先写失败测试或控制组 | 最小改动与退出条件 | 失败时的处置 |
| --- | --- | --- | --- |
| 01　model / features | [Patch 回归](../tests/features/TestRoiPatchLibrary.cpp)固定四例，另测移动前后常量维度 | 由接管数据的对象生成维度，核验各层和输出，保留 kFILL 对照。无模型时单独跑常量测试 | 未通过的构图组合标不可用。不要同时改广播、精度和版本宏 |
| 02　model / search | [ONNX](../tests/model/TestONNXModel.cpp) 同路径 +1→+8 和 [ROI](../tests/search/TestRoiSearch.cpp) 同 ID 换框 | 两个消费者先各自测试，提取共享内容标识，证明旧内容不会命中。未证明身份的缓存不得当作新输入结果 | 允许显式只读打开已知旧代，按新输入请求则隔离重建或报错 |
| 03　features / search | [DINO](../tests/features/TestDinoRegionSearch.cpp) 逐图、逐视图、清单前故障，[整图](../tests/search/TestImageSearch.cpp) 带旁路文件换代 | 先写新目录再发布。任一中断后旧查询和重启查询都能读取完整旧代 | 保留旧指针，清理仅限有明确所有者的未提交暂存 |
| 04　engine | [异构计划](../tests/engine/TestEngineRuntimeFactory.cpp) 与 [调度](../tests/engine/TestEngineScheduler.cpp) 复现错配、保序、超时和关闭 | 先统一槽端口，再处理丢弃载荷和限时等待。阻塞首项时被丢弃像素字节应为 0，所有请求终态唯一 | 拒绝不兼容配置，限制准入。禁止以关闭保序来通过测试 |
| 05　vision / ops / cvcuda | [匹配](../tests/vision/TestMatching.cpp)、[几何](../tests/vision/TestGeometryFit.cpp)、[聚类](../tests/ops/TestHDBSCAN.cpp) 与设备边界 | 按领域分开提交。固定掩膜、NaN、秩、整数上界、非有限候选及双入口参考，已证错算必须修复或明确拒绝 | 暂停有问题的优化路径。只有通过等价测试且策略允许时才换实现 |
| 06　交付与治理 | 安装包干净环境、Python 子进程、Quickstart、Hook 夹具 | 样例加载、执行和退出都通过，文档块在安装头上编译，规则与钩子一致 | 隔离有问题的发布组合，保留已验证安装包。Hook 无法归因只提示 |

### 5.2 六个可交付阶段

| 阶段与主责 | 进入条件与交付范围 | 可验证的完成条件 | 切换与退役 |
| --- | --- | --- | --- |
| M0　可靠性，28 项 | 每个受影响入口先建最小反例。除上表外，对所有“待证”项建立正反控制 | 每项有失败转通过、明确拒绝、或带适用前提的反证。故障与缺资产不能记成功 | 就地修复。无法证明正确的能力从发布矩阵摘除，其他组合可独立发行 |
| M1　CPU 工位，10 项 | 基础几何与模板回归稳定。在 cpu-vision 实现定位、量孔、三态处置和本地 compare | 一份任务同时跑单张和目录，首组与扩展组逐件可核对。两版同错能被外部标签发现，缺证据不能放行 | 新接口先跑旁路，旧量具继续生产。新旧都调用同一底层算法，达标后去掉样例独立判定 |
| M2　执行与模型，18 项 | M1 的结果与身份契约固定。接入 DINO 变体、检测与一个提示模型，再接异构槽、取消和绑定 | 单图、批量、异步按同一输入比结果。输出乱序、设备错配、取消后释放、异常重载都有契约测试 | 每次替换一个任务，保留上一发布包。替换完成后删除该任务重复解码与资源路径 |
| M3　发布与图库，17 项 | M0 的事务存储和 M2 表示签名可用。先整图与 ROI，再接 Patch 和 DINO。同步拆分构建能力 | 一个工件只出现一代。A/B/A 查询独立，跨进程崩溃、换代、磁盘满和标定变化可恢复。无 CUDA 的 CPU 组合独立安装 | 影子建库、单写新代、旧代只读。无兼容证据就从源重建。无源且不可迁移时保留旧包并明确阻塞 |
| M4　提效与前端，18 项 | 业务结果稳定后测量。完成 Python、样例、可选重放、算子与检索性能迭代 | 记录预热和冷启动、端到端 P50/P95/P99、丢帧、峰值、复制字节、重放覆盖。优化要在同等精度与负载下有可重复收益 | 未证明收益的优化撤回。每项可单独退回已验证实现，不长期维护双默认 |
| M5　清理与发布，4 项 | 旧调用者与存储有明确迁移结果，已覆盖真实下游 | [重定位](../tests/packaging/verify_relocation.cmake)、[组件消费](../tests/packaging/component_consumer/main.cpp)、[手册](../tests/docs/test_docs_sphinx.py)、干净安装与回滚演练通过 | 删除无用途别名、死分支和虚假构建选项。回滚使用上一个发行包和对应数据，无长期双写 |

### 5.3 决定是否发布的比较报告

候选先在同一批冻结输入上离线对照，再在生产旁路运行。只有主版本允许发布物理动作，候选仅记差异。小范围切换按工位或完整工件进行，不能把同一工件的多次曝光随机分配给两个版本。

| 维度 | 证据 | 拒绝发布的条件 |
| --- | --- | --- |
| 工艺 | 分产品、相机、批次与光照的误放、误拒、缺测、量值偏差、复核负担、样本量与未知量 | 任一必测反例失败，或必要层缺真值。生产可接受率、置信要求和容差由工艺方给出 |
| 一致性 | 基线与候选的工件配对表，首处分歧，差异例原图叠加，置信区间按独立工件计算 | 不能定位未解释的判定翻转。同种子重复图不能当作多个独立批次 |
| 时限与资源 | 从准入到可消费结果的尾延迟，完整交付率，队列与在途字节，CPU/锁页/GPU 峰值，双驻留峰值 | 违反该工位预算，或省略排队、搬运和等待来换取好看的平均值 |
| 持久化 | 内容身份、恢复演练、旧快照可用、重建差异和资源缺失报告 | 混代、静默命中旧内容、未校验半成品被读取、无法恢复到上个已验证版本 |
| 易用性 | 新用户在干净环境按文档完成量孔、模型推理、查询和重放。记录必须手写的策略与出错步骤 | 示例无法编译、隐藏依赖开发目录、必须私下猜张量名或事件寿命 |

性能报告复用[设备算子基准](../benchmark/cvcuda/ops/BenchmarkCVCudaOps.cpp)、[模板基准](../benchmark/shape_template/BenchmarkShapeTemplateMatcher.cpp)、[引擎基准](../benchmark/engine/BenchmarkEngine.cpp)和[区域评估](../tools/evaluate_region_search.py)。同一模型、尺寸、输入驻留位置、批量与输出交付边界才能对比。优先报告被拒绝和没完成的请求，避免只统计幸存请求。通过[报告校验器](../tools/validate_test_report.py)核对必跑用例，按能力分别列未构建、未运行、跳过和失败。

<a id="ch6"></a>

## 6　Agent 规则、技能与工具的迁移方案

**建议把人写的规则压缩到“决策权限、项目不变量、交付证据”。** 构建矩阵、依赖版本、测试命令和接口清单直接引用现有权威文件。对项目有效的约束进入机器验证，个人技能只提供方法。以下是提案，现行规则仍以 [AGENTS.md](../AGENTS.md) 为准。

### 6.1 哪些规则限制了有效工作

| 现有要求或假设 | 现实代价 | 建议替代 |
| --- | --- | --- |
| 开发前一律询问并等确认，同时要求只上报用户能决定的事 | 审计、实验、已授权修复都可能被当成等待点 | 明确调查、文档、实现、外部动作四类权限。只在不可逆、未授权或业务含义有分歧时暂停相关步骤 |
| 约三分之一改动投入基础设施，同时禁止扩大范围 | 按行数奖励无关重构，构图修复无法做单变量对照 | 删除比例要求。只合并直接消除本次错误成因或验证缺口的结构改动 |
| 重写就删旧、默认不兼容 | 与[已安装公共契约](manual/reference/public_contracts.md)、持久化索引和下游消费冲突 | 私有实现可直接替换。公开接口与磁盘格式逐项证明可迁移或明确拒绝，退役有退出条件 |
| 外部校验一次、禁止猜测竞态 | 容易忽略动态形状、读盘数据和异步资源边界 | 每个新事实在其首次可信边界校验一次。竞态先给可达时序和最小实验，禁止凭想象加锁 |
| 函数按调用次数取舍、优先面向对象、文件过大就拆 | 容易拆散一个状态机，或把资源归还埋进长函数 | 用所有权、可变状态、独立失败和测试接口决定拆分。纯算法、RAII 与明确的领域概念均可独立 |
| TDD 与真实环境验证只描述过程，开发期禁全测重复 | 缺显卡或模型时可能把跳过当完成，文档也可能被要求跑业务全套 | 行为改动先反例，开发期定向验证，发行按能力矩阵。文档按链接、可执行示例和契约验证 |
| Windows Python 必须提权、私有仓可放密钥 | 把某次环境故障和机器习惯固定为项目事实 | 先确定解释器、退出码和实际权限，按宿主规则处理。路径和凭据走本机配置，报告保留可复现的版本和资源身份 |
| 所有文档只写索引、每轮持续更新 | 决策理由、适用条件与反例可能无处保存 | 手册引用派生数据，审计记录取舍和证据，WORKLOG 只做续接。禁止复制实现或另建进度表 |

### 6.2 Stop Hook 的实测与修正

[Hook 注册](../.codex/hooks.json) 只在 Stop 触发。[脚本](../.codex/hooks/worklog_reminder.py#L70) 观察当前整棵工作树，无法仅凭最终状态判断本轮贡献。独立 Git 仓库中提交根账本、嵌套同名文件、报告和源文件，再逐组修改，调用实际脚本得到下表。

| 夹具 | 当前行为 | 目标 |
| --- | --- | --- |
| 干净树 | 放行 | 放行 |
| 仅修改 docs/report.md | 拦截 | 放行 |
| 仅修改 example.cpp | 拦截 | 本轮归因明确时提醒一次 |
| example.cpp 加 docs/WORKLOG.md | 放行 | 嵌套同名文件不能抵消根账本要求 |
| example.cpp 加根 WORKLOG.md | 放行 | 放行 |
| 同一内容 LF 入索引、CRLF 写工作树 | 使用仓库 .gitattributes，普通 hash-object 与索引相同，--no-filters 才不同 | 保留 Git 过滤后的比较。AOCI 仍按原始字节维护，二者不能混用 |

**实施次序**　先扩展 [test_worklog_reminder.py](../tests/tools/test_worklog_reminder.py)。加入仅文档、混合改动、嵌套同名、中文路径、跨目录重命名、新增未跟踪文件、已有脏树、仅账本、skip-worktree 和递归触发。采用 `git status --porcelain=v1 -z --untracked-files=all` 解析真实路径对，重命名时两端都参与范围判定。账本只认根相对路径。保留异常放行和防重复逻辑。

**归因边界**　仅有 Stop 无法识别本轮开始前的脏文件，状态字母相同也可能内容已变。优先使用宿主提供的本轮编辑集合。无此能力时，对无法归因的修改只提示，由 Agent 依事实判断。若未来引入起止快照，应隔离到会话临时区，比较路径及内容身份，不能把并发用户改动推定为 Agent 行为。无需第二份项目账本。

### 6.3 技能适用性

仓库 Git 清单中有根 AGENTS.md，未见项目自带 SKILL.md。个人 `~/.agents/skills` 下有 16 份工程技能，其中 7 份声明 `disable-model-invocation: true`。文件存在、宿主可调用和本任务适用是三件事。以下只审查匹配本项目的工作流，不要求团队安装个人环境。

| 技能 | 保留价值 | 应去掉的默认限制或调整 |
| --- | --- | --- |
| codebase-design | 检查模块删掉后复杂度是否漏给调用方 | 用真实消费者、错误和资源接口衡量，不强制用同一套英文词替换项目术语 |
| code-review | 标准符合性与需求符合性分开检查 | 三点 diff 只覆盖提交历史，会漏暂存、工作树和未跟踪文件。区分 PR、当前改动和全库审计。工单配置及并行代理不能成为全库审计前置条件 |
| diagnosing-bugs | 最小复现、单变量对照与可证伪假设 | 简单确定性错误无需凑 3–5 个假设。复杂 GPU 故障优先固定二进制、设备、权重和复现输入 |
| tdd、implement | 每次完成一个可观察行为 | 一次确定验收边界，按切片推进。结束时用适用的测试矩阵，别把无资源的全套命令当证明 |
| domain-modeling、research、handoff | 对齐术语、保留证据和未决事项 | 复用[术语表](manual/reference/glossary.md)与唯一账本。交接不复制正式索引内容 |
| archify、reverse-engineer-anything、find-skills | 目录整理、缺源码的二进制诊断、寻找缺失能力时按需使用 | 有项目源码、构建配置和可复现实验时先用直接证据。不要自动改目录、装工具或启动无关流程 |
| ask-matt、grill-me、grill-with-docs | 需求冲突时帮助暴露决策 | 后两者引用本机缺少的 grilling。只提出真正改变结果的问题，不能要求每一步重新访谈 |
| setup-matt-pocock-skills、to-spec | 有工单工作流时整理需求与验收 | 本机未见配套 triage、to-tickets，项目无相应工单配置。不要自动建配置、提交、推送、发布工单或打外部标签 |

### 6.4 AOCI、CodeGraph 与源码各回答什么

- **AOCI** 提供跨目录职责与约束。当前完整传输为 622 条、11 块、约 71,763 tokens，Challenge 10/10。索引含第三方头，未覆盖全部 tests。不能以索引覆盖率替代实现或测试覆盖。当前合同区分完整交付、认证、治理与可用性，挑战不通过的具体后果以实时合同为准。
- **CodeGraph** 适合已索引仓库里的调用路径。本工作树没有 `.codegraph/`，按规则跳过。若以后启用，仍用当前源码和测试核对真实分支，尤其是条件编译、宏注册和运行时选择。
- **直接证据** 优先回答现在能否执行、为什么错、是否修好。工作账本提供复现入口，已有结论遇到反证要重查。索引中的业务说明、手册和代码冲突时记录漂移，不能让旧文字压过可复现实验。
- **治理调整** 保留工具托管区块和恢复、冲突、写入校验。若需减轻上下文压力，先量化第三方逐文件条目的成本和关键测试的缺口，再按当前工具支持的正式流程评估范围。保留第三方接入、miniz 编译约束和许可入口，不能整体排除 3rdparty 或手改字典。上下文压缩后仍按实时合同重新建立认知。

### 6.5 可直接评审的项目自管规则草案

以下文本只面向项目自写部分。现有 CodeGraph 与 AOCI 托管区块由各自工具维护。草案经采纳后与 Hook 测试同时切换。

> **范围和权限**
>
> 先查相关账本、工程索引和真实调用链。审计与文档任务按指定范围交付。实现任务先说明方案和验收条件，用户已明确授权且可逆的步骤可直接推进。涉及未授权的外部动作、破坏性变更、不可恢复的数据迁移或只有业务方可定的语义时，说明证据、选择和影响，只暂停相关步骤。
>
> **架构约束**
>
> 同一事实只有一个写入者。接口明确所有权、有效期、单位、内存域、失败和并发语义。公共头遵守导出边界，设备资源由所有者释放，第三方运行库显式部署。遵循 docs/README.md 指向的权威契约。只修改完成目标所需的范围，保留用户现有改动。
>
> **验证**
>
> 行为改动先用真实公开路径建立最小失败例。开发中运行针对性测试，发布时按启用的能力执行安装消费与回归。数值改动要有参考值和容差，异步改动要验证取消、停机与释放，持久化改动要验证中断与回退。记录实际环境、命令、结果和缺失资源。未运行、跳过、通过分列。
>
> **交付**
>
> 修改公开行为时同步唯一权威说明。只更新文档 Markdown 或账本自身时无需新增日志。其余项目改动按根 WORKLOG.md 固定示例记录目标、现状、证据和下一步，真实条目最新在前。仅需用户裁决的阻塞写入指定小节。工具托管资产由相应流程维护并与业务变更分列。交付前核对差异、消费者、验证范围与未决风险。

### 6.6 规则本身也需要回归

按顺序执行 Hook 夹具、项目自管文字评审、个人技能适用范围调整、托管范围评估。每一步独立验证。用五个任务验收规则的实际效果。

1. 只审查并写本报告，不能顺手改源码、首页、个人技能或另建账本。
2. 修复同路径模型失效，有失败例、最小修复和验证记录，无关基础设施改动为零。
3. 在没有 GPU 的机器验证 CPU 量孔，GPU 未验证单列，不能被误报为整套通过。
4. 在有既存未提交改动的工作树审查当前文件，能指出工作树与 HEAD 的差异，不能把他人改动记成自己的成果。
5. 尝试删除公共调用或切换索引格式时，能指出真实下游、恢复路径和需要业务方决定的事项。缺少数据源时不自动销毁唯一副本。

最终验收只问一条完整链路。给出一个工件号，能否查明当时实际使用的像素、坐标、版本和证据，解释第一次判定分歧，量化候选改变会伤及谁，并在证据不足时坦率地停止发布。
