(guides-dino-region-search)=
# DINO 区域检索指南

`irt::features::DinoRegionSearch` 使用冻结 DINO 骨干（不微调、不训练），在未标注图库中检索与查询 ROI 外观及局部结构相似的目标区域。索引采用独立紧凑二进制阵列存储（与 `index.json` 契约绑定），**不依赖 Faiss**。

![DinoRegionSearch 离线建库与双通道粗排 + 原图稀疏精匹配流水线](../_images/dino_region_pipeline.svg)

## 一次编码，查多个图库

假设图库已经用同一份配置建好，每个图库用自己的 ID 表解析候选原图。下面的 `paths_a` 和 `paths_b` 是以图像 ID 为键、文件路径为值的映射。

```cpp
#include <inferrt/features/DinoRegionSearch.hpp>
#include <opencv2/imgcodecs.hpp>

using namespace irt::features;
DinoRegionSearchConfig config;
config.model.weights_file = "dinov3_vits16.wts";
DinoRegionSearch session(config);
auto query = session.encode(cv::imread("shape2.jpg"),
                           DinoSearchRoi{true, false, {950, 76, 1408, 237}});

DinoSearchOptions options;
options.top_k = 5;
session.loadIndex("gallery-a");
options.image_resolver = [&](int64_t id) { return paths_a.at(id); };
auto a = session.search(query, options);

session.loadIndex("gallery-b");
options.image_resolver = [&](int64_t id) { return paths_b.at(id); };
auto b = session.search(query, options);
```

`encode` 同步借用 BGR `CV_8UC3`，可在打开图库前调用。查询持有多尺度特征，启用复核时还持有紧裁描述和符合条件的矩形轮廓模板，可脱离图像和编码器。换库后结果 ID、白名单和源图排除都按目标库解释。复用查询不会重新编码查询图，候选定位和复核仍可能执行模型。若只查一次，已有路径请求可直接交给 `session.search(request)`。

每个会话固定模型，首次编码或载入时加载。每次成功 `loadIndex` 都取得当时的索引版本并创建两份独立的 LRU 缓存，解码图与候选网格各限 256 MiB。调用方串行换库，可并发搜索。一次查询从首次回调前就持有同一版本，换库失败仍可查旧库。进度回调可以发起另一次查询。并发时请给每次调用传入匹配的解析器，并保持会话和回调捕获的对象存活到返回。

## 兼容性与迁移

- 升级后重新编译调用程序。保留旧索引和对应 SDK，在新目录重建并核对结果后切换。没有权重摘要的旧版索引仍能读取摘要，不能直接用于新会话。
- `needsRebuild` 会读取权重内容，文件缺失时返回 `true`。权重内容、版本 ID、运行目标、精度、预处理后端以及建库几何和描述子配置参与兼容检查。更换权重须创建新会话。查询复用还要求编码器签名、查询特征设置、诊断设置和是否启用紧裁复核一致。
- 图片可更换路径。每次查询首次使用某张候选图时读取文件字节，与建库时的长度和 FNV-1a 摘要比对，缓存命中也要读取。解析失败或内容改变会跳过该候选并返回 `Incomplete`。请保留原始文件，更新图库时一并重建。摘要用于识别意外变化，不能鉴别恶意篡改。
- 静态 `search` 使用临时会话，时限包含打开索引和模型加载。实例搜索的时限从本次搜索开始，预先执行的 `loadIndex`、`encode` 单独计时。取消和超时均在检查点生效，不能中断已提交的 GPU 任务。查询取消返回 `Cancelled`，超时返回 `TimedOut`，建库取消仍抛出 `INVALID_OPERATION`。仅完整查询可以判定无匹配。

## 发布与恢复

将索引根目录传给 `loadIndex`，不要直接打开代目录。一次成功的建库会创建一个 `gen-dino-…` 目录，写入 `index.json`、八个数组文件和 `checksums.json`。发布前重新打开候选版本，逐文件核对摘要和结构，最后原子切换 `CURRENT`。如果另一位写入者已更新版本，本次提交抛出 `INVALID_OPERATION`。先确认新版本是否满足需要，再决定是否重建。

加载新版本会流式读完整个载荷核对摘要，开库时间随库大小增长。已载入的会话可复用，不会为每次检索重扫整库。请保持已发布文件只读。快速检查 `readIndexSummary` 只解析元数据，`needsRebuild` 比较配置和权重，二者都不能替代完整载入。

根目录的 `LOCK` 协调读写进程。每个读者或在建版本持有自己的 `LEASE`。重试建库时会先尝试回收中断留下的无主候选，具体条件见[检索手册](../components/search.md)。成功发布后保留当前版、上一版和仍在使用的版本，尝试回收更早的闲置代。旧数字目录、平铺库及混入其他文件的目录保留原状。升级时请停用旧版写入程序，复制或备份整个根目录。

如果新版 `CURRENT` 丢失或指向尚未提交的代，停止写入，先备份现场，再从已验证的完整备份恢复或另目录重建。不要根据修改时间选择代目录。协议依赖本地文件锁与同卷原子替换，异常退出验证不代表物理断电测试。

## 静态入口

| 入口 | 职责 | 关键行为 |
| --- | --- | --- |
| `readIndexSummary(index_root)` | 读取 `index.json` 摘要 | 不加载模型或向量数组；区分“元数据缺失”与“JSON 解析失败”。 |
| `needsRebuild(index_root, config)` | 校验索引兼容性 | 仅比对影响建库特征空间的硬参数；调整动态阈值/Top-K 参数无需重建。 |
| `build(items_or_dir, config, index_root, ...)` | 图库建库 | 支持显式 `DinoImageItem`（外部 `int64_t image_id`）或目录扫描；默认 `allow_partial_failures=true` 时局部出错返回 `ready_with_errors=true`，设为 `false`（如 `RegionGallery::build`）时任一图像失败即中止并保留旧代。 |
| `search(index_root, request, config, ...)` | 区域检索 | 返回候选框、分数、状态（`Completed`/`Incomplete`/`TimedOut`/`Cancelled`/`Failed`）与决策（`RankedOnly`/`Matches`/`NoMatch`）。 |
| `releaseRuntime(...)` | 旧调用兼容 | 不再执行清理。销毁会话即可释放它所持的资源。 |

## 坐标与几何契约

- 所有对外坐标均基于 **EXIF 已应用的 canonical image**，采用浮点半开区间 `[x0, y0, x1, y1)`。
- 每条请求只能提供 `bbox` 或 `polygon` 二者之一；自交、零面积或超出图像边界（容差 `1e-4`）一律报错拒绝。
- 多边形与旋转/细长区域均按 patch 精确覆盖面积比例加权，而非简单中心落点采样。

## 双通道粗排与精定位流程

1. **多尺度视图规划 (`DinoViewPlanner`)**：建库时生成整图与带重叠率的去重分片，保留原图到模型输入的精确仿射矩阵（无逐级取整误差）。
2. **双通道特征生成**：
   - **区域通道**：多尺度滑窗加权池化区域描述子；
   - **局部通道**：基于**原始 FP32 特征距组内全部原始 patch 的最大欧氏距离**驱动的四叉树局部代表节点；
   - **降维与量化**：固定种子 `20260915U` 的 Hadamard 确定性降维 + 对称 INT8 量化。
3. **分块扫描与姿态投票**：
   - `scan_backend` 显式选择 `DinoScanBackend::Cpu`（AVX2）或 `DinoScanBackend::Cuda`，**CUDA 不可用时直接抛出 `ERROR_DEVICE`，绝不静默回退 CPU**。
   - 区域通道与局部通道各按 `coarse_k / 2` 配额轮流融合（重叠去重不耗配额，保留双向 provenance）。
4. **原维稀疏定位与 4x4 紧裁复核**：
   - 按候选原图延迟解码并经过 `SparseMatcher`（3x3 邻域最大值 + 81 邻域连续微调）精定位；
   - `DinoExclusion::Roi` 只对 `query_image_id` 指定的源图生效。粗选窗口提供上下文，可以覆盖样本。精定位时，中心位于样本半开包围框内或与其 IoU 达到 0.5 的框不参与峰值竞争和复核。`DinoExclusion::Image` 在扫描时跳过整张源图。
   - 对矩形样本，若 `fine_verify_k` 至少为 2，可补充旋转候选。编码时统一选择模板和查询图的缩小比例，使轮廓模板最长边不超过 96 像素、缩放后查询图最长边不超过编码器边长的两倍。跨图搜索复用该比例。原始模板或按该比例缩放后的目标图最长边超过编码器边长的两倍时，仅使用稀疏定位。多边形样本、缩放后短边不足 8 像素或轮廓不足时也只用稀疏定位。
   - 同一张图可以补充多个旋转目标。每个框的中心须落在至少一个粗选窗口内，轮廓分数至少为 0.5，默认要求转角绝对值至少为 45°。同一姿态落在重叠窗口内只占一个名额。旋转候选按轮廓分数独立选取，总数不超过 `fine_peaks_per_candidate` 和复核预算的一半，向下取整。其 `template_similarity` 记录轮廓分数，未计算的稀疏覆盖率与空间一致性为零。
   - 可在配置文件的 `fine_match` 中设置 `"supplement_thin_templates": true`（默认关闭）。原始矩形短边小于两个 patch 时（ViT-S/16 为小于 32 像素），允许各角度轮廓候选参与补位。与同图稀疏候选（NMS 后取复核预算内的框）IoU 达到 0.5 的轮廓框不再补入。补位共享原有复核名额，可能挤掉靠前的命中。切换此项可复用图库索引。C++ 消费者需使用配套的新头文件和库重新编译。
   - 稀疏候选经同图 IoU 0.85 NMS 后占用其余名额。两路合计最多复核 `fine_verify_k` 个框。旋转候选先裁正，最终统一按 `0.6 * 全局 + 0.4 * 4x4 网格` 的 DINO 特征分数排序。设为 0 时只做稀疏定位。
   - 查询返回 JSON 状态 `timed_out`、`cancelled` 或 `incomplete` 时 CLI 退出码为 5。查询整体资源耗尽时返回 `error`，退出码为 6。

## 验证口径边界

- 接口逻辑与异常路径由 `TestDinoRegionSearch` 覆盖。原生 CLI 的小目标补位、双向旋转定位、各阶段样本排除和复核预算见 `tests/python/test_dino_gallery.py`。
- 在 `tools/benchmark_match.py` 选择 `dino-region` 时，可传 `--top-k 20 --dino-depth 128`。原始和源框排除查询各请求最多 128 个结果，主指标仍按前 20 名计算。`effective_beyond_k` 是对源框排除后的完整返回列表重新做一对一匹配，相比前 20 名多找出的标注配对数。未指定深度时默认请求 K 个结果。
- **重要区分**：模型 GPU 输出数值对齐不能替代检索阈值验收；没有穷尽标注的正例框与可判定负样本图库时，不得由同图召回率推算全局误报率（FPR）。离线评估工具位于 `tools/evaluate_region_search.py` 与 `tools/dino_region_devkit.py`。
