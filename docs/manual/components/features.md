(component-features)=
# features 特征与视觉服务

`InferRT::features` 提供整图与 ROI 编码和聚类，独立于 Faiss。仅启用外部图时，安装包提供 `ImageFeatureEncoder`、`RoiFeatureEncoder`、`ImageCluster`、`RoiCluster` 及共用配置。下方清单按完整构建展示，单图区域匹配、显存图库、SAM 和 DINO 区域检索服务需要 TensorRT 构建。

仅安装图后端时使用 CPU 预处理，双后端默认使用 ONNX Runtime，单后端使用已编入的运行时。完整包默认通过 TensorRT 编译 ONNX 图。完整包的 `model_name` 使用注册模型名，跨包共享图库时两侧应使用相同的名称和图文件。

## 同一份 ONNX 图用于整图和 ROI

导出时保留所需输出。整图可选全局向量 `x_norm_clstoken`，ROI 使用空间特征 `x_norm_patchtokens`。两种编码器从图中取得输入尺寸，要求单个 NCHW FP32 图像输入、固定的通道和空间尺寸，以及保留批次轴的 FP32 特征。原生权重的默认裁剪边长不会覆盖图中的尺寸。

```cpp
auto cfg = irt::features::ImageFeatureEncoder::configFor("dinov3_vits16", "x_norm_clstoken");
cfg.model_precision = irt::model::ModelPrecision::FP32;
irt::features::ImageFeatureEncoder encoder(cfg, "dinov3_vits16.features.onnx");
cv::Mat image = cv::imread("shape2.jpg");
auto embedding = encoder.extract(image);
```

静态批次为一时保持 `model_batch_size=1`。图的首轴为动态维度时，可设置更大的批次上限。TensorRT 按图输入的真实名称和尺寸建立批次范围，最小为一，最后不足一批时直接处理剩余图像。每次编码只选一个已经导出的端口，不能用隐藏层名代替。

同一份图可以先提取整图向量，再提取 ROI 的补丁特征。TensorRT 分别缓存这两种请求，切回整图时可直接复用首个引擎。目录布局和清理方法见[构建精度和缓存清单](../concepts/runtime_and_weights.md)。

<!-- AUTO_COMPONENT_SPEC -->

## 核心能力清单

| 类与公共头 | 核心用途 | 关键契约与约束 |
| --- | --- | --- |
| `FeatureExtractionConfig` (`FeatureConfig.hpp`) | 整图与 ROI 特征抽取共用参数 | 统一模型名（默认 `resnet18`）、特征名（`layer4`）、`ModelRuntime`、`ModelPrecision`（默认 `FP16`）、`PreprocessBackend`、`PreprocessSpec`、`FeatureNorm::L2` 与 `model_batch_size`；提供 `collectGalleryImages` 等图库工具。 |
| `ImageFeatureEncoder` (`ImageFeatureEncoder.hpp`) | 整图或裁剪视图编码 | `extract` 和 `extractBatch` 逐图展平并按配置归一化，`extractTensorBatch` 保留原始值和样本布局。 |
| `RoiFeatureEncoder` (`RoiFeatureEncoder.hpp` / `RoiFeature.hpp`) | `CropMaskedMean` ROI 语义编码 | 统一按 `CropMaskedMean` 提取（已移除 `LegacyRoiAlign` 与逐图 PCA）；同图只解码一次并跨图合批；非空 `polygon` 优先于矩形 `roi`；提供 `executionSummary()` 与 `explain()` 内省；`extractTo` 流式回调携带原始下标。 |
| `ImageCluster` (`ImageCluster.hpp`) | 整图无监督聚类 | 抽取整图特征（支持可选局部 PCA）后直接运行 `ops::hdbscan`，输出 `cluster_id`（`-1` 噪声）与置信度。 |
| `RoiCluster` (`RoiCluster.hpp`) | ROI 语义聚类 | 基于 `RoiFeatureEncoder`（默认 `dinov3_vits16` / `x_norm_patchtokens`）与无距离矩阵 `ops::hdbscan`（`Brute` + `Euclidean`）返回分组与概率。 |
| `RoiPatchLibrary` (`RoiPatchLibrary.hpp`) | 驻显存 FP16 / FP8 ROI 库 | 支持 `.engine` 或权重直载（`.wts`/`.safetensors`/`.pt`/`.pth` 方形引擎使用用户缓存）；支持 `RoiFeatureItem` 及半开 `cv::Rect2f` 重载（`append` / `encode` / `encodeRects`）；提供 `search(top_k=1..50)` / `cluster` / `saveIndex` / `loadIndex`。 |
| `SAMImagePredictor`、`SAMImageSession` (`SAMImagePredictor.hpp`) | SAM、EdgeSAM、SAM 2 提示分割 | 原生 TensorRT 权重可以分离编码与解码。完整五输入图逐次执行。支持点、框、低分辨率掩膜和连通域清理。 |
| `DinoRegionSearch` / `RegionGallery` (`DinoRegionSearch.hpp` / `RegionGallery.hpp`) | DINO 区域检索引擎与 C++ 快照图库 | `DinoRegionSearch` 支持 `encode`、`loadIndex`、`search` 与静态建库查询（字节预算 LRU 缓存、O(1) ID 查找与单调视图游标扫描，紧凑索引独立于 Faiss）；`RegionGallery` 以 move-only 高层封装提供 `build`/`open`/`encode(image, cv::Rect2f)`/`find`/`size()`。 |

专题深入说明：
- DINO 区域检索双通道粗排、精定位与重建契约请参阅 {doc}`../guides/dino_region_search`。
- `RoiPatchLibrary::search` 只交付有效候选，每个区域可返回零到 K 条。类别向量得分或精排得分非有限时排除该候选。聚类需要完整的距离矩阵，遇到无效配对会报错。
- 三条 ROI 检索与聚类路径选型与参数调优请参阅 {doc}`../guides/roi_search_and_cluster`。

## 从 OpenCV 图像提取特征

```cpp
#include <inferrt/features/ImageFeatureEncoder.hpp>
#include <opencv2/imgcodecs.hpp>

using irt::features::ImageFeatureEncoder;
auto config = ImageFeatureEncoder::configFor("dinov3_vits16");
config.model_batch_size = 2;
ImageFeatureEncoder encoder(config, "dinov3_vits16.wts");
auto image = cv::imread("assets/pics/bus.jpg");
std::vector<cv::Mat> frames{image, image(cv::Rect(40, 20, 320, 220)), image};
auto rows = encoder.extractBatch(frames);
```

`configFor` 按模型目录依次查找 `x_norm_clstoken`、`avgpool`、`cls`。也可传第二个参数指定层，例如 `"x_norm_patchtokens"`。不提供全局特征的模型需要显式指定。直接构造的 `FeatureExtractionConfig{}` 仍沿用 ResNet‑18 的 `layer4`。加载时需要一个浮点图像输入和一个所选的浮点特征输出。TensorRT 特征模式可从只读目录构建，单文件模型改名或搬迁后可复用用户缓存。

默认输入为 BGR 八位图像，允许行间距，返回前请保持像素有效且不变。一个编码器串行执行，长批次按 `maxBatchSize()` 拆分，结果独立持有。上例得到三行，行首为 `rows.data() + i * encoder.featureDim()`。调用 `extractTensorBatch(frames)` 则保留模型原值，按行主序存放，首轴为帧数，其余轴见 `featureShape().dims`。两种调用均执行前向。路径版仍支持按区间和下标提取。

## 单图区域定位

链接 `InferRT::features` 即可在内存图像上搜索。匹配器共享编码器，不需要图库、索引文件或另一次模型加载。

```cpp
#include <inferrt/features/RegionMatcher.hpp>
#include <opencv2/imgcodecs.hpp>

using namespace irt::features;
auto config = ImageFeatureEncoder::configFor("dinov3_vits16", "x_norm_patchtokens");
config.model_batch_size = 2;
RegionMatcher matcher(std::make_shared<ImageFeatureEncoder>(config, "dinov3_vits16.wts"));
cv::Mat image = cv::imread("assets/pics/shape1.jpg");
cv::Rect roi(85, 541, 283, 190);
auto matches = matcher.find(image, image(roi), {.top_k = 1, .exclude = roi});
```

| 编码器输出 | 候选位置 | 最终分数 |
|---|---|---|
| 全局向量及其他展平特征 | 在原分辨率用灰度归一相关搜索等尺寸平移，模板需要灰度对比度 | 原图裁剪与样本的特征余弦相似度 |
| DINO `x_norm_patchtokens` | 在补丁网格上多尺度定位，另用形状匹配补充旋转候选 | 裁正或紧裁后复核，整体特征占 60%，4×4 分区占 40%，余弦先映射到 [0, 1] |

单图 `RegionMatcher` 的旋转候选在最长边不超过 96 像素的模板上生成，搜索会精化到该工作分辨率，保留细小轮廓。可用 `rank` 单独检查 Shape 候选与复核排名。双向旋转定位用例见 `tests/python/test_encoder.py`。

`tools/benchmark_match.py` 的 `effective_hit_at_1` 统计排除样本后，首个结果与任一同类标注的 IoU 达到 0.5 的正查询比例。无返回的正查询仍计入分母。`effective_hit_at_k` 放宽到前 K 个结果。`macro_recall` 仅在总计行给出，按有正样本的类别等权平均有效召回率。

标注未穷尽时，`effective_unjudged_ranks` 列出排除样本后前 K 名中与任何同类标注均未达到 IoU 门槛的名次（从 1 开始）。重复命中同一标注只贡献一次召回，仍属于有标注可核对的结果。`effective_unjudged_top1_count` 是首位落在未知区域的正查询数，不含无返回的查询。空目标查询计入 `unjudged_queries`。仅当评估输入显式声明布尔值 `exhaustive_labels: true` 时，空目标查询才计为负例，并按可判定结果计算误报率。

两种模式均要求 BGR 八位输入。补丁模式要求模型声明网格且使用直接拉伸。低分辨率网格可能遗漏小目标，结果分数不能解释为概率。候选搜索有数量上限，未命中不证明图中没有目标。

`exclude` 在搜索图坐标中指定矩形，剔除中心在其中或与其交并比至少为 0.5 的候选。结果按分数降序去重，`min_score` 默认为 0，允许范围 [0, 1]，`top_k` 默认为 20 且须为正。每个 `RegionMatch` 提供半开轴对齐框 `bbox`、像素中心 `center()` 和 `score`，不提供精密测量位姿。

### 一次定位，多次筛选

需要对照不同返回数量或最低分时，先保留排名。下面两次筛选使用完全相同的候选，均不执行推理。

```cpp
auto ranking = matcher.rank(image, image(roi), {.exclude = roi});
auto best = ranking.select(1);
auto review = ranking.select(32, 0.5f);
for (const auto &item : ranking.candidates()) {
    if (item.rank == 0) continue;
    // item.match.bbox、item.match.score 和 item.source 可用于绘制复核图。
}
```

`RegionRanking` 只保存已复核的候选值，可以晚于图像和匹配器销毁。`candidates()` 借用排名对象的存储，按最终分数降序排列。`proposal_score` 是来源自身的分数，不同来源之间不能直接比较。与已保留框的 IoU 至少为 0.5 时，候选的 `rank` 为 0，其余从 1 开始连续编号。

`candidate_limit` 默认每个来源 32 个。`find` 使用每个来源 `max(32, top_k)` 的预算。提高 `select` 的数量只会显示快照中已有的结果。要扩大候选池、更改排除区或来源，需重新调用 `rank`。

空间编码器默认同时使用形状和补丁候选。指定 `RegionRankOptions::source` 可单独检查 `RegionSource::Shape`、`RegionSource::Patch`，或使用 `RegionSource::NCC` 做等尺寸平移搜索。三者均由同一空间编码器复核。全局向量只支持 NCC。

## 跨帧编码区域

已有 OpenCV 图像时，直接把每帧的图像和区域放在一起。以下示例中的 `a` 和 `b` 是调用者持有的 BGR `CV_8UC3` 图像，`weights` 是 DINOv3 ViT-S/16 权重路径。

```cpp
#include <inferrt/features/RoiFeatureEncoder.hpp>

using namespace irt::features;
RoiFeatureConfig config;
config.model_batch_size = 4;
RoiFeatureEncoder encoder(config, weights);
RoiRegion box{{10, 20, 120, 160}};
RoiRegion triangle{{}, {{15, 20}, {150, 20}, {90, 160}}};
std::vector<RoiFrame> frames{{a, {box, triangle}}, {b, {}}, {b, {box}}};
auto output = encoder.extractFrames(frames);
```

矩形采用传入视图内的半开坐标。非空多边形优先。编码器按视图合批，分批后仍为每个有效区域交付一个归一化向量。上例三帧分别返回两行、零行和一行。输入支持行间距，调用返回前保持像素不变。同一 C++ 编码器的操作由调用方串行化。

`output[f].indices[k]` 是第 `f` 帧第 `k` 个成功向量的原始区域号。向量从 `features.data() + k * encoder.featureDim()` 开始。退化或完全在图外的区域在 `errors` 中按原始区域号记录。图像格式、模型或设备故障会中止调用。文件路径入口沿用遇错抛出的约定。

### 追查一行向量来自哪些视图

只查看当前模型、运行目标、预处理、输入尺寸、特征网格与批上限时，调用 `encoder.explain()`。需要核对一次执行时，将上例的最后一行替换为以下两行。

```cpp
auto trace = encoder.trace(frames);
const auto &output = trace.frames;
```

`trace.plan` 是本次配置说明。`trace.batches[b][i]` 对应第 b 次前向的第 i 个有效输入，所有下标从零开始。`frame` 和 `region` 指向原始帧与区域，`view` 为零表示主视图，其余为细节。用 `(f, output[f].indices[k])` 查同一行的所有视图，即使它们分属不同批次。`crop` 在传入图像内，`placement` 在模型输入画布内，两者均为像素矩形。被拒绝的区域不占批次位置。

`uploaded_frames` 只列出 CUDA 预处理实际上传的源帧下标。CPU 预处理也可以搭配 GPU 推理。普通 `extractFrames` 不收集轨迹，`workStats()` 是实例累计值。轨迹持有结果和几何，不保留原图或会话。独立复现还需自行保存像素、区域、权重和配置，复查检索还需保留当时的图库版本。

## SAM 图像会话

```cpp
#include <inferrt/features/SAMImagePredictor.hpp>

auto selectObject(const cv::Mat &image)
{
    irt::features::SAMImagePredictor sam;
    sam.load("sam2.1_hiera_tiny.pt");
    auto session = sam.encode(image);
    irt::features::SAMImagePrompt prompt;
    prompt.points.push_back({175, 490, 1});
    auto first = session.predict(prompt);
    prompt.mask_input = first.low_res_masks;
    prompt.points.push_back({540, 100, 0});
    return session.predict(prompt);
}
```

- `predict(image, prompt)` 接受 BGR `CV_8UC3` 图像或路径。C++ 默认模型是 SAM 2.1 Tiny，使用 `StretchSquare`。SAM v1 和 EdgeSAM 应同时设置模型名和 `ResizeLongestSide`。原生 SAM3 构图尚不支持。
- 原生 TensorRT 权重在加载时分别构建编码器和解码器，当前不写分阶段缓存。完整引擎和 ONNX 图需满足五输入契约，通过 `canEncode()` 判断是否可独立编码。完整图不提供图像会话。
- 会话保存图像嵌入和本次变换，SAM 2 还保存两个高分辨率特征。无需保留原图。共享同一加载实例的计算串行执行，返回值独立。`encodingCount()` 统计当前实例成功完成的独立编码次数，完整图返回零。
- 重载先验证候选再切换。旧会话会保活旧模型，重载时预留两套资源。点标签 1 表示前景、0 表示背景。C++ 默认 `binary_masks` 是 0/1 的字节数组，反馈时使用单个候选的 `low_res_masks`。

## Python 区域图库

`RegionGallery.build(weights, profile, images, index)` 接受 JSON 配置正文、整数 ID 到图像路径的字典和索引目录；任一图像失败时中止建库且不发布半成品代，保留先前已发布的索引代。用相同参数 open，调用 `query = gallery.encode(image, roi=(x, y, width, height))` 后可重复 find。设置 `exclude="roi"` 或 `"image"` 时传 source_id。检查响应 status 后再使用 results，Python bbox 为 xywh，to_json 沿用区域检索协议的角点。完整用例见 `tests/python/test_dino_gallery.py`。

已知候选框可使用 `PatchGallery(weights, method)`，method 可选 stretch、letterbox、crop。分别用 add(image, boxes, ids) 建库、encode(image, boxes) 生成查询、search(query, top_k) 按查询行返回命中。整图精确检索 `ImageGallery` 与裁剪后 `RoiGallery`（均提供 `len(gallery)` 及 C++ `size()`、`save`/`open`）见 [search](search.md)，检测-裁剪-编码-检索组合任务在 C++ 归属 [task](task.md)（`InferRT::task`）。
