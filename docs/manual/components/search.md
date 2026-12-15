(component-search)=
# search 向量检索

`InferRT::search` 在 `InferRT::features` 的编码能力之上私有封装 Faiss 矢量索引，提供持久化的整图检索 `ImageSearch` 与 ROI 语义检索 `RoiSearch`。第三方 Faiss 与 MKL 仅在私有实现中链接，调用方公共头无需包含任何 Faiss 类型。

<!-- AUTO_COMPONENT_SPEC -->

## 用 CPU 检索外部图特征

按[构建说明](../getting_started/build_and_install.md)安装 CPU 包后，整图和 ROI 均默认使用 CPU Faiss。显式请求 GPU 索引会返回 `ERROR_NOT_IMPLEMENTED`。完整 TensorRT 构建保留 GPU 默认值。下方示例使用导出过全局特征的 DINOv3 图，查询图像由 OpenCV 解码。

```cpp
#include <inferrt/search/ImageSearch.hpp>
#include <opencv2/imgcodecs.hpp>

int main() {
    irt::search::ImageSearchConfig cfg;
    cfg.model_name = "dinov3_vits16";
    cfg.feature_name = "x_norm_clstoken";
    cfg.model_precision = irt::model::ModelPrecision::FP32;
    irt::search::ImageSearch gallery(cfg);
    gallery.buildOrLoad("dinov3_vits16.features.onnx", "parts", "parts.faiss");
    cv::Mat image = cv::imread("shape2.jpg");
    if (image.empty()) return 1;
    auto hits = gallery.search(image, 5);
    return hits.empty() ? 2 : 0;
}
```

示例还需链接 OpenCV 的 `opencv_imgcodecs`。批量比较多个兼容图库时，先用 `gallery.encode(image)` 取得可复用查询。ROI 检索改选空间特征，矩形用左上、右下两个角点 `{x1, y1, x2, y2}` 表示。例如 OpenCV 的 `cv::Rect(120, 320, 450, 160)` 对应 `{120, 320, 570, 480}`。

## 1. ImageSearch 整图检索 (`ImageSearch.hpp`)

整图索引清单用 `image_rows_fnv1a64` 校验向量行、图片 ID 和内容摘要的顺序。缺少此字段的旧库无法直接加载。保留旧库及对应 SDK，在新路径从原图重建并验证后再切换。没有原图时用旧版只读查询。校验用于发现损坏，不能认证来源。

整图与 ROI 建库、首次延迟编码时在系统临时目录复制并校验单文件权重，构造结束后清理。预留一份权重大小的临时空间。外置数据的 ONNX 模型须先导出为单文件。

- **配置 (`ImageSearchConfig`)**：继承 `features::FeatureExtractionConfig`（模型、特征层、运行目标、精度、预处理与归一化）与 `FaissIndexOptions`（`FaissBackend::CPU|GPU`、`IndexStorage::RAM|Disk`）。
- **索引构建模式**：
  - **RAM（默认）**：不超过 256 条时使用精确内积索引。更大的图库按规模和内存预算选择 IVF-PQ 参数，从暂存特征中抽样训练并按顺序分批添加。两种索引都可以加载到 GPU Faiss。
  - **CPU 磁盘 IVF-Flat（`faiss_backend=CPU` 且 `index_storage=Disk`）**：创建 `IndexIVFFlat` 骨架后两遍扫描生成 `.ivfdata` 磁盘倒排文件并挂载 `InferRtOnDiskInvertedLists`。GPU Faiss 始终走 RAM 模式。
- **索引路径**　建议显式传入固定路径，如 `parts.faiss`。新建整图索引会创建同名目录。调用 `load` 和 `buildOrLoad` 时始终传这个目录，迁移时暂停写入并复制整个目录。
- **进度回调**：`ImageSearchBuildStage` 依次经过 `LoadingModel` -> `ExtractingFeatures` -> `BuildingIndex`（或复用时的 `LoadingIndex`），`processed_count == total_count` 标志着该阶段完成。

### 一次编码，在两个图库中对照

```cpp
#include <inferrt/search/ImageSearch.hpp>
#include <opencv2/imgcodecs.hpp>

using namespace irt::search;
ImageSearchConfig config;
config.faiss_backend = FaissBackend::CPU;
ImageSearch current(config), reference(config);
current.load("resnet18.pth", "current.faiss");
reference.load("resnet18.pth", "reference.faiss");

auto frame = cv::imread("part.jpg");
auto query = current.encode(frame);
auto best = current.search(query, 1);
auto more = current.search(query, 20);
auto baseline = reference.search(query, 20);
```

只查一次可以直接用 `current.search(frame, 5)`。两个入口也接受图像路径。内存图像须符合配置的源颜色顺序，默认 BGR。`Query` 持有特征向量和表示信息，不保留图片、模型或索引。即使创建查询的图库已经销毁，仍能在兼容图库上使用。

| 改动 | 结果 |
|---|---|
| 改 K、换图库 ID、切换 Faiss 设备或 RAM 与磁盘 | 已编码的查询可复用，每次使用目标图库的 ID 表 |
| 权重内容、模型、层、精度、归一化、预处理数值语义或维度不同 | 拒绝复用该查询 |
| 图片移动或修改时间变化，有序 ID 和文件内容保持一致 | 指定同一个索引路径时 `buildOrLoad` 可复用 |
| 图片内容或有序 ID 改变 | `buildOrLoad` 重建整库。目录模式按排序分配 ID，需要稳定 ID 时用显式条目 |

`load` 只打开指定快照，不扫描原图库。校验权重与索引文件后，首次从图片编码时才创建模型并再次检查权重。`buildOrLoad` 对输入和配置进行比对。旧清单缺少内容摘要时，`load` 拒绝打开。迁移时保留旧文件，用原图和权重在新路径重新建库。FNV-1a 摘要用于检测内容变化，不提供真实性保证。整图与 ROI 建库时，解码直接使用与清单摘要核对过的同一份图像字节。读取时内容不符会中止建库，已发布的版本仍可用。

### 更新和恢复整图与 ROI 图库

同一实例可并发查询，调用方须串行执行该实例的建库和加载。每次查询固定使用一份快照。其他进程发布新版本后，已经打开的实例继续使用原版本，显式调用 `load` 才会切换。回调中可以查询已发布的库，抛出异常会取消本次操作。即使进度已达总数，也要等建库成功返回才算发布完成。

每次建库写入独立的 `gen-…` 子目录，写完并重新加载校验后，原子替换根目录中的 `CURRENT`。若另一个写入者已改变本次建库所依据的版本，提交会失败。此时应重新加载并确认是否仍需重建。协议依赖本地文件锁和同卷原子替换，整图、ROI 和 {doc}`DINO 区域索引 <../guides/dino_region_search>` 共用版本发布实现。模型引擎缓存的创建另行协调。

成功发布后保留当前版、上一版和仍有读者或写入者使用的版本。只有成功发布才会尝试回收更早的已发布版本。为新旧版本和暂存特征预留空间，勿删除 `LOCK`、`LEASE` 或 `CURRENT.next`。

如果写入进程中断，下次实际建库会在创建新目录前尝试清理未发布的候选。清理要求候选属于当前格式，仍带 `CURRENT.next`，能独占 `LEASE`，且目录内只有协议认可的普通文件。正在写入、缺少租约文件或含未知文件的目录会保留。单纯加载和命中已有索引时不会触发清理。

| 情况 | 操作 |
|---|---|
| 写入进程在切换前退出 | 用原路径重新 `load` 已发布版本。首次建库还未发布时，重新建库。不要按目录时间选取版本 |
| 中断后磁盘已满 | 旧库仍可读取时，可以直接重试建库以回收无主候选。如果仍然缺空间，释放库外空间或改在其他卷的新目录建库，验证通过再切换 |
| 当前载荷损坏 | 暂停写入，备份整个目录。按 `CURRENT` 找到当前代，读取该代的 `PREVIOUS`。仅当两者都是 `gen-` 加 32 位小写十六进制的直接子目录名且指向实际目录时，才从上一代复制 `index.faiss`、`index.manifest.json` 和存在的 `index.faiss.ivfdata` 到库外空目录。用对应权重和配置调用 `load(weights, "recovery/index.faiss")` 校验副本 |
| 指针损坏、已发布库丢失指针或上一版无法验证 | 保留原目录，从可信备份恢复，或用原图和权重在新路径重建。SDK 不会自动选择其他版本 |
| 原路径是平铺的 Faiss 文件 | 具备内容摘要且通过校验时可只读加载，匹配时可复用。需要更新时指定新路径，确认新库可用后再切换调用方 |

`ImageSearch` 和 `RoiSearch` 的 `indexPath()` 都按值返回路径，避免并发换库时借用失效。升级后需重新编译 C++ 消费者。

## 2. RoiSearch 区域检索 (`RoiSearch.hpp`)

- **配置 (`RoiSearchConfig`)**：继承 `features::RoiFeatureConfig`（默认 `dinov3_vits16`、`x_norm_patchtokens`、`CropMaskedMean`）与 `FaissIndexOptions`（默认 `FaissBackend::GPU`、`exact_search=true`）。
### 用已审样本查另一批工件

下面的两份索引使用相同的特征配置。参考库按 ID 提供查询向量，生产库返回自己库内的 ID。即使现场没有原图和模型权重，也可以完成这次复查。

```cpp
#include <inferrt/search/RoiSearch.hpp>

using namespace irt::search;
RoiSearchConfig config;
config.faiss_backend = FaissBackend::CPU;
RoiSearch production(config);
production.load({}, "production.faiss");

auto query = [&] {
    RoiSearch reference(config);
    reference.load({}, "approved.faiss");
    return reference.encodeByRoiId(42);
}();
auto best = production.search(query, 1);
auto shortlist = production.search(query, 20);
```

- 精确库支持 `searchByRoiId` 与 `encodeByRoiId`。需要全库向量时，`copyExactFeatures()` 一次复制同代的 `ids`、`dimension` 和行主序 `values`。复制需要额外的整库内存。近似库可接收查询，不能按 ID 取向量或导出精确矩阵。
- 用图片发起查询时，加载库需传入权重路径。首次调用 `encode(item)` 或直接搜索图片时核对权重。多边形优先于矩形。改变 K、图库、Faiss 设备或存储方式可复用查询。权重摘要、特征层、模型、精度、预处理语义、归一化、裁剪与汇聚参数、维度必须匹配。
- `buildOrLoad` 另外核对有序 ID、图像内容、几何和索引类型。版本 2 清单按浮点位模式记录裁剪参数，校验行映射、主文件及磁盘倒排文件。版本 1 无法证明这些条件，请保留旧库和旧版读取程序，用原图、标注与权重在新路径建库。升级后重新编译消费者。
- 版本切换和恢复遵循上面的共享流程。单次调用持有同一份快照。两个独立调用之间可以发生换库，因此直接按 ID 查当前库时可用 `searchByRoiId(id, k)` 一次完成取向量和检索。

## 最小使用示例

```cpp
#include <inferrt/search/ImageSearch.hpp>

irt::search::ImageSearchConfig cfg;
cfg.model_name = "dinov2_vits14";
cfg.feature_name = "x_norm_clstoken";
cfg.faiss_backend = irt::search::FaissBackend::GPU;

irt::search::ImageSearch searcher(cfg);
searcher.buildOrLoad("dinov2_vits14.wts", "gallery_dir", "gallery.faiss");
auto hits = searcher.search("query.jpg", 5);
```

## 已知候选框的精确检索与组合任务

- `<inferrt/search/ImageGallery.hpp>` 的 `irt::search::ImageGallery` 对整张 BGR 图像执行 L2 归一化特征精确内积检索，与 `RoiGallery` 共用分代持久化与快照原子切换，支持 `add`、`encode`、`snapshot()`、`search`、`searchBatch`（含 `searchBatch(snapshot, ...)` 固定代检索）、`size()`、`backend()`、`save` 与 `load`。
- `<inferrt/search/RoiGallery.hpp>` 的 `irt::search::RoiGallery` 用共享的 `ImageFeatureEncoder` 独立编码每个矩形裁剪，再按内积检索。传入 BGR uint8 图像、图内非空整数矩形 (x, y, width, height) 和全库唯一的 int64 ID，并提供 `size()`、`backend()`、`snapshot()` 与 `searchBatch(snapshot, ...)`。一次 add 整批发布，失败保留原快照，显式快照可防止并发 `add`/`load` 改写在途检索所见版本。查询持有特征，可在相同表征的库间复用。save/load 通过代际目录发布和校验，迁移时保留整个目录。旧 RoiSearch 使用自己的 ROI 表征和索引格式，两者需分别建库。

```python
import inferrt as irt

encoder = irt.Encoder.load(weights, model="dinov3_vits16", max_batch=2)
gallery = irt.RoiGallery(encoder, index=irt.FlatIndex("cpu"))
gallery.add(image, [(10, 40, 170, 120), (200, 300, 300, 400)], [100, 101])
query = gallery.encode(image[40:160, 10:180])
gallery.save("components.index")
restored = irt.RoiGallery.open(encoder, "components.index")
hits = restored.search(query, top_k=2)
task = irt.Task().detect(detector).crop().encode(encoder).search(restored, top_k=2)
rows = task.run_batch([image, image])
with task.stream(max_inflight=2) as stream:
    request = stream.submit(image)
result = request.result()
```

示例中的 detector 是已加载的 Detector。GPU Flat 需启用 GPU Faiss，显式使用 `FlatIndex("gpu")`。索引后端与编码设备分别选择。查询返回至多 top_k 个 roi_id 和 score，库中包含查询自身时也参与排序。

C++ 组合任务与异步任务流现归属 {doc}`task`（头文件 `<inferrt/task/Task.hpp>` 与 `<inferrt/task/TaskStream.hpp>`，链接 `InferRT::task`）。`irt::Task` 要求与图库共享同一个编码器；`runBatch` 在入口固定 `gallerySnapshot()` 并在单次快照上按输入帧返回，空检测保留空行，每个对象含 `detection`、整数 `crop` `(x, y, w, h)` 和 `hits`。`irt::TaskStream`（兼容保留 `irt::engine::TaskStream` 别名）先准入并固定提交期快照后克隆输入帧，限制在途请求，唯一关闭者安全协同并发 `close()` 并排空全部已接受且未取消、未超时的在途请求；内部以单工作线程和同代 ROI 微批衔接编码检索。取消使用原子终态机（已完成或重复取消返回 `false`），期限在检索前后检查。指标来自检测流。用例见 `tests/packaging/component_consumer/cpu_search.cpp`、`tests/task/TestTask.cpp`、`tests/python/test_encoder.py` 和 `tests/python/test_detector.py`。
