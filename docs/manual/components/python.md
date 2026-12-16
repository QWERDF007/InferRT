(component-python)=
# Python 扩展绑定

启用 `INFERRT_BUILD_PYTHON` 后，把构建目录或安装目录的 `bin` 加入 `PYTHONPATH`，即可 `import inferrt as irt`。Windows 上从权重构建 TensorRT 引擎前，还需将含有 `nvinfer_builder_resource_sm*_10.dll` 等运行库的 SDK `bin` 加入当前进程的 `PATH`，以便构建器动态加载对应 GPU 的资源。基础包包含 `inferrt_ops_py` 并安装统一基准入口 `inferrt-benchmark`。启用 OpenCV 时加入 `inferrt_vision_py`。同时启用 CPU 外部图后，`inferrt_image_py` 与 `inferrt_model_py` 均通过统一接口提供 `irt.Classifier`、`irt.Detector`、`irt.InstanceSegmenter`、`irt.Encoder`（统一 `load(..., preprocess=..., precision=...)`）、`irt.RoiEncoder`、后端开关标志（`tensorrt_enabled` / `onnxruntime_enabled` / `openvino_enabled`）以及异步流（`.stream()`、`FeatureStream`），例如 `irt.Detector.load("yolov8n.onnx", runtime="onnxruntime:cpu")`；启用 `search` 与 `task` 时 `inferrt_search_py` 同步提供 `Task.stream()` 与 `TaskStream`。仅 `Model` / `ModelConfig`、`Segmenter`、`RegionMatcher`、`RegionGallery`、`PatchGallery` 等 CUDA/原生构图能力仍限 TensorRT 构建（`inferrt_model_py`）。仅 CPU 视觉可用以下命令构建，运行前按 {doc}`../getting_started/build_and_install` 部署对应依赖。

```sh
cmake --preset cpu-vision -DINFERRT_BUILD_PYTHON=ON
cmake --build --preset cpu-vision-release
```

## 从旧版迁移矩形和特征接口

检测结果、实例分割、RoiEncoder 矩形和 SAM 的 Python 提示框统一使用 `(x, y, width, height)`。旧代码若保存了半开角点框，请传入 `(x1, y1, x2 - x1, y2 - y1)`。不要将旧格式四元组直接传给新接口。底层 C++ SAM 提示和 Faiss ROI 条目仍使用各自声明的角点格式。

CPU 外部图可通过 `irt.Encoder.load(path, model="rgb", feature="channel_means")` 选取已有图输出。DINO 补丁图使用 `irt.RoiEncoder.load(path, model="dinov3_vits16", patch_size=16, max_batch=1)`，输出须为去掉额外 token 的 `x_norm_patchtokens`。批大小应匹配图的能力。CPU 编码器支持同步单图与批量调用。

`irt.adaptive_threshold(gray, block_size=15, offset=0)` 使用局部均值减去偏移量作为阈值，返回 0 或 255。`irt.integral(gray)` 返回带顶行和左列零边界的 float64 积分图。两者接受带行距的 uint8 灰度图。`irt.hdbscan(features, min_cluster_size=5)` 使用其余默认配置，更细的控制使用 HDBSCANConfig。

## 用模板找到同图中的其他零件

```python
import cv2
import inferrt as irt

image = cv2.imread("assets/pics/shape2.jpg")
if image is None:
    raise FileNotFoundError("assets/pics/shape2.jpg")
roi = (949, 75, 460, 163)
matcher = irt.NccMatcher.learn(image, roi=roi, angle_extent=0)
for hit in matcher.find(image, min_score=0.65, exclude=roi):
    print(hit.center, hit.angle, hit.score)
```

`ShapeMatcher` 与 `NccMatcher` 共用学习和搜索接口。输入为 uint8 灰度、BGR 或 BGRA 数组，可直接传入带行距的切片。传入 `copy=False` 会拒绝需要整理像素布局的视图。学习后可以释放原图，用 `serialize()` 和对应类的 `deserialize(data)` 保存和恢复模板。

矩形按左上角和宽高给出，角度为顺时针弧度。学习掩膜与裁剪后的样本等大，搜索掩膜与搜索图等大。`hit.transform` 从模板局部坐标映射到搜索图。调用 `gauge.measure(image, pose=hit)` 可以在定位后测量模板坐标系里的圆，先检查 `valid` 再使用半径。覆盖率只表示采纳的卡尺比例，无法证明选择了正确的边缘。

用仓库的 `shape2.jpg` 查找其他电阻时，排除训练区域后以 0.8 为最低分。大模板的轮廓比较尺度见 {doc}`vision`。分数受物体纹理和成像条件影响，实际阈值应在独立数据上验证。

```python
import cv2
import inferrt as irt

image = cv2.imread("assets/pics/shape2.jpg")
roi = (949, 75, 460, 163)
matcher = irt.ShapeMatcher.learn(image, roi=roi)
for hit in matcher.find(image, min_score=0.8, exclude=roi):
    print(hit.center, hit.angle, hit.score)
```

同一模板反复检查一帧时，可以手动指定两组条件，共享图像预处理。

```python
scene = matcher.prepare(image, copy=False)
best = scene.find(min_score=0.8, top_k=1)
others = scene.find(min_score=0.65, top_k=5, exclude=roi)
```

`copy=False` 只限制输入布局整理。准备完成后可以复用相机缓冲区，`scene` 仍查询原来那一帧。换帧时重新准备。搜索掩膜可逐次传入，内存估算见 {doc}`vision`。

## 在定位结果上量孔

以下示例把孔心写在样本局部坐标系里。生产时可给 `learn` 传入训练掩膜，排除孔区，让工件的稳定轮廓负责定位。

```python
import cv2
import numpy as np
import inferrt as irt

sample = np.full((141, 171), 190, np.uint8)
cv2.circle(sample, (85, 70), 23, 25, -1)
cv2.rectangle(sample, (12, 17), (32, 80), 40, -1)
mask = np.full_like(sample, 255)
cv2.circle(mask, (85, 70), 30, 0, -1)
matcher = irt.NccMatcher.learn(sample, mask=mask, angle_extent=0)
hole = irt.CircleGauge((85, 70), 23, edge="first_positive", count=48,
                       search_radius=(17, 25), half_width=2, threshold=25)
task = irt.Inspection(locator=matcher, min_score=.9)
task.add("bore", hole, radius_px=(22.5, 23.5))

frame = np.full((200, 300), 190, np.uint8)
frame[30:171, 60:231] = sample
result = task.run(frame)
print(result.decision, result.reasons)
if "bore" in result.measurements:
    print(result["bore"].center, result["bore"].radius)
```

`task.prepare()` 返回独立执行计划，`explain()` 列出定位方式和检测范围。单图默认要求恰好一个匹配，`run_each(frame)` 返回逐目标结果，`run_batch(images)` 按输入顺序惰性执行。目录输入可传生成器，例如 `(cv2.imread(str(p)) for p in sorted(folder.glob("*.png")))`。未提供定位器时直接使用输入图坐标。单图 `timeout_ms` 默认为零，表示无限时。超时在搜索和量具之间检查，正在运行的量具会先结束。

圆与圆弧按 `radius_px` 判定，直线偏移、宽度和距离按 `value_px` 判定。两端均包含在内。读数缺失或超时优先转 `Decision.Review`，证据齐全且至少一项超差给出 `Decision.Reject`，全部通过才给出 `Decision.Accept`。

## 一件工件的离线重放

需要保留原始证据时，用 `record` 替代这一次 `run`。它在只属于本次调用的像素副本上执行一次检测，返回普通 `InspectionResult`。已有的 `run` 不会保存图像。

```python
print(task.explain())
result = task.record(frame, "part-01.json")

# 另一个进程只需安装包和这一份记录。
replay = irt.Inspection.replay("part-01.json")
print(replay.matches, replay.first_difference)
print(replay.recorded["decision"], replay.result.decision)
if replay.matches:
    candidate = replay.task.with_changes(bore={"threshold": 10})
    sample = irt.InspectionSample("part-01", replay.image)
    report = replay.task.compare(candidate, [sample])
    assert report.versions[0] == replay.version
    print(report.summary())
```

- 单次记录限单图、无限时、开启诊断。JSON 含原始 U8 像素与形状、内嵌模板的任务、计划说明、定位与测量证据、判定、原因和耗时。非连续 ROI 只保存视图内的像素。相机缓冲区在复制完成前不得被改写。
- `InspectionReplay.image` 是只读 NumPy 数组。`recorded` 和 `actual` 分别保留当时与本次执行的结构化证据。先比较位姿，再按量具添加顺序比较采样几何、候选和入选边、读数，最后比较判定与原因。例如 `bore:edges` 指孔量具的边发生变化。耗时和说明文本不参与比较。跨环境的微小数值差异也会被报告。
- `matches` 仅表示执行证据一致，原判定可能仍为复核或错误。示例没有外部真值，统计时归入未知。候选版本由使用者显式指定，原任务保持不变。
- 使用支持硬链接的本地文件系统，父目录须已存在。记录拒绝覆盖已有文件。像素采用 Base64 编码，体积约为原始字节的 4/3，另加模板和诊断。仅打开可信来源的记录。SHA-256 可检测内容损坏，不能证明来源。校验失败时抛出 `ValueError`，不会执行记录中的任务。

## 手动修改参数并逐件对照

```python
task.save("bore.json")
baseline = irt.Inspection.load("bore.json")
candidate = baseline.with_changes(bore={"threshold": 10})
samples = [irt.InspectionSample("part-01", frame, "Accept", {"bore": (23, .5)})]
report = baseline.compare(candidate, samples)
print(report.summary())
report.export("bore-report")
```

使用唯一工件 ID，第四个参数逐项给出参考值和允许的绝对误差，第五个可选参数指定分组。缺少判定标签的工件归入 `unknown`。误放与误拒只统计明确相反的判定。预期放行或拦截而候选转复核时单列为 `unresolved`。量值错误按有参考值和有效读数的测量项统计。每版按工件统计缺测，未返回任何测量、缺少参考项或存在无效读数均计一次。即使判定正确也会单列缺测。

输出目录必须为空或尚未创建。用浏览器打开 `index.html`，按判定变化、量值错误、工件或分组筛选。CSV 提供摘要，JSON 包含逐件证据、版本摘要和每类差异的代表样本。默认保留两版 PNG 叠加图，批量统计时传 `images=False` 可以省去编码和图片存储。诊断计时包含测量和证据采集，不含绘图、读图或导出。报告只比较明确给出的两个版本。

<!-- AUTO_COMPONENT_SPEC -->

## 加载权重前查找模型

下面的列表只保留支持提取 384 通道补丁特征的主键。查询不读取权重，也不要求创建推理会话。

```python
import inferrt as irt

keys = [m.key for m in irt.list_models()
        if m.key == m.canonical_key and m.patch_tokens
        and m.patch_tokens.channels == 384]
info = irt.describe_model("vit_small_patch14_reg4_dinov2")
print(info.canonical_key, info.build, info.dynamic_batch)
print("x_norm_regtokens" in info.features)
```

`is_supported_model` 只检查键名。构图能力看 `info.build`，例如 SAM3 为 `irt.ModelBuild.UNAVAILABLE`。外部图的 `dynamic_batch` 为 `None`。已启用的后端另查模块标志。详见 [模型目录](../models/catalog.md)。

使用 `irt.preview_model_build(name, config)` 可在读权重前检查构建路径、解析端口配置和精度策略。要求构建精度有明确保证时设置 `config.strict_precision = True`。参见 [构建请求示例](../models/catalog.md)。

## 看一张图或一批图的分类排名

```python
import cv2
import inferrt as irt

labels = irt.read_imagenet_labels("assets/imagenet1000_clsidx_to_labels.txt")
classifier = irt.Classifier.load("resnet18-f37072fd.pth", model="resnet18",
                                 labels=labels, max_batch=2)
dog = cv2.imread("assets/pics/dog.jpg")
bus = cv2.imread("assets/pics/bus.jpg")
best = classifier(dog)[0]
print(best.label, best.score, best.logit)

for row in classifier.batch([dog, bus[:, 10:-10]], top_k=3, copy=False):
    print([(item.label, item.score) for item in row])
```

已有引擎可用 `irt.Classifier.load("resnet18.engine", labels=labels)`。自定义标签按类别编号从 0 开始排列，可以直接传入字符串列表。无标签且类别数不是 1000 时须传 `classes`。每次调用单独指定 `top_k`，默认为 1。单图返回列表，批量返回按输入排列的列表集合。输入预处理及单标签 logits 的限制见 [model 组件](model.md)。

## 从 NumPy 图像取得检测框

```python
from pathlib import Path
import cv2
import inferrt as irt

labels = Path("assets/coco80.names").read_text(encoding="utf-8").splitlines()
detector = irt.Detector.load("yolov8n.wts", model="yolov8n", runtime="tensorrt:0",
                             labels=labels, max_batch=2)
image = cv2.imread("assets/pics/bus.jpg")
for obj in detector(image, min_score=0.6):
    print(obj.label, obj.score, obj.box)

full, cropped = detector.batch([image, image[:, 100:600]], copy=False)
```

需要含模型扩展的构建。已有引擎可直接用 `irt.Detector.load("yolov8n.engine", labels=labels)`。输入为 OpenCV 的 BGR `uint8` 数组。默认仅在像素步长不兼容时复制，`copy=False` 拒绝翻转等需要复制的视图。调用返回前请保持原数组内容不变。

`obj.box` 为该输入图像内的半开矩形 `(x, y, width, height)`。没有标签时可读 `obj.class_id`，名称回退为 `class_<编号>`。单次传入的 `min_score` 只影响本次调用。默认分数阈值 0.25、同类 NMS 阈值 0.45、每图上限 300。已加载的 `Classifier`、`Detector`、`InstanceSegmenter`、`Encoder` 与 `RoiEncoder` 均提供只读 `execution_summary`（`dict`）与 `explain()`，供程序与 `inferrt-benchmark` 读取实际设备、请求/已验证精度及会话工作区字节。批次与输出格式见 [model 组件](model.md)。

## 连续收帧，按需取结果

沿用上面的 `detector` 和 `image`。先提交两帧，再取结果，调度线程就有机会合批。只处理单帧时可以继续直接调用 `detector(image)`。

```python
with detector.stream(max_inflight=4, batch_size=2, batch_wait_ms=5) as stream:
    whole = stream.submit(image)
    crop = stream.submit(image[:, 100:600])

for request in (whole, crop):
    print(request.id, [obj.label for obj in request.result()])
print(stream.metrics().completed_batches)
```

`Classifier.stream(top_k=3)`、`Detector.stream()` 和 `InstanceSegmenter.stream()` 的结果类型与各自单图调用相同。提交返回后可改写原数组。默认上限 8 个未交付请求，逐帧执行，不等待合批。满载时 `submit` 抛出 `InferRTError`。退出 `with` 会排空已接收的帧。

`request.wait_for(20)` 最多等 20 毫秒，返回布尔值。要设置请求本身的时限，用 `stream.submit(image, deadline_ms=50)`。可通过 `done()` 查询交付状态，或用 `cancel()` 尝试取消。等待和解码会释放 GIL。每次 `result()` 都会解码，建议复用返回值。时限、取消与统计的边界见 [engine](engine.md)。

### 在 asyncio 中等待

分类、检测、实例分割和整图编码的请求都可以直接 `await`。要合批，先提交多帧再一起等待。`gather` 按传入顺序返回结果。

```python
import asyncio

async def inspect_pair(detector, image):
    async with detector.stream(batch_size=2, batch_wait_ms=5) as stream:
        whole = stream.submit(image)
        crop = stream.submit(image[:, 100:600])
        return await asyncio.gather(whole, crop)

whole, crop = asyncio.run(inspect_pair(detector, image))
```

已有事件循环时直接用 `await inspect_pair(detector, image)`。单帧可写 `hits = await stream.submit(image)`。创建流和提交快照仍同步执行。等待取值和退出 `async with` 时的排空使用 Python 3.9 及以上的 `asyncio.to_thread`，占用事件循环默认线程池。退出后仍可等待已提交的请求。

取消某次等待或触发 `asyncio.wait_for` 超时，不会取消原生请求，已经开始的后台等待仍会继续。其他协程可以继续等待同一请求。需要限制原生执行时请设置 `deadline_ms`，或显式调用 `request.cancel()`。原生取消和超时通过 `InferRTError` 报告，Python 等待本身被取消时收到 `asyncio.CancelledError`。

包含引擎的安装包为上述四种任务、流和请求提供类型提示。整图特征是 `float32` 数组，实例掩膜是 `uint8` 数组。其他原生接口的类型提示尚未完整覆盖。

## 取得每个对象的掩膜

```python
from pathlib import Path
import cv2
import inferrt as irt

segment = irt.InstanceSegmenter.load(
    "rf-detr-seg-nano.pt", model="rfdetr_seg_nano",
    labels=Path("assets/coco80.names").read_text().splitlines(), max_batch=2,
)
image = cv2.imread("assets/pics/bus.jpg")
for hit in segment(image, min_score=0.5):
    print(hit.label, hit.box, hit.score, cv2.countNonZero(hit.mask))
    foreground = cv2.bitwise_and(image, image, mask=hit.mask)

rows = segment.batch([image, image[:, 4:-4]], copy=False)
```

`hit.mask` 是与传入图像等大的二维 `uint8` 数组，前景为 255，可在下次推理后继续使用。不需要将掩膜贴回检测框。每个数组引用对应实例的掩膜存储，需要独立修改副本时使用 `hit.mask.copy()`。空列表表示没有对象达到条件。

已有 YOLOv8-Seg 引擎时可用 `irt.InstanceSegmenter.load("yolo.engine", labels=labels)`。用 `max_instances` 限制每图掩膜数量，`mask_threshold` 按原始 logit 指定。支持的输出布局和默认值见 [模型组件](model.md)。

## 用一张参考图给候选图排序

```python
import cv2
import inferrt as irt

encoder = irt.Encoder.load("dinov3_vits16.wts", model="dinov3_vits16", max_batch=2,
                           precision=irt.ModelPrecision.FP32)  # 默认 FP16，示例选用 FP32
image = cv2.imread("assets/pics/bus.jpg")
query = encoder(image[20:240, 40:360], copy=False)
candidates = [image, cv2.imread("assets/pics/dog.jpg"), image[:540]]
scores = encoder.batch(candidates) @ query
for i in scores.argsort()[::-1]:
    print(i, float(scores[i]))
```

`tests/python/test_encoder.py` 的 `test_cross_batch_embedding_accuracy` 用 DINOv3 ViT-S/16 对比同一图像及其裁剪在单张和双张批次下的归一化向量。CPU 和 CUDA 预处理分别验证。该用例要求 FP16 最大绝对差不超过 0.002，FP32 不超过 0.0003，两者的余弦相似度均至少为 0.9999。这些界限仅用于该模型与输入的回归测试。

输入为 BGR `uint8`，支持行间距。负步长等不兼容布局默认按需复制，`copy=False` 会拒绝此类输入。调用期间请勿改写像素。默认 `runtime="tensorrt:0"`、`preprocess="cpu"`、`max_batch=1`。也可选择 `preprocess="cuda"`。权重目录可只读，详见[构建缓存](../concepts/runtime_and_weights.md)。默认特征选择见 [整图编码](features.md#从-opencv-图像提取特征)，当前选择可查 `encoder.feature`。

单图返回一维 `float32` 向量，批量按输入顺序返回 `(N, feature_dim)`，空批次有零行。每行单独做 L2 归一化，上例的点积可用于比较非零向量的余弦相似度。长批次自动拆分，同一实例串行执行，下一次调用不会覆盖已有结果。

需要空间特征时，在加载时指定 `feature="x_norm_patchtokens"`，调用 `encoder(image, raw=True)` 或 `encoder.batch(candidates, raw=True)`。此时每张图保留 `encoder.feature_shape` 和模型原值。DINOv3 ViT-S/16 在 224 × 224 输入上每图得到 `(196, 384)`。省略 `raw=True` 会把整张图的所有补丁展平后一起归一化。

## 用一张裁剪图找到同图中的其他零件

`RegionMatcher` 接收已加载的编码器。下面用一枚螺丝作样本，在方向不同的候选中查找另一枚。

```python
import cv2
import inferrt as irt

image = cv2.imread("assets/pics/shape1.jpg")
encoder = irt.Encoder.load("dinov3_vits16.wts", model="dinov3_vits16",
                          feature="x_norm_patchtokens", max_batch=2)
matcher = irt.RegionMatcher(encoder)
roi = (85, 541, 283, 190)
x, y, w, h = roi
sample = image[y:y+h, x:x+w]
for hit in matcher.find(image, sample, exclude=roi, top_k=1):
    print(hit.bbox, hit.center, hit.score)
```

原图和样本都是 BGR `uint8`。样本可以来自另一张图。只有显式传入 `exclude` 才排除指定区域，无需记录数组来源。传 `copy=False` 可拒绝需要连续化的步长。输出框和排除框均为相对搜索图的 `(x, y, width, height)`。

已有默认全局编码器时，可以直接用 `irt.RegionMatcher(encoder)` 查找外观和尺寸接近的目标。需要适应旋转或尺度变化时选用上面的空间特征。两种模式的分数含义见[单图区域定位](features.md#单图区域定位)。

需要看清某个零件为何没出现在前几名时，可以把排名留下来。切换显示数量和分数线时无需重新编码，释放图像和模型后仍可复查。

```python
ranking = matcher.rank(image, sample, exclude=roi)
best = ranking.select(top_k=1)
review = ranking.select(top_k=32, min_score=0.5)
for item in ranking.candidates:
    print(item.rank or "重叠", item.source.name, item.match.bbox, item.match.score)
```

`candidates` 返回独立列表，包含被去重的框。`rank` 为 0 表示框重叠，其余名次从 1 开始。`proposal_score` 是原方法的候选分数，筛选使用复核后的 `match.score`。默认每个来源最多 32 个候选，`select` 不会扩大候选池。

对方向和尺寸固定的小件，可手动指定原分辨率灰度候选，仍由上面的空间编码器评分。这个选择不适合前面的旋转螺丝。

```python
board = cv2.imread("assets/pics/shape4.jpg")
part = (1192, 644, 28, 66)
x, y, w, h = part
small = matcher.rank(board, board[y:y+h, x:x+w], exclude=part,
                     source=irt.RegionSource.NCC, candidate_limit=32)
hits = small.select(top_k=32, min_score=0.5)
```

也可单独指定 `irt.RegionSource.SHAPE` 或 `irt.RegionSource.PATCH`。省略 `source` 时空间编码器合并这两个来源，全局向量编码器仅使用 NCC。

## 边收图边提取特征

沿用上面的 `encoder` 和 `query`，每收到一张图就可以提交。流复用已加载的模型，各自拥有执行会话。退出 `with` 会等已接收的帧处理完，之后仍能取值。

```python
with encoder.stream(batch_size=2, batch_wait_ms=5) as stream:
    first = stream.submit(image)
    second = stream.submit(image[20:240, 40:360])

for request in (first, second):
    print(float(request.result() @ query))
```

每次 `result()` 都返回独立的单图数组。需要原始张量时用 `encoder.stream(raw=True)`，形状为 `encoder.feature_shape`。提交前后的图像所有权、满载、取消与时限见[连续收帧](#连续收帧按需取结果)。

`batch_size` 不能超过 `encoder.max_batch`。使用 CUDA 预处理时，按最大原图的宽、高指定像素上限，例如 `encoder.stream(max_source_size=(1920, 1080))`。CPU 预处理可省略此限制。超过上限的图像会在 `submit` 时被拒绝，不占用队列。

## 将检测框直接交给区域编码器

沿用上面的 `detector`，每帧只传一次原图。无需裁图、保存文件或手动记录批次偏移。

```python
images = [cv2.imread(f"assets/pics/{name}.jpg") for name in ("bus", "dog")]
objects = detector.batch(images)
encoder = irt.RoiEncoder.load("dinov3_vits16.wts", max_batch=4, preprocess="cuda")
frames = [(image, [obj.box for obj in hits]) for image, hits in zip(images, objects)]
for hits, rows in zip(objects, encoder.batch(frames, return_details=True)):
    for i, vector in zip(rows.indices, rows.features):
        print(hits[i].label, vector.shape)
    for i, reason in rows.errors.items():
        print("被拒绝的区域", i, reason)
```

单帧使用 `encoder(image, regions)`。每个区域可以是半开矩形 `(x, y, width, height)` 或顶点序列 `[(x, y), ...]`。默认返回形状为 `(区域数, encoder.feature_dim)` 的 float32 矩阵，空区域列表保留零行。批量返回按帧排列的矩阵列表。默认遇到无效几何会报告从零开始的帧号和区域号。两种调用都可传 `return_details=True` 保留其余有效行及原始区域号。图像格式错误、模型和设备故障仍抛异常。

输入为 BGR uint8 数组。正行距切片可直接传入，负步长等不兼容布局默认整理后使用，`copy=False` 禁止这类复制。调用期间保持像素不变。同一 Python 编码器串行执行。默认用 TensorRT 设备 0、CPU 预处理和最多四个视图的批次。开启 `max_detail_views=2` 或 `3` 后，窄区域可使用多个视图。`encoder.stats()` 返回累计解码图数、视图数和推理批数。特征引擎使用[用户缓存](../concepts/runtime_and_weights.md)，权重所在目录可只读。

要同时取得向量和[本次执行的视图来源](features.md#追查一行向量来自哪些视图)，用下面的调用替换上例的 `batch` 循环。只查看配置可直接调用 `encoder.explain()`。

```python
trace = encoder.trace(frames)
print(trace.plan, trace.uploaded_frames)
for batch_id, batch in enumerate(trace.batches):
    for v in batch:
        print(batch_id, v.frame, v.region, v.view, v.crop, v.placement)
for rows in trace.frames:
    print(rows.indices, rows.features.shape, rows.errors)
```

两个输出矩形都按 `(x, y, width, height)` 表示。输入框也按相同约定传入。共享编码器时，直接读取每次返回的轨迹即可，无需计算累计计数器的差值。

## 一张图反复点选

用 OpenCV 读图。对同一张图反复改点或框时，保留 `encode` 返回的会话。

```python
import cv2
import inferrt as irt

image = cv2.imread("assets/pics/bus.jpg")
sam = irt.Segmenter.load("sam2.1_hiera_tiny.pt", model="sam2_1_hiera_tiny")
session = sam.encode(image)
first = session.predict(points=[(175, 490)], return_details=True)
mask = session.predict(box=(45, 230, 715, 490),
                       negative_points=[(540, 100)],
                       mask_input=first.low_res_logits)
cv2.imwrite("mask.png", mask)
print(first.score, sam.encoding_count)
```

点和框使用输入图像的像素坐标。框为 `(x, y, width, height)`，占两个提示位置。原生模型共 16 个位置。`predict` 默认返回原图大小的 `uint8` 数组，前景值为 255。`return_details=True` 另外提供质量估计 `score` 和下一轮可用的 `low_res_logits`。传入 `mask_input` 时使用这张低分辨率浮点图，保留连续值。

SAM 原生构图版本 4 使用 TensorRT 归一化算子。已在 EdgeSAM 的旧版 FP16 引擎上观察到点提示和框提示返回全零掩膜。已有 `.engine` 不会因更新 SDK 自动改变。保留原引擎及清单，使用相同的原始权重另存新引擎。用带真值的图片验证后再切换。只剩旧引擎时无法从中恢复原始权重。

```python
from pathlib import Path
import inferrt as irt

output = Path("rebuilt-sam")
output.mkdir(exist_ok=False)
config = irt.ModelConfig()
config.precision = irt.ModelPrecision.FP16
model = irt.create_model("edge_sam", config=config)
model.build("edge_sam.wts")
model.save(str(output / "edge_sam.engine"))
```

单次预测直接用 `sam.predict(image, points=[(175, 490)])`。完整五输入引擎或图的 `sam.can_encode` 为假，只支持直接预测。加载时指定图所对应的模型名，SAM 2 系列使用正方形拉伸，EdgeSAM 和 SAM v1 使用长边缩放。默认 `preprocess="cpu"`，可显式指定 `"cuda"`。

`sam.reload(path)` 沿用当前配置，失败时旧模型仍可用。切换成功后，原会话仍绑定原来的模型和图像。会话保留设备特征和对应模型的资源，用完请释放引用。见 [features](features.md)。

## 1. inferrt_model_py 核心 API

- **特性标志与异常**：`inferrt_model_py` 与 `inferrt_image_py` 均导出模块属性 `tensorrt_enabled`、`onnxruntime_enabled`、`openvino_enabled` 以反映编译期开启的后端；异常类型 `InferRTError` 映射自 C++ `irt::Exception`。
- **模型配置 (`ModelConfig`) 与运行目标 (`ModelRuntime`)**：
  - `ModelRuntime` 支持 `"tensorrt:0"`、`"onnxruntime:cpu"`、`"openvino:0"`、`"cpu"`、`"gpu:0"`；
  - `ModelConfig` 可读写 `num_classes`、`input_shape`、`input_shapes`、`input_tensor_names`、`output_tensor_names`、`feature_tensor_names`、`feature_only`、`dynamic_batch`、`dynamic_batch_range`、`runtime`、`precision`（`ModelPrecision.FP32` / `FP16`）。
- **模型生命周期与执行 (`Model`)**：
  - `create_model(name, config=None)`、`is_supported_model(name)`、`get_registered_model_names()`；
  - `build(weights)`、`load(engine)`、`save(engine)`、`build_or_load(weights)`、`set_tensor_shape(name, shape)`、`tensor_shape(name)`、`tensor_dtype(name)`；
  - `infer(inputs, outputs, non_blocking=False)`：接收 NumPy `ndarray`、序列或 `dict`；`outputs` 为 `None` 时自动分配返回，并在 `Model` 实例内复用设备端 `staging` 缓冲区以减少热路径分配（可通过只读属性 `staging_allocations` 观测累计分配次数，或调用 `clear_staging_buffers()` 主动释放）；非 TensorRT 后端自动走宿主缓冲区路径；
  - `infer_v2(inputs, outputs, stream_ptr=None, non_blocking=False)`：仅 TensorRT 后端支持，基于 `__dlpack__` 零拷贝绑定 PyTorch GPU 张量与外部 CUDA 流（`outputs` 必须由调用方预分配）；
  - `forward_features(inputs, non_blocking=False)`：返回 `featureOnly` 导出的单个 `ndarray` 或名称字典 `dict[str, ndarray]`。

## 2. inferrt_ops_py 核心 API

- **聚类**：`dbscan(samples, DBSCANConfig)`、`hdbscan(samples, HDBSCANConfig)`，支持 `ClusteringAlgorithm`（`Brute`/`KDTree`/`BallTree`）与 `ClusteringMetric`（`Cosine` 仅支持 `Brute`）。
- **曲线拟合与样条**：`fit_bezier_curve`、`evaluate_bezier_curve`、`make_interp_spline`、`splprep`、`evaluate_b_spline`。
- **NumPy 经典算子**：`nms(boxes, scores, iou_threshold)`、`roi_align(input, rois, output_size, spatial_scale=1.0, sampling_ratio=-1, aligned=False)` 与 `RoIAlign` 类（底层张量均使用 `xyxy` 坐标契约）。
- **有状态 GPU 算子与 DLPack 异构零拷贝算子 (`NMS` / `nms_v2` / `roi_align_v2`)**：
  - `NMS()`：有状态 CUDA NMS 类，跨调用复用 `cvcuda::NMS` 设备工作区与标量计数器（可通过 `workspace_stats()` 检查 `allocation_count` 稳态零分配）；
  - `nms_v2` / `roi_align_v2`：要求连续行主序 `float32` DLPack 张量且输入位于同一设备；CUDA 张量直接分派至 `cvcuda::nms` / `cvcuda::roiAlign` 并懒导入 `torch.empty` 在输入设备分配输出（`nms_v2` 会同步拷回 `keep_count` 裁剪返回切片）；CPU 张量走 `ops` 路径。

## 最小使用示例

```python
import numpy as np
import inferrt_model_py as irt_model

cfg = irt_model.ModelConfig()
cfg.precision = irt_model.ModelPrecision.FP16
model = irt_model.create_model("resnet18", cfg)
model.build_or_load("resnet18.wts")

x = np.zeros((1, 3, 224, 224), dtype=np.float32)
logits = model.infer(x, None)
```

```{tip}
**Windows `sys.path` 注意事项**：在开发构建树运行 Python 脚本时，请将 `build/<预设名>/bin`（或安装包的 `bin` 目录）置于 `sys.path` 首位（同时避免加载旧的 `lib` 副本），并确保第三方 DLL 已部署至同一 `bin` 目录。
```
