# 模板匹配与测量基准

[基准入口](BenchmarkShapeTemplateMatcher.cpp) 包含有向梯度内核、模板搜索与几何测量。构建 `inferrt_benchmark_shape_template` 后可用 `--benchmark_filter` 选择用例。

## 同一模板连续搜索四次

在仓库根运行 [repeated_search.py](repeated_search.py)。把安装包的 `bin` 加入 `PYTHONPATH` 后执行

```powershell
python benchmark/shape_template/repeated_search.py build/repeated.json
```

脚本以 OpenCV 读取 3703 × 2000 的 `shape2.jpg`，在 (949, 75, 460, 163) 学习零旋转模板。每组按固定顺序执行四组手工指定的阈值、数量和排除条件。计时含一次准备和四次搜索（直查则每次重建）至 Python 收到结果列表，排除解码、学习、预热和字段校验。逐次核对顺序、中心、角度、尺度、分数及变换矩阵。JSON 保留原始毫秒数及参考命中。

Windows Release，i7-14700KF，Python 3.12，OpenCV C++ 4.8。未限制核心时长进程出现明显耗时跳变。以下对照将测试进程亲和掩码固定为 0xFFFF。分别使用 `--matcher ShapeMatcher` 和 `--matcher NccMatcher`。A 为旧包直查，B 为新包直查，两者用 `--method direct`，C 为新包复用，用 `--method prepared`。按 ABC、BCA、CAB 轮换，每次新进程 `--repeats 3`，汇总每条路径九组的中位数。

| 四次搜索 | A 毫秒 | B 毫秒 | C 毫秒 | 逐次命中数 |
|---|---:|---:|---:|---|
| Shape | 385.51 | 382.97 | 236.28 | 1、0、1、0 |
| NCC | 940.49 | 934.52 | 915.22 | 1、5、3、2 |

三条路径结果完全一致。Shape 复用较旧版耗时降低 38.7%。NCC 降低 2.7%，波动区间重叠，不能据此承诺稳定加速。只对这一张图和四组条件计时，未评估召回率。

## NCC 候选精化

以前一节已支持 `prepare` 的版本为基线，保持同一机器、构建和进程亲和掩码。固定角度时每次查找只保留当前层的旋转模板。逆组合高斯–牛顿法按需建立一次模板梯度、法矩阵逆和亮度统计量，每个候选仍独立估计亮度与位姿。

| 一组操作的中位耗时 | 优化前 ms | 优化后 ms | 降幅 |
|---|---:|---:|---:|
| 16 个平移目标，二次插值 | 9.48 | 8.14 | 14.2% |
| 16 个平移目标，逆组合高斯–牛顿 | 17.35 | 13.16 | 24.1% |
| 实拍图，四次直查 | 938.97 | 826.13 | 12.0% |
| 实拍图，一次准备加四次查找 | 912.30 | 778.49 | 14.7% |

[NccCopies](BenchmarkShapeTemplateMatcher.cpp) 使用 64 × 64 灰度模板，平移小数部分为 (0.25, 0.375)，在 384 × 384 搜索图中核对 16 个命中。每次计时从调用模型的 `find` 到返回结果，含建图与精化，不含学习。使用以下参数重复七轮。

```powershell
build/cpu-vision/bin/inferrt_benchmark_shape_template.exe --benchmark_filter=NccCopies --benchmark_min_time=0.2s --benchmark_repetitions=7
```

实拍图沿用上一节的四组条件，使用 `--matcher NccMatcher --repeats 3` 按旧、新、新、旧顺序分别启动进程，每条路径共六组。新旧包的结果和变换矩阵一致。此处只测固定角度，不能外推到多角度扫描。

## 单帧多量具检查

[InspectLines](BenchmarkShapeTemplateMatcher.cpp) 在 1920 × 1080 灰度或 BGR 图上测量不同位置的水平亮边。每条线放置 24 把卡尺，每次计时包含完整的 `Inspection::run` 和结果交付，排除造图、计划创建及预热。预热要求每条线均在一像素公差内。

```powershell
build/cpu-vision/bin/inferrt_benchmark_shape_template.exe --benchmark_filter=InspectLines --benchmark_min_time=0.2s --benchmark_repetitions=7
```

同上方 Windows Release 环境，测试进程使用 0xFFFF 亲和掩码。七轮实际耗时中位数如下，单位为毫秒。

| 输入与量具数 | 旧版 | 仅共享帧通道 | 再共享导数核并预留网格容量 |
|---|---:|---:|---:|
| 灰度，16 条线 | 0.933 | 0.918 | 0.777 |
| BGR，1 条线 | 0.509 | 0.498 | 0.479 |
| BGR，16 条线 | 8.039 | 1.479 | 1.270 |

同通道彩色多量具的主要收益来自省去重复整图转换。每个量具内的卡尺共用高斯导数核，采样位置和强度剖面仍逐把计算。混合通道可能需要同时保存最多三个单通道平面。单线计时不作为稳定加速承诺。

## 直线和短弧拟合

[FitPoints](BenchmarkShapeTemplateMatcher.cpp) 构造带正弦扰动和周期性离群点的直线及一弧度圆弧。直线使用 Tukey，圆弧使用 GeometricTukey。计时覆盖输入校验、采样、迭代、内点与几何结果返回，不含造点。预热核对直线起点或圆半径。与前述相同的 Windows Release 环境及 0xFFFF 亲和掩码下，七轮墙钟耗时中位数如下。

```powershell
build/cpu-vision/bin/inferrt_benchmark_shape_template.exe --benchmark_filter=FitPoints --benchmark_min_time=0.2s --benchmark_repetitions=7
```

| 输入和采样 | 旧版 µs | 新版 µs | 耗时降幅 |
|---|---:|---:|---:|
| 直线，64 点全部使用 | 4.052 | 2.277 | 43.8% |
| 直线，8192 点取 64 点 | 148.294 | 15.642 | 89.5% |
| 短弧，64 点全部使用 | 26.107 | 20.957 | 19.7% |
| 短弧，8192 点取 64 点 | 844.521 | 35.896 | 95.7% |

两版使用相同取样上限。新版只对选中的点迭代，所有原始点仍做有限性检查。全量输入的收益较小，不能套用稀疏采样的加速比。

另用同一 C++ 消费程序分别加载两个安装包，每包启动三个独立进程。先写满 200 万个双精度点，横坐标为点序号除以点数，纵坐标为横坐标的两倍加三。记录 Windows `PeakWorkingSetSize`，执行一次 `fitLine`，限制 64 点，核对 64 个内点和 RMS 小于 1e-9 后再记录。两次读数的差值中位数从 32,063,488 降至 61,440 字节。该差值反映进程峰值工作集变化，不能用于推算精确分配量。

## 从一个样本定位同图的其他实例

以下命令从仓库根目录运行，使用启用 Python 的 CPU 视觉构建和可选的 DINO 命令行程序。权重与临时图库在基准进程的临时目录中使用。只测传统定位时将方法改为 `shape,ncc,opencv` 并省略 DINO 程序、配置和权重。

```powershell
$env:PYTHONPATH = "$PWD/build/cpu-vision/bin"
python tools/benchmark_match.py --dataset assets/数据/标注数据 --methods shape,ncc,opencv,dino-region `
  --dino-cli build/full/bin/inferrt_sample_dino_region_search.exe `
  --profile samples/features/dino_region_search/profiles/dinov3_vits16.json `
  --weights D:/Models/dinov3/dinov3_vits16.wts --top-k 20 --min-score 0.5 --output build/bench-snapshot
```

[基准程序](../../tools/benchmark_match.py) 生成 `match.json`、`match.csv`、`match.md`。JSON 保留原始候选、查询、配置和权重摘要。[评估器](../../tools/evaluate_region_search.py) 对同类别其他标注做一对一匹配，IoU 至少 0.5。原始召回先取前 20 名再去掉源框，有效召回从最多 21 个候选中先排除源框再取前 20 名。多个候选覆盖源框时可能不足 20 个。该口径独立于 SDK 内部的排除选项。

### 同图样本实测

3 张有标注的图产生 50 次查询和 716 对有向正例。四种方法均完成全部查询。传统方法使用灰度图、固定朝向、分数阈值 0.5。DINOv3 ViT-S/16 使用原图、默认配置及同图候选限制，按排序返回。运行环境为 Windows x64、MSVC Release、OpenCV C++ 4.8、Python cv2 4.13、TensorRT 11.5。时间单位为毫秒，模板搜索不含学习时间，DINO 使用 CLI 报告的查询耗时，不含建库。各方法的计时范围不同。

| 方法 | 原始召回 | 有效召回 | 六类平均有效召回 | 至少一次命中 | P50 | P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shape | 45.67% | 46.51% | 35.87% | 56% | 106.92 | 217.80 |
| NCC | 90.36% | 91.06% | 69.68% | 94% | 115.52 | 614.88 |
| OpenCV | 90.36% | 91.06% | 69.68% | 94% | 46.10 | 133.49 |
| DINO Region | 82.68% | 84.22% | 64.89% | 94% | 2820.21 | 3420.58 |

下表记录排除自身后的命中对数。保留标注中的原始标签 `4`。

| 标签 | 正例 | Shape | NCC | OpenCV | DINO Region |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 2 | 0 | 2 | 2 | 2 |
| 大电容 | 6 | 2 | 2 | 2 | 2 |
| 小电容 | 380 | 310 | 322 | 322 | 302 |
| 小芯片 | 20 | 20 | 20 | 20 | 17 |
| 电阻 | 306 | 1 | 306 | 306 | 280 |
| 长螺丝 | 2 | 0 | 0 | 0 | 0 |

电阻和小电容占 686/716 对。图片未穷尽标注，空标注也没有负例保证。这些结果只描述当前同图任务，不能推导误报率或跨图泛化能力。

## 直接用 RegionMatcher 定位

在启用模型的安装目录运行下面的命令。把 `build/rm-install` 换成实际安装路径，使用构建选定的 Python。权重复制到临时目录后建引擎。

```powershell
$env:PYTHONPATH = "$PWD/build/cap-install/bin"
$env:PATH = "$env:PYTHONPATH;$env:PATH"
python tools/benchmark_match.py --dataset assets/数据/标注数据 --methods region-matcher `
  --model dinov3_vits16 --weights D:/Models/dinov3/dinov3_vits16.wts `
  --top-k 20 --min-score 0.5 --output build/cap-benchmark
```

此入口使用 BGR 原图和 `x_norm_patchtokens`，最大批次为 2。计时从带排除框的 `rank` 到 `select` 返回，包含样本编码、候选搜索和复核。读图、模型构建、候选导出与评估另计。JSON 的 `exclude_at_search` 标明搜索阶段已排除样本，无法据此恢复包含源框的排名。上表的排名和时延口径不同。

本机 TensorRT 运行 50 次查询，48 次首项命中，另 2 次第二项命中。前 20 名按 IoU 至少 0.5 一对一计数，长螺丝 2/2、电阻 306/306、大电容 6/6、小电容 316/380、小芯片 20/20、标签 `4` 2/2。合计 652/716。与旧安装包的 `find` 对照，50 次返回框与顺序均相同，最大分差 2.39 × 10⁻⁷ 以内。

### 定位遗漏发生在哪一步

`match.json` 中 `methods["region-matcher"]` 及每条 `responses` 的 `region_counts` 将标注对分为五组。每步重新求最大一对一匹配，相邻步骤的数量差表示该步损失的覆盖量。它不能唯一指定重叠标注中的哪一个被丢弃。

| 字段 | 解释 | 默认模式 |
|---|---|---:|
| `no_candidate` | 复核后的全部候选仍无法覆盖，含框位置偏差或候选限额造成的遗漏 | 9 |
| `suppressed` | 跨候选去重时损失 | 0 |
| `below_score` | 最低分筛选时损失 | 0 |
| `beyond_k` | 排名截断时损失 | 55 |
| `returned` | 返回框覆盖的标注对 | 652 |

每次查询的 `candidates` 保存来源、原方法分数、复核分数、去重后名次和半开端点框 `[x0, y0, x1, y1]`。在仓库根运行下面的代码可以只用 JSON 复查前 32 名，无需模型或 GPU。

```python
import json
import sys
from pathlib import Path

sys.path.insert(0, "tools")
from benchmark_match import region_counts

data = json.loads(Path("build/cap-benchmark/match.json").read_text(encoding="utf-8"))
report = data["methods"]["region-matcher"]
targets = {q["request_id"]: q["targets"] for q in data["queries"]}
print(sum(region_counts(r["candidates"], targets[r["request_id"]], 32, 0.5)["returned"]
          for r in report["responses"]))
```

同一快照前 32 名覆盖 707/716，其中小电容 371/380。手动对照时，在上述基准命令中增加 `--region-source ncc` 并改用另一个输出目录。此时小电容前 20 名为 307/380，前 32 名为 379/380，但长螺丝为 0/2。该选择只搜索平移。默认仍为形状和补丁联合定位。标注未穷尽，不能把未标注的相似零件当作误报。

## 同心边量具

```powershell
python benchmark/shape_template/paired_gauge.py --output build/gauge.csv
```

[配对实验](paired_gauge.py) 用同一帧分别测两档阈值。按 `group,gray,sigma,seed` 配对。判定、量值误差、缺测分开核对，实验条件及参照结果见[同心边审计](../../docs/architecture-review.md#paired)。
