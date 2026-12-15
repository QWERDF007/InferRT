"""InferRT Python 绑定集成测试的 pytest 公共 fixture 与命令行选项。

命令行参数（由 ``pytest_addoption`` 注册）:
    --inferrt-build-dir: CMake 构建目录，含 ``inferrt_model_py`` 与 sample 可执行文件。
        默认空字符串，表示使用 ``INFERRT_BUILD_DIR`` 或 ``<repo>/build``。
    --inferrt-rtol: 分类/infer_v2 张量比对相对容差。默认 ``1e-6``。
    --inferrt-atol: 分类/infer_v2 张量比对绝对容差。默认 ``5e-2``。
    --inferrt-feature-rtol: 特征提取张量比对相对容差。默认 ``1e-4``。
    --inferrt-feature-atol: 特征提取张量比对绝对容差。默认 ``1.5e-1``。
    --inferrt-model-root: 真实模型根目录。默认 ``INFERRT_MODEL_ROOT`` 或 ``F:/models``。
    --inferrt-lingbot-vision-root: LingBot-Vision checkpoint 目录。默认 ``INFERRT_LINGBOT_VISION_ROOT``
        或 ``F:/models/lingbot-vision``。
    --inferrt-lingbot-vision-repo: LingBot-Vision 源码目录。默认 ``INFERRT_LINGBOT_VISION_REPO``
        或 ``F:/Github/lingbot-vision``。
    --inferrt-ultralytics-repo: 本地 ultralytics 仓库。默认 ``INFERRT_ULTRALYTICS_REPO`` 或
        ``F:/Github/CV/ultralytics``。
    --inferrt-yolov5-repo: 本地 YOLOv5 仓库。默认 ``INFERRT_YOLOV5_REPO`` 或
        ``F:/Github/CV/yolov5``。
    --inferrt-sam-root: 本地 Segment Anything v1 仓库。默认 ``INFERRT_SAM_ROOT`` 或
        ``F:/Github/SAM-based/segment-anything``。
    --inferrt-sam2-root: 本地 SAM2 仓库。默认 ``INFERRT_SAM2_ROOT`` 或 ``F:/Github/SAM-based/sam2``。
    --inferrt-edge-sam-root: 本地 EdgeSAM 仓库。默认 ``INFERRT_EDGE_SAM_ROOT`` 或
        ``F:/Github/SAM-based/EdgeSAM``。
    --inferrt-edge-sam-checkpoint: EdgeSAM checkpoint。默认 ``INFERRT_EDGE_SAM_CHECKPOINT`` 或
        ``<model-root>/SAM/edge_sam.pth``。

环境变量:
    INFERRT_BUILD_DIR: 未传 ``--inferrt-build-dir`` 时使用的构建目录路径。
    INFERRT_MODEL_ROOT: 未传 ``--inferrt-model-root`` 时使用的真实模型根目录。
    INFERRT_LINGBOT_VISION_ROOT: 未传 ``--inferrt-lingbot-vision-root`` 时使用的 LingBot-Vision checkpoint 目录。
    INFERRT_LINGBOT_VISION_REPO: 未传 ``--inferrt-lingbot-vision-repo`` 时使用的 LingBot-Vision 源码目录。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# 仓库根目录：tests/python -> tests -> InferRT
ROOT = Path(__file__).resolve().parents[2]
SAMPLES_PYTHON = ROOT / "samples" / "model" / "python"

SAMPLE_MODULE_PATHS = (
    SAMPLES_PYTHON,
)

for module_path in reversed(SAMPLE_MODULE_PATHS):
    module_path_text = str(module_path)
    if module_path_text in sys.path:
        sys.path.remove(module_path_text)
    sys.path.insert(0, module_path_text)

from helpers.model_integration import resolve_model_file  # noqa: E402
from helpers.vision import ensure_module_path, preprocess_image  # noqa: E402

from helpers.runtime import default_build_dir, project_root  # noqa: E402


def pytest_addoption(parser: pytest.Parser) -> None:
    """注册 InferRT 测试专用的命令行参数。

    Args:
        parser: pytest 内置的参数解析器。

    注册的选项见本模块顶部 docstring；可通过 ``pytest.ini`` 的 ``addopts`` 设置默认值。
    """

    parser.addoption(
        "--inferrt-build-dir",
        action="store",
        default="",
        help="包含 inferrt_model_py 的 CMake 构建目录（特征 parity 另需 sample 可执行文件）",
    )
    parser.addoption(
        "--inferrt-rtol",
        action="store",
        type=float,
        default=1e-6,
        help="张量比对的相对容差（numpy.allclose 的 rtol）",
    )
    parser.addoption(
        "--inferrt-atol",
        action="store",
        type=float,
        default=5e-2,
        help="分类/infer_v2 张量比对的绝对容差（numpy.allclose 的 atol）",
    )
    parser.addoption(
        "--inferrt-feature-rtol",
        action="store",
        type=float,
        default=1e-4,
        help="特征提取张量比对的相对容差（numpy.allclose 的 rtol）",
    )
    parser.addoption(
        "--inferrt-feature-atol",
        action="store",
        type=float,
        default=1.5e-1,
        help="特征提取张量比对的绝对容差（numpy.allclose 的 atol）",
    )
    parser.addoption(
        "--inferrt-compare-runtime",
        action="store",
        default="",
        help="Comma-separated runtimes to compare: tensorrt, onnx, openvino. Case-insensitive.",
    )
    parser.addoption(
        "--inferrt-model-dir-families",
        action="store",
        default="resnet,dinov2,dinov3",
        help="要扫描的 model-root 子目录，逗号分隔，例如 resnet,dinov2,dinov3",
    )
    parser.addoption(
        "--inferrt-model-dir-max-cases",
        action="store",
        type=int,
        default=0,
        help="最多运行的 checkpoint 用例数；0 表示运行全部",
    )
    parser.addoption(
        "--inferrt-dinov2-hub-repo",
        action="store",
        default="",
        help="可选的本地 facebookresearch/dinov2 torch.hub 仓库，供 model-dir parity 离线加载",
    )
    parser.addoption(
        "--inferrt-compare-devices",
        action="store",
        default="gpu",
        help="后端对比设备，逗号分隔：cpu、gpu，或 cpu,gpu",
    )
    parser.addoption(
        "--inferrt-strict-skips",
        action="store_true",
        default=False,
        help="将非 optional_resource/optional_backend 的 integration/slow skip 视为失败，并输出测试统计",
    )
    parser.addoption(
        "--inferrt-model-root",
        action="store",
        default="",
        help="真实模型根目录；默认 INFERRT_MODEL_ROOT 或 F:/models",
    )
    parser.addoption(
        "--inferrt-lingbot-vision-root",
        action="store",
        default="",
        help="LingBot-Vision checkpoint 目录；默认 INFERRT_LINGBOT_VISION_ROOT 或 F:/models/lingbot-vision",
    )
    parser.addoption(
        "--inferrt-lingbot-vision-repo",
        action="store",
        default="",
        help="LingBot-Vision 源码目录；默认 INFERRT_LINGBOT_VISION_REPO 或 F:/Github/lingbot-vision",
    )
    parser.addoption(
        "--inferrt-ultralytics-repo",
        action="store",
        default="",
        help="本地 ultralytics 仓库路径；默认 INFERRT_ULTRALYTICS_REPO 或 F:/Github/CV/ultralytics",
    )
    parser.addoption(
        "--inferrt-yolov5-repo",
        action="store",
        default="",
        help="本地 YOLOv5 仓库路径；默认 INFERRT_YOLOV5_REPO 或 F:/Github/CV/yolov5",
    )
    parser.addoption(
        "--inferrt-sam-root",
        action="store",
        default="",
        help="本地 segment-anything 仓库路径；默认 INFERRT_SAM_ROOT 或 F:/Github/SAM-based/segment-anything",
    )
    parser.addoption(
        "--inferrt-sam2-root",
        action="store",
        default="",
        help="本地 SAM2 仓库路径；默认 INFERRT_SAM2_ROOT 或 F:/Github/SAM-based/sam2",
    )
    parser.addoption(
        "--inferrt-edge-sam-root",
        action="store",
        default="",
        help="本地 EdgeSAM 仓库路径；默认 INFERRT_EDGE_SAM_ROOT 或 F:/Github/SAM-based/EdgeSAM",
    )
    parser.addoption(
        "--inferrt-rfdetr-root",
        action="store",
        default="",
        help="本地 RF-DETR 仓库路径；默认 INFERRT_RFDETR_ROOT 或 F:/Github/CV/rf-detr",
    )
    parser.addoption(
        "--inferrt-edge-sam-checkpoint",
        action="store",
        default="",
        help="EdgeSAM checkpoint 路径；默认 INFERRT_EDGE_SAM_CHECKPOINT 或 <model-root>/SAM/edge_sam.pth",
    )


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """仓库根目录路径（session 级，全测试共享）。

    Returns:
        Path: InferRT 仓库根目录的绝对路径。
    """

    return project_root()


@pytest.fixture(scope="session")
def build_dir(repo_root: Path, pytestconfig: pytest.Config) -> Path:
    """CMake 构建目录。

    Args:
        repo_root: 仓库根目录，用于解析默认 ``<repo>/build``。
        pytestconfig: pytest 配置对象，读取 ``--inferrt-build-dir``。

    Returns:
        Path: 已解析的构建目录绝对路径。

    目录不存在时对依赖本 fixture 的测试执行 ``pytest.skip``。
    """

    override = pytestconfig.getoption("--inferrt-build-dir")
    path = Path(override).resolve() if override else default_build_dir(repo_root)
    if not path.exists():
        pytest.skip(f"Build directory not found: {path}")
    return path


@pytest.fixture(scope="session")
def irt_module(build_dir: Path):
    """已配置 DLL 搜索路径并导入的 ``inferrt_model_py`` 模块。

    Args:
        build_dir: 构建目录，用于 ``ensure_module_path`` 加载 ``.pyd``/``.so`` 及依赖。

    Returns:
        module: ``inferrt_model_py`` 模块对象（别名 ``irt``）。
    """

    ensure_module_path(build_dir)
    import inferrt_model_py as irt

    return irt


@pytest.fixture(scope="session")
def ops_module(build_dir: Path):
    """已配置 DLL 搜索路径并导入的 ``inferrt_ops_py`` 模块。"""

    ensure_module_path(build_dir)
    import inferrt_ops_py as ops

    return ops


@pytest.fixture(scope="session")
def default_image(repo_root: Path) -> Path:
    """默认测试图片路径。

    Args:
        repo_root: 仓库根目录。

    Returns:
        Path: ``assets/pics/dog.jpg`` 的绝对路径。

    文件不存在时对依赖本 fixture 的测试执行 ``pytest.skip``。
    """

    image_path = repo_root / "assets" / "pics" / "dog.jpg"
    if not image_path.exists():
        pytest.skip(f"Default test image missing: {image_path}")
    return image_path


@pytest.fixture(scope="session")
def input_tensor(default_image: Path):
    """经 ImageNet 预处理后的输入张量。

    Args:
        default_image: 待预处理的图片路径。

    Returns:
        np.ndarray: 形状 ``(1, 3, 224, 224)`` 的 ``float32`` 张量（NCHW）。
    """

    return preprocess_image(default_image)


@pytest.fixture(scope="session")
def tolerances(pytestconfig: pytest.Config) -> tuple[float, float]:
    """分类/infer_v2 张量数值比对的容差对。

    Args:
        pytestconfig: pytest 配置对象，读取 ``--inferrt-rtol`` 与 ``--inferrt-atol``。

    Returns:
        tuple[float, float]: ``(rtol, atol)``，供 ``assert_tensors_close`` 使用。
    """

    return pytestconfig.getoption("--inferrt-rtol"), pytestconfig.getoption("--inferrt-atol")


@pytest.fixture(scope="session")
def feature_tolerances(pytestconfig: pytest.Config) -> tuple[float, float]:
    """特征提取张量数值比对的容差对（比分类更宽松，因跨框架中间层差异更大）。

    Args:
        pytestconfig: pytest 配置对象，读取 ``--inferrt-feature-rtol`` 与
            ``--inferrt-feature-atol``。

    Returns:
        tuple[float, float]: ``(rtol, atol)``。
    """

    return pytestconfig.getoption("--inferrt-feature-rtol"), pytestconfig.getoption("--inferrt-feature-atol")


_RUNTIME_ALIASES = {
    "tensorrt": "TENSORRT",
    "trt": "TENSORRT",
    "onnx": "ONNXRUNTIME",
    "onnxruntime": "ONNXRUNTIME",
    "ort": "ONNXRUNTIME",
    "openvino": "OPENVINO",
    "ov": "OPENVINO",
}


@pytest.fixture(scope="session")
def compare_runtimes(pytestconfig: pytest.Config) -> list[str]:
    """Runtimes selected by --inferrt-compare-runtime."""

    raw = pytestconfig.getoption("--inferrt-compare-runtime")
    values = [item.strip().lower() for item in raw.split(",") if item.strip()]
    invalid = sorted(set(values) - set(_RUNTIME_ALIASES))
    if invalid:
        allowed = "tensorrt, onnx, openvino"
        raise pytest.UsageError(
            f"Unsupported --inferrt-compare-runtime value(s): {', '.join(invalid)}; allowed: {allowed}"
        )
    runtimes = [_RUNTIME_ALIASES[value] for value in values]
    return list(dict.fromkeys(runtimes))


@pytest.fixture(scope="session")
def compare_devices(pytestconfig: pytest.Config) -> list[str]:
    """Devices selected for optional backend parity."""

    raw = pytestconfig.getoption("--inferrt-compare-devices")
    devices = [item.strip().lower() for item in raw.split(",") if item.strip()]
    invalid = sorted(set(devices) - {"cpu", "gpu"})
    if invalid:
        raise pytest.UsageError(f"Unsupported --inferrt-compare-devices value(s): {', '.join(invalid)}")
    if not devices:
        raise pytest.UsageError("--inferrt-compare-devices must contain cpu, gpu, or both")
    return list(dict.fromkeys(devices))


def _configured_path(pytestconfig: pytest.Config, option: str, env_name: str, default: str) -> Path:
    """解析 pytest 选项、环境变量与默认路径三层配置。

    Args:
        pytestconfig: pytest 配置对象。
        option: 命令行选项名。
        env_name: 环境变量名。
        default: 二者均为空时使用的默认路径。

    Returns:
        Path: 解析后的绝对路径。
    """

    value = pytestconfig.getoption(option) or os.environ.get(env_name) or default
    return Path(value).expanduser().resolve()


@pytest.fixture(scope="session")
def model_root(pytestconfig: pytest.Config) -> Path:
    """真实模型根目录，默认指向 ``F:/models``。

    Args:
        pytestconfig: pytest 配置对象，用于读取 ``--inferrt-model-root``。

    Returns:
        Path: 已存在的模型根目录；不存在时跳过依赖真实权重的集成测试。
    """

    path = _configured_path(pytestconfig, "--inferrt-model-root", "INFERRT_MODEL_ROOT", "F:/models")
    if not path.exists():
        pytest.skip(f"Model root not found: {path}")
    return path


@pytest.fixture(scope="session")
def lingbot_vision_root(pytestconfig: pytest.Config) -> Path:
    """LingBot-Vision checkpoint 目录。"""

    path = _configured_path(
        pytestconfig,
        "--inferrt-lingbot-vision-root",
        "INFERRT_LINGBOT_VISION_ROOT",
        "F:/models/lingbot-vision",
    )
    if not path.exists():
        pytest.skip(f"LingBot-Vision model root not found: {path}")
    return path


@pytest.fixture(scope="session")
def lingbot_vision_repo(pytestconfig: pytest.Config) -> Path:
    """LingBot-Vision 上游源码目录，用于构造 PyTorch 参考模型。"""

    path = _configured_path(
        pytestconfig,
        "--inferrt-lingbot-vision-repo",
        "INFERRT_LINGBOT_VISION_REPO",
        "F:/Github/lingbot-vision",
    )
    if not (path / "lingbot_vision").is_dir():
        pytest.skip(f"LingBot-Vision source package not found: {path / 'lingbot_vision'}")
    return path


@pytest.fixture(scope="session")
def ultralytics_repo(pytestconfig: pytest.Config) -> Path:
    """本地 ultralytics 仓库路径，用于未安装包时导出 YOLO 权重。"""

    return _configured_path(
        pytestconfig,
        "--inferrt-ultralytics-repo",
        "INFERRT_ULTRALYTICS_REPO",
        "F:/Github/CV/ultralytics",
    )


@pytest.fixture(scope="session")
def yolov5_repo(pytestconfig: pytest.Config) -> Path:
    """本地 YOLOv5 仓库路径，用于旧版 YOLOv5 checkpoint parity。"""

    return _configured_path(
        pytestconfig,
        "--inferrt-yolov5-repo",
        "INFERRT_YOLOV5_REPO",
        "F:/Github/CV/yolov5",
    )


@pytest.fixture(scope="session")
def sam_root(pytestconfig: pytest.Config) -> Path:
    """本地 Segment Anything v1 仓库路径，用于导出 SAM v1 权重。"""

    return _configured_path(
        pytestconfig,
        "--inferrt-sam-root",
        "INFERRT_SAM_ROOT",
        "F:/Github/SAM-based/segment-anything",
    )


@pytest.fixture(scope="session")
def sam2_root(pytestconfig: pytest.Config) -> Path:
    """本地 SAM2 仓库路径，用于导出 SAM2/SAM2.1 权重。"""

    return _configured_path(
        pytestconfig,
        "--inferrt-sam2-root",
        "INFERRT_SAM2_ROOT",
        "F:/Github/SAM-based/sam2",
    )


@pytest.fixture(scope="session")
def rfdetr_root(pytestconfig: pytest.Config) -> Path:
    """本地 RF-DETR 仓库路径，用于 PyTorch reference 和 `.wts` 导出。"""

    return _configured_path(pytestconfig, "--inferrt-rfdetr-root", "INFERRT_RFDETR_ROOT", "F:/Github/CV/rf-detr")


@pytest.fixture(scope="session")
def edge_sam_root(pytestconfig: pytest.Config) -> Path:
    """本地 EdgeSAM 仓库路径，用于 PyTorch 参考前向。"""

    return _configured_path(
        pytestconfig,
        "--inferrt-edge-sam-root",
        "INFERRT_EDGE_SAM_ROOT",
        "F:/Github/SAM-based/EdgeSAM",
    )


@pytest.fixture(scope="session")
def edge_sam_checkpoint(pytestconfig: pytest.Config, model_root: Path) -> Path:
    """EdgeSAM 官方 checkpoint 路径。"""

    configured = pytestconfig.getoption("--inferrt-edge-sam-checkpoint") or os.environ.get(
        "INFERRT_EDGE_SAM_CHECKPOINT"
    )
    if configured:
        path = Path(configured).expanduser().resolve()
        if not path.exists():
            pytest.skip(f"EdgeSAM checkpoint not found: {path}")
        return path
    return resolve_model_file(
        model_root,
        ("SAM/edge_sam.pth", "edgesam/edge_sam.pth"),
        "EdgeSAM checkpoint",
    )


def _is_required_skip_item(item: pytest.Item) -> bool:
    """Return whether a skipped item belongs to the configured release gate."""

    is_integration = item.get_closest_marker("integration") is not None
    is_slow = item.get_closest_marker("slow") is not None
    is_optional_resource = item.get_closest_marker("optional_resource") is not None
    is_optional_backend = item.get_closest_marker("optional_backend") is not None
    return (is_integration or is_slow) and not (is_optional_resource or is_optional_backend)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Emit one machine-readable-enough summary and enforce strict integration skips.

    Optional model/backend parity is intentionally configurable, so the default
    developer run may skip unavailable resources.  Release/CI runs opt into
    ``--inferrt-strict-skips``; tests marked ``integration`` or ``slow`` are
    gated unless the individual resource variant is explicitly marked
    ``optional_resource``.
    """

    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is None:
        return

    stats = reporter.stats
    passed = len(stats.get("passed", []))
    failed = len(stats.get("failed", [])) + len(stats.get("error", []))
    skipped_reports = list(stats.get("skipped", []))
    items_by_nodeid = {item.nodeid: item for item in session.items}
    required_skips = [
        report
        for report in skipped_reports
        if (
            (item := items_by_nodeid.get(report.nodeid)) is not None
            and _is_required_skip_item(item)
        )
    ]

    reporter.write_line(
        f"InferRT test summary: passed={passed} failed={failed} skipped={len(skipped_reports)} "
        f"required_skipped={len(required_skips)}"
    )
    if session.config.getoption("--inferrt-strict-skips") and required_skips and exitstatus == 0:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED




@pytest.fixture
def model_cache(tmp_path, monkeypatch):
    """Isolate automatic model builds and require one published engine per request."""
    root = tmp_path / "cache"
    monkeypatch.setenv("INFERRT_CACHE_DIR", str(root))

    def manifest():
        current, = root.rglob("CURRENT")
        return current.parent / current.read_text().strip() / "model.manifest.json"

    return manifest
