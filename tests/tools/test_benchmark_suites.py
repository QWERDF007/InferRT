"""Tests for the 8-group inferrt-benchmark CLI and suite report contracts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def _tool_path() -> Path:
    return Path(__file__).resolve().parents[2] / "tools" / "inferrt-benchmark"


def _resolve_build_dir(pytestconfig) -> Path:
    try:
        opt = pytestconfig.getoption("--inferrt-build-dir")
    except ValueError:
        opt = ""
    raw = opt or os.environ.get("INFERRT_BUILD_DIR", "")
    if raw:
        return Path(raw).resolve()
    return (Path(__file__).resolve().parents[2] / "build" / "full").resolve()


def test_inferrt_benchmark_lists_all_eight_groups() -> None:
    proc = subprocess.run(
        [sys.executable, str(_tool_path()), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    for group in ("match", "retrieval", "index", "features", "metrology", "image", "runtime", "ops"):
        assert group in proc.stdout


@pytest.mark.parametrize(
    ("group", "extra_args", "expected_methods"),
    [
        ("index", ["--methods", "exact-numpy", "--num-vectors", "128", "--num-queries", "8", "--repeats", "3", "--warmup", "1"], ["exact-numpy"]),
        ("image", ["--methods", "opencv-resize,opencv-cvtcolor", "--width", "128", "--height", "96", "--repeats", "3", "--warmup", "1"], ["opencv-resize", "opencv-cvtcolor"]),
        ("metrology", ["--methods", "circle-gauge,line-gauge,width-gauge,fit-line,fit-circle", "--repeats", "3", "--warmup", "1"], ["circle-gauge", "line-gauge", "width-gauge", "fit-line", "fit-circle"]),
        ("ops", ["--methods", "dbscan-brute,dbscan-kdtree,bezier,bspline,nms-cpu,roi-align-cpu", "--num-samples", "60", "--num-boxes", "64", "--repeats", "3", "--warmup", "1"], ["dbscan-brute", "dbscan-kdtree", "bezier", "bspline", "nms-cpu", "roi-align-cpu"]),
    ],
)
def test_benchmark_suites_emit_json_csv_markdown_without_recommendations(
    tmp_path: Path, pytestconfig, group: str, extra_args: list[str], expected_methods: list[str]
) -> None:
    build_dir = _resolve_build_dir(pytestconfig)
    if group in ("metrology", "ops") and not (build_dir / "bin").is_dir():
        pytest.skip(f"Built InferRT modules not found in {build_dir / 'bin'}")
    cmd = [
        sys.executable,
        str(_tool_path()),
        group,
        "--output",
        str(tmp_path),
        "--inferrt-build-dir",
        str(build_dir),
        *extra_args,
    ]
    subprocess.run(cmd, check=True)

    json_path = tmp_path / f"{group}.json"
    csv_path = tmp_path / f"{group}.csv"
    md_path = tmp_path / f"{group}.md"
    assert json_path.is_file() and csv_path.is_file() and md_path.is_file()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["group"] == group
    assert payload["failures"] == {}
    assert "platform" in payload and "numpy" in payload and "opencv" in payload
    assert "composite_score" not in payload and "recommended" not in payload
    for method in expected_methods:
        entry = payload["methods"][method]
        assert "p50_ms" in entry and "p95_ms" in entry and "p99_ms" in entry
        assert "timing_boundary" in entry
        assert "requested_precision" in entry and "compute_precision" in entry
        if "parity_ok" in entry:
            assert entry["parity_ok"] is True


def test_benchmark_suite_rejects_unknown_method(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, str(_tool_path()), "ops", "--methods", "unknown-algo", "--output", str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0


def _import_benchmark_suites():
    tools_dir = str(Path(__file__).resolve().parents[2] / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import benchmark_suites

    return benchmark_suites


def test_runtime_order_independent_and_detects_parity_drift(tmp_path: Path, monkeypatch) -> None:
    suites = _import_benchmark_suites()

    class FakeDetection:
        def __init__(self, class_id: int, score: float, box: tuple[float, float, float, float]) -> None:
            self.class_id = class_id
            self.label = f"cls{class_id}"
            self.score = score
            self.box = box

    class FakeDetector:
        @staticmethod
        def load(*args, **kwargs):
            return FakeDetector()

        def __call__(self, image):
            return [FakeDetection(5, 0.90, (10.0, 20.0, 30.0, 40.0))]

        def batch(self, images):
            # Inject explicit score drift (+0.10) into batch output; --methods batch,direct must still detect it.
            return [[FakeDetection(5, 0.80, (10.0, 20.0, 30.0, 40.0))] for _ in images]

        def explain(self):
            return "FakeDetector explain"

    fake_sdk = type("FakeSdk", (), {"__file__": __file__, "Detector": FakeDetector})
    monkeypatch.setitem(sys.modules, "inferrt", fake_sdk)

    out_dir = tmp_path / "runtime_drift"
    rc = suites.run_group(
        "runtime",
        [
            "--task", "detector",
            "--model", "yolov8n",
            "--weights", str(tmp_path / "dummy.engine"),
            "--methods", "batch,direct",
            "--batch-size", "2",
            "--warmup", "1",
            "--repeats", "1",
            "--output", str(out_dir),
        ],
    )
    assert rc == 0
    payload = json.loads((out_dir / "runtime.json").read_text(encoding="utf-8"))
    batch_entry = payload["methods"]["batch"]
    assert batch_entry["parity_ok"] is False
    assert batch_entry["parity_status"] == "failed"
    assert batch_entry["compute_precision"] == "unverified"


def test_runtime_handles_empty_detections_without_crash(tmp_path: Path, monkeypatch) -> None:
    suites = _import_benchmark_suites()

    class EmptyDetector:
        @staticmethod
        def load(*args, **kwargs):
            return EmptyDetector()

        def __call__(self, image):
            return []

        def batch(self, images):
            return [[] for _ in images]

    fake_sdk = type("FakeSdk", (), {"__file__": __file__, "Detector": EmptyDetector})
    monkeypatch.setitem(sys.modules, "inferrt", fake_sdk)

    out_dir = tmp_path / "runtime_empty"
    rc = suites.run_group(
        "runtime",
        [
            "--task", "detector",
            "--model", "yolov8n",
            "--weights", str(tmp_path / "dummy.engine"),
            "--methods", "batch,direct",
            "--batch-size", "2",
            "--warmup", "1",
            "--repeats", "1",
            "--output", str(out_dir),
        ],
    )
    assert rc == 0
    payload = json.loads((out_dir / "runtime.json").read_text(encoding="utf-8"))
    for name in ("batch", "direct"):
        assert payload["methods"][name]["parity_ok"] is True
        assert payload["methods"][name]["parity_status"] == "passed"
        assert payload["methods"][name]["max_abs_diff"] == 0.0


def test_runtime_engine_cpp_marks_parity_not_verified(tmp_path: Path, monkeypatch) -> None:
    suites = _import_benchmark_suites()

    fake_build = tmp_path / "build"
    fake_bin = fake_build / "bin"
    fake_bin.mkdir(parents=True)
    exe_name = "inferrt_benchmark_engine.exe" if sys.platform == "win32" else "inferrt_benchmark_engine"
    (fake_bin / exe_name).write_bytes(b"")

    fake_sdk = type("FakeSdk", (), {"__file__": __file__})
    monkeypatch.setitem(sys.modules, "inferrt", fake_sdk)

    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=(
                "Direct                 average_latency=1.500 ms, p50=1.450 ms, p95=1.600 ms, p99=1.700 ms, throughput=666.67 images/s\n"
                "Engine cpu async       p50=1.200 ms, p95=1.350 ms, p99=1.400 ms, wall_throughput=833.33 images/s\n"
            ),
            stderr="",
        )

    monkeypatch.setattr(suites.subprocess, "run", fake_run)

    out_dir = tmp_path / "runtime_cpp"
    rc = suites.run_group(
        "runtime",
        [
            "--inferrt-build-dir", str(fake_build),
            "--task", "detector",
            "--model", "yolov8n",
            "--weights", str(tmp_path / "dummy.engine"),
            "--methods", "engine-cpp",
            "--warmup", "1",
            "--repeats", "2",
            "--output", str(out_dir),
        ],
    )
    assert rc == 0
    payload = json.loads((out_dir / "runtime.json").read_text(encoding="utf-8"))
    entry = payload["methods"]["engine-cpp"]
    assert entry["parity_ok"] is None
    assert entry["parity_status"] == "not_verified"
    assert entry["parity_reason"] == "cpp_engine_cli does not export comparable outputs"
    assert entry["p50_ms"] == pytest.approx(1.2)
    assert entry["p95_ms"] == pytest.approx(1.35)
    assert entry["p99_ms"] == pytest.approx(1.4)
    assert entry["mean_ms"] is None
    assert entry["throughput_img_s"] == pytest.approx(833.33)
    assert entry["compute_precision"] == "unverified"
    assert entry["peak_rss_mb"] is None
    assert entry["peak_vram_mb"] is None
    assert entry["vram_scope"] == "unavailable_subprocess"


def test_image_integral_zero_warmup_succeeds(tmp_path: Path, pytestconfig) -> None:
    build_dir = _resolve_build_dir(pytestconfig)
    if not (build_dir / "bin").is_dir():
        pytest.skip(f"Built InferRT modules not found in {build_dir / 'bin'}")

    out_dir = tmp_path / "image_zero_warmup"
    proc = subprocess.run(
        [
            sys.executable,
            str(_tool_path()),
            "image",
            "--inferrt-build-dir", str(build_dir),
            "--methods", "inferrt-integral",
            "--width", "128",
            "--height", "96",
            "--warmup", "0",
            "--repeats", "1",
            "--output", str(out_dir),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads((out_dir / "image.json").read_text(encoding="utf-8"))
    assert payload["failures"] == {}
    entry = payload["methods"]["inferrt-integral"]
    assert entry["max_abs_error"] == 0.0
    assert entry["compute_precision"] != "CPU"


def test_image_cuda_ops_cpp_splits_benchmarks_and_avoids_fake_error(tmp_path: Path, monkeypatch) -> None:
    suites = _import_benchmark_suites()

    fake_bin = tmp_path / ("inferrt_benchmark_cuda_ops.exe" if sys.platform == "win32" else "inferrt_benchmark_cuda_ops")
    fake_bin.write_bytes(b"")
    monkeypatch.setitem(sys.modules, "inferrt", type("FakeSdk", (), {"__file__": __file__}))

    def fake_check_output(cmd, **kwargs):
        return json.dumps({
            "benchmarks": [
                {"name": "BM_InferRTResize/1024", "real_time": 250000.0, "time_unit": "ns", "steady_allocations": 0},
                {"name": "BM_NMS/512", "real_time": 0.42, "time_unit": "ms", "steady_allocations": 0},
            ]
        })

    monkeypatch.setattr(suites.subprocess, "check_output", fake_check_output)
    out_dir = tmp_path / "cuda_ops_split"
    rc = suites.run_group(
        "image",
        ["--methods", "cuda-ops-cpp", "--cpp-binary", str(fake_bin), "--output", str(out_dir)],
    )
    assert rc == 0
    payload = json.loads((out_dir / "image.json").read_text(encoding="utf-8"))
    assert "cuda-ops-cpp" not in payload["methods"]
    resize = payload["methods"]["cuda-ops-cpp::BM_InferRTResize/1024"]
    nms = payload["methods"]["cuda-ops-cpp::BM_NMS/512"]
    assert resize["p50_ms"] == pytest.approx(0.25)
    assert nms["p50_ms"] == pytest.approx(0.42)
    assert resize["max_abs_error"] is None
    assert resize["accuracy_verified"] is False
    assert resize["compute_precision"] == "unverified"
    assert resize["peak_rss_mb"] is None
    assert resize["peak_vram_mb"] is None
    assert resize["vram_scope"] == "unavailable_subprocess"


def test_index_gallery_computes_exact_reference_recall(tmp_path: Path, monkeypatch) -> None:
    import numpy as np

    suites = _import_benchmark_suites()
    encode_calls: list[int] = []
    search_calls: list[int] = []

    def _embed(img: np.ndarray) -> np.ndarray:
        vec = img.astype(np.float32).reshape(-1)[:16]
        norm = float(np.linalg.norm(vec))
        return vec / (norm if norm > 0 else 1.0)

    class FakeHit:
        def __init__(self, image_id: int, score: float) -> None:
            self.image_id = image_id
            self.score = score

    class FakeEncoder:
        @staticmethod
        def load(*args, **kwargs):
            return FakeEncoder()

        def batch(self, frames):
            return np.stack([_embed(f) for f in frames], axis=0)

    class FakeFlatIndex:
        def __init__(self, backend: str = "cpu") -> None:
            self.backend = backend

    class FakeImageGallery:
        def __init__(self, encoder, index) -> None:
            self.encoder = encoder
            self.index = index
            self.items: list[tuple[int, np.ndarray]] = []

        def add(self, frames, ids):
            for frame, image_id in zip(frames, ids, strict=True):
                self.items.append((int(image_id), _embed(frame)))

        def encode(self, img):
            encode_calls.append(1)
            return _embed(img)

        def search(self, query, top_k: int = 5):
            search_calls.append(1)
            q = query if isinstance(query, np.ndarray) and query.ndim == 1 else _embed(query)
            scored = sorted(((float(q @ vec), idx) for idx, vec in self.items), reverse=True)
            return [FakeHit(idx, score) for score, idx in scored[:top_k]]

    fake_sdk = type(
        "FakeSdk",
        (),
        {"__file__": __file__, "Encoder": FakeEncoder, "FlatIndex": FakeFlatIndex, "ImageGallery": FakeImageGallery},
    )
    monkeypatch.setitem(sys.modules, "inferrt", fake_sdk)

    out_dir = tmp_path / "index_gallery"
    rc = suites.run_group(
        "index",
        [
            "--methods", "gallery-cpu",
            "--weights", str(tmp_path / "dummy.wts"),
            "--num-vectors", "20",
            "--top-k", "3",
            "--warmup", "1",
            "--repeats", "2",
            "--output", str(out_dir),
        ],
    )
    assert rc == 0
    payload = json.loads((out_dir / "index.json").read_text(encoding="utf-8"))
    entry = payload["methods"]["gallery-cpu"]
    assert entry["compute_precision"] == "FP32"
    assert entry["compute_precision"] not in ("cpu", "gpu")
    assert entry["device"] == "cpu"
    assert entry["num_queries_evaluated"] >= 16
    assert entry["recall_at_k"] == pytest.approx(1.0)
    assert entry["encode_p50_ms"] >= 0.0
    assert entry["search_p50_ms"] >= 0.0
    assert len(search_calls) >= 16 * 2
    assert len(encode_calls) >= 16


def test_features_reports_synthetic_vs_dataset_consistency(tmp_path: Path, monkeypatch) -> None:
    import cv2
    import numpy as np

    suites = _import_benchmark_suites()

    class FakeEncoder:
        feature = "x_norm_clstoken"
        feature_dim = 4

        @staticmethod
        def load(*args, **kwargs):
            return FakeEncoder()

        def __call__(self, img):
            vec = np.array([float(np.mean(img[:, :, i])) + 1.0 for i in range(3)] + [1.0], dtype=np.float32)
            return vec / np.linalg.norm(vec)

        def batch(self, frames):
            return np.stack([self(f) for f in frames], axis=0)

    monkeypatch.setitem(sys.modules, "inferrt", type("FakeSdk", (), {"__file__": __file__, "Encoder": FakeEncoder}))

    out_synth = tmp_path / "features_synth"
    assert suites.run_group(
        "features",
        ["--models", f"dinov3_vits16={tmp_path / 'w.wts'}", "--warmup", "1", "--repeats", "2", "--output", str(out_synth)],
    ) == 0
    synth_payload = json.loads((out_synth / "features.json").read_text(encoding="utf-8"))
    synth_entry = synth_payload["methods"]["dinov3_vits16"]
    assert synth_entry["data_kind"] == "synthetic_throughput_only"
    assert synth_entry["batch_consistency_verified"] is False
    assert synth_entry["retrieval_quality_verified"] is False
    assert synth_entry["retrieval_quality_reason"] == "synthetic_throughput_only"
    assert synth_entry["compute_precision"] == "unverified"

    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    for idx in range(3):
        img = np.full((32, 32, 3), 20 + idx * 40, dtype=np.uint8)
        assert cv2.imwrite(str(dataset_dir / f"img_{idx}.png"), img)

    out_real = tmp_path / "features_real"
    assert suites.run_group(
        "features",
        [
            "--models", f"dinov3_vits16={tmp_path / 'w.wts'}",
            "--dataset", str(dataset_dir),
            "--warmup", "1",
            "--repeats", "3",
            "--output", str(out_real),
        ],
    ) == 0
    real_payload = json.loads((out_real / "features.json").read_text(encoding="utf-8"))
    real_entry = real_payload["methods"]["dinov3_vits16"]
    assert real_entry["data_kind"] == "dataset"
    assert real_entry["batch_consistency_verified"] is True
    assert real_entry["retrieval_quality_verified"] is False
    assert real_entry["retrieval_quality_reason"] == "unlabeled_dataset_consistency_only"
    assert real_entry["consistency_max_abs_diff"] == pytest.approx(0.0)
    assert real_entry["compute_precision"] == "unverified"


def test_features_constant_encoder_cannot_pass_retrieval_quality(tmp_path: Path, monkeypatch) -> None:
    import cv2
    import numpy as np

    suites = _import_benchmark_suites()

    class ConstantEncoder:
        feature = "x_norm_clstoken"
        feature_dim = 4

        @staticmethod
        def load(*args, **kwargs):
            return ConstantEncoder()

        def __call__(self, img):
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        def batch(self, frames):
            return np.repeat(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), len(frames), axis=0)

    monkeypatch.setitem(sys.modules, "inferrt", type("FakeSdk", (), {"__file__": __file__, "Encoder": ConstantEncoder}))
    dataset_dir = tmp_path / "pics"
    dataset_dir.mkdir()
    for idx in range(3):
        img = np.full((32, 32, 3), 10 + idx * 80, dtype=np.uint8)
        assert cv2.imwrite(str(dataset_dir / f"p_{idx}.png"), img)

    out_dir = tmp_path / "out"
    rc = suites.run_group(
        "features",
        [
            "--models", f"const_enc={tmp_path / 'w.wts'}",
            "--dataset", str(dataset_dir),
            "--warmup", "1",
            "--repeats", "3",
            "--output", str(out_dir),
        ],
    )
    assert rc == 0
    entry = json.loads((out_dir / "features.json").read_text(encoding="utf-8"))["methods"]["const_enc"]
    assert entry["batch_consistency_verified"] is True
    assert entry["retrieval_quality_verified"] is False
    assert entry["retrieval_quality_reason"] == "unlabeled_dataset_consistency_only"


def test_runtime_checks_all_batch_and_stream_samples_for_classifier(tmp_path: Path, monkeypatch) -> None:
    suites = _import_benchmark_suites()

    class FakeClass:
        def __init__(self, class_id: int, logit: float, score: float) -> None:
            self.class_id = class_id
            self.label = f"c{class_id}"
            self.logit = logit
            self.score = score

    class FakeRequest:
        def __init__(self, value) -> None:
            self._value = value

        def result(self):
            return self._value

    class FakeStream:
        def __init__(self) -> None:
            self._submitted = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def submit(self, frame):
            idx = self._submitted
            self._submitted += 1
            # Corrupt only the second item (index 1) in measured stream output!
            if idx % 2 == 1 and idx >= 2:
                return FakeRequest([FakeClass(0, 2.0, 0.9), FakeClass(1, 0.0, 0.1)])
            return FakeRequest([FakeClass(0, 3.0, 0.95), FakeClass(1, 0.0, 0.05)])

    class FakeClassifier:
        @staticmethod
        def load(*args, **kwargs):
            return FakeClassifier()

        def __call__(self, frame):
            return [FakeClass(0, 3.0, 0.95), FakeClass(1, 0.0, 0.05)]

        def batch(self, frames):
            # Corrupt item [1], leaving item [0] clean!
            return [
                [FakeClass(0, 3.0, 0.95), FakeClass(1, 0.0, 0.05)],
                [FakeClass(0, 1.0, 0.70), FakeClass(1, 0.0, 0.30)],
            ]

        def stream(self, **kwargs):
            return FakeStream()

    monkeypatch.setitem(sys.modules, "inferrt", type("FakeSdk", (), {"__file__": __file__, "Classifier": FakeClassifier}))

    out_dir = tmp_path / "runtime_cls_all_samples"
    rc = suites.run_group(
        "runtime",
        [
            "--task", "classifier",
            "--model", "resnet18",
            "--weights", str(tmp_path / "cls.engine"),
            "--methods", "batch,stream,direct",
            "--batch-size", "2",
            "--warmup", "1",
            "--repeats", "1",
            "--output", str(out_dir),
        ],
    )
    assert rc == 0
    payload = json.loads((out_dir / "runtime.json").read_text(encoding="utf-8"))
    assert payload["methods"]["direct"]["parity_ok"] is True
    assert payload["methods"]["batch"]["parity_ok"] is False
    assert payload["methods"]["batch"]["parity_status"] == "failed"
    assert payload["methods"]["stream"]["parity_ok"] is False
    assert payload["methods"]["stream"]["parity_status"] == "failed"


def test_runtime_and_features_read_execution_summary(tmp_path: Path, monkeypatch) -> None:
    import numpy as np

    suites = _import_benchmark_suites()

    class FakeEncoder:
        feature = "x_norm_clstoken"
        feature_dim = 4
        execution_summary = {
            "model_name": "dinov3_vits16",
            "runtime": "tensorrt:0",
            "device": "cuda:0",
            "requested_precision": "FP32",
            "verified_precision": "FP32",
            "preprocess_backend": "cpu",
            "input_memory": "device",
            "input_width": 32,
            "input_height": 32,
            "max_batch": 2,
            "cache_identity": "abc123",
            "workspace_bytes": 65536,
        }

        @staticmethod
        def load(*args, **kwargs):
            return FakeEncoder()

        def explain(self) -> str:
            return "model=dinov3_vits16 precision=FP32/FP32 workspace=65536"

        def __call__(self, frame):
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    monkeypatch.setitem(sys.modules, "inferrt", type("FakeSdk", (), {"__file__": __file__, "Encoder": FakeEncoder}))

    out_rt = tmp_path / "rt_summary"
    assert suites.run_group(
        "runtime",
        [
            "--task", "encoder",
            "--model", "dinov3_vits16",
            "--weights", str(tmp_path / "w.wts"),
            "--methods", "direct",
            "--warmup", "1",
            "--repeats", "1",
            "--image-size", "32",
            "--output", str(out_rt),
        ],
    ) == 0
    rt_entry = json.loads((out_rt / "runtime.json").read_text(encoding="utf-8"))["methods"]["direct"]
    assert rt_entry["device"] == "cuda:0"
    assert rt_entry["requested_precision"] == "FP32"
    assert rt_entry["compute_precision"] == "FP32"
    assert rt_entry["workspace_bytes"] == 65536

    out_feat = tmp_path / "feat_summary"
    assert suites.run_group(
        "features",
        [
            "--models", f"dinov3_vits16={tmp_path / 'w.wts'}",
            "--warmup", "1",
            "--repeats", "1",
            "--image-size", "32",
            "--output", str(out_feat),
        ],
    ) == 0
    feat_entry = json.loads((out_feat / "features.json").read_text(encoding="utf-8"))["methods"]["dinov3_vits16"]
    assert feat_entry["device"] == "cuda:0"
    assert feat_entry["requested_precision"] == "FP32"
    assert feat_entry["compute_precision"] == "FP32"
    assert feat_entry["workspace_bytes"] == 65536
    assert "workspace=65536" in feat_entry["plan"]


def test_runtime_preserves_uncomparable_none_and_opencv_unverified_error(tmp_path: Path, monkeypatch) -> None:
    suites = _import_benchmark_suites()

    class FakeDetection:
        def __init__(self, class_id: int, score: float, box: tuple[float, float, float, float]) -> None:
            self.class_id = class_id
            self.label = f"cls{class_id}"
            self.score = score
            self.box = box

    class MixedDetector:
        @staticmethod
        def load(*args, **kwargs):
            return MixedDetector()

        def __call__(self, image):
            return [FakeDetection(1, 0.90, (10.0, 20.0, 30.0, 40.0))]

        def batch(self, images):
            # Item [0] triggers count mismatch (diff=None); item [1] matches ref (diff=0.0) and must not overwrite None.
            return [[], [FakeDetection(1, 0.90, (10.0, 20.0, 30.0, 40.0))]]

    monkeypatch.setitem(sys.modules, "inferrt", type("FakeSdk", (), {"__file__": __file__, "Detector": MixedDetector}))

    out_runtime = tmp_path / "runtime_uncomparable"
    rc = suites.run_group(
        "runtime",
        [
            "--task", "detector",
            "--model", "yolov8n",
            "--weights", str(tmp_path / "dummy.engine"),
            "--methods", "batch",
            "--batch-size", "2",
            "--warmup", "1",
            "--repeats", "1",
            "--output", str(out_runtime),
        ],
    )
    assert rc == 0
    runtime_payload = json.loads((out_runtime / "runtime.json").read_text(encoding="utf-8"))
    batch_entry = runtime_payload["methods"]["batch"]
    assert batch_entry["parity_ok"] is False
    assert batch_entry["parity_status"] == "failed"
    assert batch_entry["max_abs_diff"] is None
    assert "count mismatch" in (batch_entry["parity_reason"] or "")

    out_image = tmp_path / "image_opencv_unverified"
    rc_img = suites.run_group(
        "image",
        [
            "--methods", "opencv-resize",
            "--width", "64",
            "--height", "48",
            "--warmup", "0",
            "--repeats", "1",
            "--output", str(out_image),
        ],
    )
    assert rc_img == 0
    image_payload = json.loads((out_image / "image.json").read_text(encoding="utf-8"))
    resize_entry = image_payload["methods"]["opencv-resize"]
    assert resize_entry["accuracy_verified"] is False
    assert resize_entry["max_abs_error"] is None


def test_index_rejects_degenerate_top_k_ge_gallery_size(tmp_path: Path, monkeypatch) -> None:
    import cv2
    import numpy as np

    suites = _import_benchmark_suites()

    class DummyEncoder:
        @staticmethod
        def load(*args, **kwargs):
            return DummyEncoder()

        def batch(self, frames):
            return np.eye(len(frames), 8, dtype=np.float32)

    class DummyFlatIndex:
        def __init__(self, backend: str = "cpu") -> None:
            self.backend = backend

    class DummyGallery:
        def __init__(self, encoder, index) -> None:
            self.ids: list[int] = []

        def add(self, frames, ids):
            self.ids = list(ids)

        def encode(self, img):
            return np.ones(8, dtype=np.float32)

        def search(self, query, top_k: int = 5):
            return [type("Hit", (), {"image_id": i, "score": 1.0})() for i in self.ids[:top_k]]

    monkeypatch.setitem(
        sys.modules,
        "inferrt",
        type("FakeSdk", (), {"__file__": __file__, "Encoder": DummyEncoder, "FlatIndex": DummyFlatIndex, "ImageGallery": DummyGallery}),
    )
    dataset_dir = tmp_path / "six_pics"
    dataset_dir.mkdir()
    for idx in range(6):
        img = np.full((32, 32, 3), 20 + idx * 35, dtype=np.uint8)
        assert cv2.imwrite(str(dataset_dir / f"img_{idx}.png"), img)

    for bad_k in ("10", "6"):
        out_dir = tmp_path / f"out_k_{bad_k}"
        rc = suites.run_group(
            "index",
            [
                "--methods", "gallery-cpu",
                "--weights", str(tmp_path / "dummy.wts"),
                "--dataset", str(dataset_dir),
                "--top-k", bad_k,
                "--warmup", "1",
                "--repeats", "1",
                "--output", str(out_dir),
            ],
        )
        assert rc != 0
        payload = json.loads((out_dir / "index.json").read_text(encoding="utf-8"))
        assert "must be in [1, gallery_size - 1]" in payload["failures"]["gallery-cpu"]
        assert "gallery-cpu" not in payload["methods"]


def test_index_detects_reversed_ranking_even_with_valid_k(tmp_path: Path, monkeypatch) -> None:
    import numpy as np

    suites = _import_benchmark_suites()

    def _embed(img: np.ndarray) -> np.ndarray:
        vec = img.astype(np.float32).reshape(-1)[:16]
        norm = float(np.linalg.norm(vec))
        return vec / (norm if norm > 0 else 1.0)

    class FakeEncoder:
        @staticmethod
        def load(*args, **kwargs):
            return FakeEncoder()

        def batch(self, frames):
            return np.stack([_embed(f) for f in frames], axis=0)

    class ReversedGallery:
        def __init__(self, encoder, index) -> None:
            self.items: list[tuple[int, np.ndarray]] = []

        def add(self, frames, ids):
            for frame, image_id in zip(frames, ids, strict=True):
                self.items.append((int(image_id), _embed(frame)))

        def encode(self, img):
            return _embed(img)

        def search(self, query, top_k: int = 3):
            scored = sorted(((float(query @ vec), idx) for idx, vec in self.items), reverse=True)
            # 故意把正确的 Top-K 集合完全倒序返回：集合交集 recall_at_k 仍为 1.0，但排序指标必须暴露缺陷
            reversed_top_k = list(reversed(scored[:top_k]))
            return [type("Hit", (), {"image_id": idx, "score": score})() for score, idx in reversed_top_k]

    monkeypatch.setitem(
        sys.modules,
        "inferrt",
        type(
            "FakeSdk",
            (),
            {
                "__file__": __file__,
                "Encoder": FakeEncoder,
                "FlatIndex": lambda backend="cpu": backend,
                "ImageGallery": ReversedGallery,
            },
        ),
    )

    out_dir = tmp_path / "reversed_rank"
    rc = suites.run_group(
        "index",
        [
            "--methods", "gallery-cpu",
            "--weights", str(tmp_path / "dummy.wts"),
            "--num-vectors", "20",
            "--top-k", "3",
            "--warmup", "1",
            "--repeats", "1",
            "--output", str(out_dir),
        ],
    )
    assert rc == 0
    entry = json.loads((out_dir / "index.json").read_text(encoding="utf-8"))["methods"]["gallery-cpu"]
    assert entry["recall_at_k"] == pytest.approx(1.0)
    assert entry["recall_at_1"] == pytest.approx(0.0)
    assert entry["order_match_rate"] == pytest.approx(0.0)
    assert entry["mrr_at_k"] == pytest.approx(1.0 / 3.0)


def test_index_aligns_exact_numpy_and_gallery_inputs_and_timing_boundary(tmp_path: Path, monkeypatch) -> None:
    import numpy as np

    suites = _import_benchmark_suites()

    def _embed(img: np.ndarray) -> np.ndarray:
        vec = img.astype(np.float32).reshape(-1)[:16]
        norm = float(np.linalg.norm(vec))
        return vec / (norm if norm > 0 else 1.0)

    class FakeEncoder:
        @staticmethod
        def load(*args, **kwargs):
            return FakeEncoder()

        def batch(self, frames):
            return np.stack([_embed(f) for f in frames], axis=0)

    class FakeGallery:
        def __init__(self, encoder, index) -> None:
            self.items: list[tuple[int, np.ndarray]] = []

        def add(self, frames, ids):
            for frame, image_id in zip(frames, ids, strict=True):
                self.items.append((int(image_id), _embed(frame)))

        def encode(self, img):
            return _embed(img)

        def search(self, query, top_k: int = 3):
            scored = sorted(((float(query @ vec), idx) for idx, vec in self.items), reverse=True)
            return [type("Hit", (), {"image_id": idx, "score": score})() for score, idx in scored[:top_k]]

    monkeypatch.setitem(
        sys.modules,
        "inferrt",
        type(
            "FakeSdk",
            (),
            {
                "__file__": __file__,
                "Encoder": FakeEncoder,
                "FlatIndex": lambda backend="cpu": backend,
                "ImageGallery": FakeGallery,
            },
        ),
    )

    out_dir = tmp_path / "aligned_index"
    rc = suites.run_group(
        "index",
        [
            "--methods", "exact-numpy,gallery-cpu",
            "--weights", str(tmp_path / "dummy.wts"),
            "--num-vectors", "20",
            "--top-k", "3",
            "--warmup", "1",
            "--repeats", "2",
            "--output", str(out_dir),
        ],
    )
    assert rc == 0
    payload = json.loads((out_dir / "index.json").read_text(encoding="utf-8"))
    np_entry = payload["methods"]["exact-numpy"]
    gal_entry = payload["methods"]["gallery-cpu"]
    for key in (
        "gallery_size",
        "vector_dim",
        "num_queries_evaluated",
        "effective_top_k",
        "vector_source",
        "query_mode",
        "timing_boundary",
    ):
        assert np_entry[key] == gal_entry[key], f"mismatched {key}: {np_entry[key]} vs {gal_entry[key]}"
    assert np_entry["gallery_size"] == 20
    assert np_entry["vector_dim"] == 16
    assert np_entry["query_mode"] == "single"
    assert np_entry["timing_boundary"] == "single_query_host_e2e"
    assert np_entry["recall_at_1"] == pytest.approx(1.0)
    assert np_entry["order_match_rate"] == pytest.approx(1.0)
    assert gal_entry["recall_at_1"] == pytest.approx(1.0)
    assert gal_entry["order_match_rate"] == pytest.approx(1.0)


def test_index_quality_metrics_treats_faiss_minus_one_as_miss() -> None:
    import numpy as np

    suites = _import_benchmark_suites()

    # 1. 单个 -1 缺失结果绝不能通过 Python 负下标 scores[-1] 误取末位高分
    exact_scores = np.array([[0.0, 0.3, 1.0]], dtype=np.float32)
    m1 = suites._index_quality_metrics(exact_scores, [[-1]], top_k=1)
    assert m1["recall_at_1"] == pytest.approx(0.0)
    assert m1["recall_at_k"] == pytest.approx(0.0)
    assert m1["order_match_rate"] == pytest.approx(0.0)
    assert m1["mrr_at_k"] == pytest.approx(0.0)

    # 2. 多个 -1 填充位允许出现（不误判为重复 ID），且全部记为未命中
    m3 = suites._index_quality_metrics(exact_scores, [[-1, -1, -1]], top_k=3)
    assert m3["recall_at_1"] == pytest.approx(0.0)
    assert m3["recall_at_3"] == pytest.approx(0.0)
    assert m3["recall_at_k"] == pytest.approx(0.0)
    assert m3["order_match_rate"] == pytest.approx(0.0)
    assert m3["mrr_at_k"] == pytest.approx(0.0)

    # 3. 混合缺失与命中：rank=2 命中 Top-1 时，MRR=0.5、Recall@1=0、Recall@3=1/3、order_match_rate=0
    m_mix = suites._index_quality_metrics(exact_scores, [[-1, 2, -1]], top_k=3)
    assert m_mix["recall_at_1"] == pytest.approx(0.0)
    assert m_mix["recall_at_3"] == pytest.approx(1.0 / 3.0)
    assert m_mix["recall_at_k"] == pytest.approx(1.0 / 3.0)
    assert m_mix["order_match_rate"] == pytest.approx(0.0)
    assert m_mix["mrr_at_k"] == pytest.approx(0.5)

    # 4. 非 -1 的其他负值或越界 ID 必须报错
    with pytest.raises(ValueError, match="Out-of-range ID"):
        suites._index_quality_metrics(exact_scores, [[-2]], top_k=1)
    with pytest.raises(ValueError, match="Out-of-range ID"):
        suites._index_quality_metrics(exact_scores, [[3]], top_k=1)


def test_runtime_stream_records_pinned_memory_and_copy_bytes(tmp_path: Path, monkeypatch) -> None:
    import numpy as np

    suites = _import_benchmark_suites()

    class FakeRequest:
        def __init__(self, value) -> None:
            self._value = value

        def result(self):
            return self._value

    class FakeStream:
        def __init__(self) -> None:
            self.closed = False
            self.d2h_total = 0
            self.mat_total = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.closed = True

        def submit(self, frame):
            self.d2h_total += 512
            self.mat_total += 256
            return FakeRequest(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))

        def metrics(self):
            assert not self.closed, "metrics() must be sampled before exiting with-block/close()"
            return type(
                "FakeMetrics",
                (),
                {
                    "pinned_memory_capacity_bytes": 2 * 1024 * 1024,
                    "device_arena_bytes": 4 * 1024 * 1024,
                    "d2h_bytes": self.d2h_total,
                    "materialized_bytes": self.mat_total,
                    "inflight_batches": 0,
                },
            )()

    class FakeEncoder:
        @staticmethod
        def load(*args, **kwargs):
            return FakeEncoder()

        def __call__(self, frame):
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        def stream(self, **kwargs):
            return FakeStream()

    monkeypatch.setitem(sys.modules, "inferrt", type("FakeSdk", (), {"__file__": __file__, "Encoder": FakeEncoder}))
    out_dir = tmp_path / "runtime_pinned"
    rc = suites.run_group(
        "runtime",
        [
            "--task", "encoder",
            "--model", "dinov3_vits16",
            "--weights", str(tmp_path / "w.wts"),
            "--methods", "stream",
            "--batch-size", "2",
            "--warmup", "1",
            "--repeats", "1",
            "--image-size", "32",
            "--output", str(out_dir),
        ],
    )
    assert rc == 0
    entry = json.loads((out_dir / "runtime.json").read_text(encoding="utf-8"))["methods"]["stream"]
    assert entry["pinned_memory_mb"] == pytest.approx(2.0)
    assert entry["device_arena_mb"] == pytest.approx(4.0)
    assert entry["d2h_bytes"] == 1024
    assert entry["materialized_bytes"] == 512
    csv_header = (out_dir / "runtime.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    for col in ("device_arena_mb", "d2h_bytes", "materialized_bytes"):
        assert col in csv_header


def test_runtime_stream_excludes_warmup_from_copy_bytes(tmp_path: Path, monkeypatch) -> None:
    import numpy as np

    suites = _import_benchmark_suites()

    class FakeRequest:
        def __init__(self, value) -> None:
            self._value = value

        def result(self):
            return self._value

    class CountingStream:
        def __init__(self) -> None:
            self.closed = False
            self.d2h_total = 0
            self.mat_total = 0
            self._pending_d2h = 0
            self._pending_mat = 0
            self._inflight = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.closed = True

        def submit(self, frame):
            # Simulate finishBatch() completing asynchronously one beat after r.result().
            self._pending_d2h += 256
            self._pending_mat += 128
            self._inflight = 1
            return FakeRequest(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))

        def metrics(self):
            assert not self.closed
            if self._inflight > 0:
                snap = type(
                    "MetricsSnap",
                    (),
                    {
                        "pinned_memory_capacity_bytes": 2 * 1024 * 1024,
                        "device_arena_bytes": 1024 * 1024,
                        "d2h_bytes": self.d2h_total,
                        "materialized_bytes": self.mat_total,
                        "inflight_batches": self._inflight,
                    },
                )()
                self.d2h_total += self._pending_d2h
                self.mat_total += self._pending_mat
                self._pending_d2h = 0
                self._pending_mat = 0
                self._inflight = 0
                return snap
            return type(
                "MetricsSnap",
                (),
                {
                    "pinned_memory_capacity_bytes": 2 * 1024 * 1024,
                    "device_arena_bytes": 1024 * 1024,
                    "d2h_bytes": self.d2h_total,
                    "materialized_bytes": self.mat_total,
                    "inflight_batches": 0,
                },
            )()

    class FakeEncoder:
        @staticmethod
        def load(*args, **kwargs):
            return FakeEncoder()

        def __call__(self, frame):
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        def stream(self, **kwargs):
            return CountingStream()

    monkeypatch.setitem(sys.modules, "inferrt", type("FakeSdk", (), {"__file__": __file__, "Encoder": FakeEncoder}))

    entries = {}
    for warmup in (0, 3):
        out_dir = tmp_path / f"rt_w{warmup}"
        rc = suites.run_group(
            "runtime",
            [
                "--task", "encoder",
                "--model", "dinov3_vits16",
                "--weights", str(tmp_path / "w.wts"),
                "--methods", "stream",
                "--batch-size", "4",
                "--warmup", str(warmup),
                "--repeats", "2",
                "--image-size", "32",
                "--output", str(out_dir),
            ],
        )
        assert rc == 0
        entries[warmup] = json.loads((out_dir / "runtime.json").read_text(encoding="utf-8"))["methods"]["stream"]

    assert entries[0]["d2h_bytes"] == 2048
    assert entries[3]["d2h_bytes"] == 2048
    assert entries[0]["materialized_bytes"] == 1024
    assert entries[3]["materialized_bytes"] == 1024
    assert entries[0]["pinned_memory_mb"] == pytest.approx(2.0)
    assert entries[3]["pinned_memory_mb"] == pytest.approx(2.0)


def test_index_faiss_falls_back_to_cpp_benchmark_binary(tmp_path: Path, monkeypatch) -> None:
    import numpy as np

    suites = _import_benchmark_suites()

    build_dir = tmp_path / "build"
    bin_dir = build_dir / "bin"
    bin_dir.mkdir(parents=True)
    exe_name = "inferrt_benchmark_index.exe" if sys.platform == "win32" else "inferrt_benchmark_index"
    exe_path = bin_dir / exe_name
    exe_path.write_text("", encoding="utf-8")

    monkeypatch.setitem(sys.modules, "faiss", None)
    real_check_output = suites.subprocess.check_output

    def fake_check_output(cmd, *args, **kwargs):
        if Path(cmd[0]) != exe_path:
            return real_check_output(cmd, *args, **kwargs)
        opts = {cmd[i]: cmd[i + 1] for i in range(1, len(cmd), 2)}
        method = opts["--method"]
        n_vec = int(opts["--num-vectors"])
        dim = int(opts["--dim"])
        n_q = int(opts["--num-queries"])
        top_k = int(opts["--top-k"])
        db_mat = np.fromfile(opts["--db"], dtype=np.float32).reshape(n_vec, dim)
        q_mat = np.fromfile(opts["--queries"], dtype=np.float32).reshape(n_q, dim)
        scores = q_mat @ db_mat.T
        ranked_ids = np.argsort(-scores, axis=1, kind="stable")[:, :top_k].astype(int).tolist()
        if method == "ivf-cpu" and ranked_ids and ranked_ids[0]:
            # Inject -1 miss sentinel to verify cross-boundary missing-ID penalty.
            ranked_ids[0][0] = -1
        return json.dumps(
            {
                "method": method,
                "device": "cpu",
                "precision": "PQ4" if method == "ivf-pq-cpu" else "FP32",
                "build_ms": 1.25,
                "times_ms": [0.4, 0.5],
                "ranked_ids": ranked_ids,
            }
        )

    monkeypatch.setattr(suites.subprocess, "check_output", fake_check_output)

    out_dir = tmp_path / "index_fallback"
    rc = suites.run_group(
        "index",
        [
            "--inferrt-build-dir", str(build_dir),
            "--methods", "flat-cpu,ivf-cpu,ivf-pq-cpu",
            "--num-vectors", "32",
            "--dim", "16",
            "--num-queries", "4",
            "--top-k", "3",
            "--warmup", "1",
            "--repeats", "2",
            "--output", str(out_dir),
        ],
    )
    assert rc == 0
    payload = json.loads((out_dir / "index.json").read_text(encoding="utf-8"))
    assert payload["failures"] == {}
    for method in ("flat-cpu", "ivf-cpu", "ivf-pq-cpu"):
        entry = payload["methods"][method]
        assert entry["timing_boundary"] == "cpp_faiss_batch"
        assert entry["vram_scope"] == "unavailable_subprocess"
    assert payload["methods"]["flat-cpu"]["recall_at_1"] == pytest.approx(1.0)
    assert payload["methods"]["flat-cpu"]["order_match_rate"] == pytest.approx(1.0)
    assert payload["methods"]["ivf-pq-cpu"]["compute_precision"] == "PQ4"
    assert payload["methods"]["ivf-cpu"]["recall_at_1"] == pytest.approx(0.75)


def _create_labeled_roi_dataset(root: Path) -> Path:
    import cv2
    import numpy as np

    images = root / "images"
    annotations = root / "annotations"
    images.mkdir(parents=True)
    annotations.mkdir(parents=True)
    canvas = np.zeros((32, 32, 3), dtype=np.uint8)
    canvas[0:16, 0:16] = (10, 10, 240)
    canvas[0:16, 16:32] = (12, 12, 235)
    canvas[16:32, 0:16] = (240, 10, 10)
    canvas[16:32, 16:32] = (235, 12, 12)
    cv2.imwrite(str(images / "samples.png"), canvas)
    shapes = [
        {"label": "red", "shape_type": "rectangle", "points": [[0, 0], [16, 16]]},
        {"label": "red", "shape_type": "rectangle", "points": [[16, 0], [32, 16]]},
        {"label": "blue", "shape_type": "rectangle", "points": [[0, 16], [16, 32]]},
        {"label": "blue", "shape_type": "rectangle", "points": [[16, 16], [32, 32]]},
    ]
    (annotations / "samples.json").write_text(
        json.dumps({"imagePath": "samples.png", "shapes": shapes}),
        encoding="utf-8",
    )
    return root


def test_features_labeled_dataset_verifies_real_retrieval_quality(tmp_path: Path, monkeypatch) -> None:
    import numpy as np

    suites = _import_benchmark_suites()
    labeled_dir = _create_labeled_roi_dataset(tmp_path / "labeled")

    class ColorEncoder:
        feature_dim = 4
        feature = "cls"

        @staticmethod
        def load(*args, **kwargs):
            return ColorEncoder()

        def __call__(self, frame):
            vec = np.array([frame[..., 0].mean(), frame[..., 1].mean(), frame[..., 2].mean(), 0.0], dtype=np.float32)
            return vec / (float(np.linalg.norm(vec)) + 1e-12)

        def batch(self, frames):
            return np.stack([self(frame) for frame in frames], axis=0)

        def explain(self):
            return "color_encoder"

    monkeypatch.setitem(sys.modules, "inferrt", type("FakeSdk", (), {"__file__": __file__, "Encoder": ColorEncoder}))
    out_dir = tmp_path / "features_labeled_ok"
    rc = suites.run_group(
        "features",
        [
            "--models", f"color={tmp_path / 'w.wts'}",
            "--labeled-dataset", str(labeled_dir),
            "--top-k", "1",
            "--warmup", "0",
            "--repeats", "2",
            "--image-size", "32",
            "--output", str(out_dir),
        ],
    )
    assert rc == 0
    entry = json.loads((out_dir / "features.json").read_text(encoding="utf-8"))["methods"]["color"]
    assert entry["retrieval_quality_verified"] is True
    assert entry["retrieval_quality_reason"] == "labeled_roi_crop_retrieval"
    assert entry["labeled_effective_recall"] == pytest.approx(1.0)
    assert entry["labeled_macro_recall"] == pytest.approx(1.0)
    assert entry["labeled_hit_at_1"] == pytest.approx(1.0)
    assert entry["labeled_mrr_at_k"] == pytest.approx(1.0)
    assert entry["labeled_positive_pairs"] == 4
    assert entry["embedding_sim_std"] > 1e-4

    results = entry["labeled_results"]
    assert len(results) == 4
    for row in results:
        assert row["short_edge_px"] == 16
        for key in ("request_id", "label", "effective_hits", "first_rank", "effective_ranking"):
            assert key in row

    by_label = entry["labeled_by_label"]
    assert set(by_label.keys()) == {"red", "blue"}
    for tag in ("red", "blue"):
        assert by_label[tag]["queries"] == 2
        assert by_label[tag]["pairs"] == 2
        assert by_label[tag]["effective_recall"] == pytest.approx(1.0)

    short_sub = entry["labeled_short_edge_lt32"]
    assert short_sub["queries"] == 4
    assert short_sub["threshold_px"] == 32
    assert "below standard DINO validation range" in short_sub["note"]
    assert short_sub["effective_recall"] == pytest.approx(1.0)

    csv_text = (out_dir / "features.csv").read_text(encoding="utf-8")
    md_text = (out_dir / "features.md").read_text(encoding="utf-8")
    for text in (csv_text, md_text):
        for forbidden in ("labeled_results", "labeled_by_label", "labeled_short_edge_lt32", "{"):
            assert forbidden not in text


def test_features_labeled_dataset_rejects_constant_encoder(tmp_path: Path, monkeypatch) -> None:
    import numpy as np

    suites = _import_benchmark_suites()
    labeled_dir = _create_labeled_roi_dataset(tmp_path / "labeled_const")

    class ConstantEncoder:
        feature_dim = 4
        feature = "cls"

        @staticmethod
        def load(*args, **kwargs):
            return ConstantEncoder()

        def __call__(self, frame):
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        def batch(self, frames):
            return np.stack([self(frame) for frame in frames], axis=0)

        def explain(self):
            return "constant_encoder"

    monkeypatch.setitem(sys.modules, "inferrt", type("FakeSdk", (), {"__file__": __file__, "Encoder": ConstantEncoder}))
    out_dir = tmp_path / "features_labeled_const"
    rc = suites.run_group(
        "features",
        [
            "--models", f"const={tmp_path / 'w.wts'}",
            "--labeled-dataset", str(labeled_dir),
            "--top-k", "1",
            "--warmup", "0",
            "--repeats", "2",
            "--image-size", "32",
            "--output", str(out_dir),
        ],
    )
    assert rc == 0
    entry = json.loads((out_dir / "features.json").read_text(encoding="utf-8"))["methods"]["const"]
    assert entry["retrieval_quality_verified"] is False
    assert entry["retrieval_quality_reason"] == "degenerate_constant_embeddings"
    assert entry["embedding_sim_std"] == pytest.approx(0.0)
    assert entry["labeled_by_label"] is None
    assert entry["labeled_short_edge_lt32"] is None
    assert entry["labeled_results"] is None


def test_index_cpp_faiss_propagates_memory_and_index_bytes(tmp_path: Path, monkeypatch) -> None:
    import numpy as np

    suites = _import_benchmark_suites()
    monkeypatch.setitem(sys.modules, "faiss", None)

    build_dir = tmp_path / "build"
    exe_name = "inferrt_benchmark_index.exe" if sys.platform == "win32" else "inferrt_benchmark_index"
    exe_path = build_dir / "bin" / exe_name
    exe_path.parent.mkdir(parents=True, exist_ok=True)
    exe_path.write_bytes(b"stub")

    real_check_output = suites.subprocess.check_output

    def _opt(cmd: list[str], flag: str) -> str:
        return str(cmd[cmd.index(flag) + 1])

    def fake_check_output(cmd, **kwargs):
        if Path(cmd[0]) != exe_path:
            return real_check_output(cmd, **kwargs)
        method = _opt(cmd, "--method")
        n = int(_opt(cmd, "--num-vectors"))
        d = int(_opt(cmd, "--dim"))
        nq = int(_opt(cmd, "--num-queries"))
        k = int(_opt(cmd, "--top-k"))
        db = np.fromfile(_opt(cmd, "--db"), dtype=np.float32).reshape(n, d)
        queries = np.fromfile(_opt(cmd, "--queries"), dtype=np.float32).reshape(nq, d)
        ranked = np.argsort(-(queries @ db.T), axis=1, kind="stable")[:, :k].tolist()
        meta = {
            "flat-cpu": ("cpu", "FP32", 16384, 32.5, None),
            "flat-gpu": ("cuda:0", "FP32", 16384, 48.0, 6.25),
            "ivf-pq-cpu": ("cpu", "PQ4", 4096, 31.0, None),
        }[method]
        return json.dumps(
            {
                "method": method,
                "device": meta[0],
                "precision": meta[1],
                "build_ms": 1.25,
                "index_bytes": meta[2],
                "peak_rss_mb": meta[3],
                "peak_vram_mb": meta[4],
                "times_ms": [0.5, 0.45],
                "ranked_ids": ranked,
            }
        )

    monkeypatch.setattr(suites.subprocess, "check_output", fake_check_output)

    out_dir = tmp_path / "index_e1"
    rc = suites.run_group(
        "index",
        [
            "--inferrt-build-dir",
            str(build_dir),
            "--methods",
            "exact-numpy,flat-cpu,flat-gpu,ivf-pq-cpu",
            "--num-vectors",
            "32",
            "--dim",
            "16",
            "--num-queries",
            "4",
            "--top-k",
            "3",
            "--warmup",
            "1",
            "--repeats",
            "2",
            "--output",
            str(out_dir),
        ],
    )
    assert rc == 0
    payload = json.loads((out_dir / "index.json").read_text(encoding="utf-8"))
    assert payload["failures"] == {}
    csv_header = (out_dir / "index.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    assert "index_bytes" in csv_header

    methods = payload["methods"]
    assert methods["exact-numpy"]["index_bytes"] == 32 * 16 * 4
    assert methods["flat-cpu"]["index_bytes"] == 16384
    assert methods["flat-cpu"]["peak_rss_mb"] == pytest.approx(32.5)
    assert methods["flat-cpu"]["vram_scope"] == "not_applicable_cpu"
    assert methods["flat-gpu"]["peak_rss_mb"] == pytest.approx(48.0)
    assert methods["flat-gpu"]["peak_vram_mb"] == pytest.approx(6.25)
    assert methods["flat-gpu"]["vram_scope"] == "cpp_subprocess_cuda_meminfo"
    assert methods["ivf-pq-cpu"]["index_bytes"] == 4096
    assert methods["ivf-pq-cpu"]["index_bytes"] < methods["flat-cpu"]["index_bytes"]


def test_metrology_covers_edge_selection_arc_and_distance_gauges(tmp_path: Path, pytestconfig) -> None:
    build_dir = _resolve_build_dir(pytestconfig)
    if not (build_dir / "bin").is_dir():
        pytest.skip(f"Built InferRT modules not found in {build_dir / 'bin'}")

    suites = _import_benchmark_suites()
    out_dir = tmp_path / "metrology_e4"
    rc = suites.run_group(
        "metrology",
        [
            "--inferrt-build-dir",
            str(build_dir),
            "--methods",
            "circle-gauge,circle-gauge-all,circle-gauge-first-negative,arc-gauge,distance-gauge",
            "--warmup",
            "1",
            "--repeats",
            "2",
            "--output",
            str(out_dir),
        ],
    )
    assert rc == 0
    payload = json.loads((out_dir / "metrology.json").read_text(encoding="utf-8"))
    assert payload["failures"] == {}
    for method in ("circle-gauge", "circle-gauge-all", "circle-gauge-first-negative", "arc-gauge", "distance-gauge"):
        entry = payload["methods"][method]
        assert entry["miss_rate"] == 0.0
        assert entry["mean_error_px"] < 1.0


def test_image_adaptive_threshold_and_bandwidth_reporting(tmp_path: Path, pytestconfig) -> None:
    build_dir = _resolve_build_dir(pytestconfig)
    if not (build_dir / "bin").is_dir():
        pytest.skip(f"Built InferRT modules not found in {build_dir / 'bin'}")

    suites = _import_benchmark_suites()
    out_dir = tmp_path / "image_e4"
    rc = suites.run_group(
        "image",
        [
            "--inferrt-build-dir",
            str(build_dir),
            "--methods",
            "opencv-adaptive-threshold,inferrt-adaptive-threshold,inferrt-integral",
            "--width",
            "128",
            "--height",
            "96",
            "--warmup",
            "1",
            "--repeats",
            "2",
            "--output",
            str(out_dir),
        ],
    )
    assert rc == 0
    payload = json.loads((out_dir / "image.json").read_text(encoding="utf-8"))
    assert payload["failures"] == {}
    csv_header = (out_dir / "image.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    assert "bandwidth_gb_s" in csv_header
    for method in ("opencv-adaptive-threshold", "inferrt-adaptive-threshold", "inferrt-integral"):
        assert payload["methods"][method]["bandwidth_gb_s"] > 0.0
    inf_at = payload["methods"]["inferrt-adaptive-threshold"]
    assert inf_at["max_abs_error"] == 0.0
    assert inf_at["accuracy_verified"] is True
