"""Real detection contracts. Export and build only in test-owned directories."""

import asyncio
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest

from helpers.model_integration import ensure_yolo_wts, require_file, require_sample
from helpers.runtime import run_process_capture
from helpers.vision import ensure_module_path


@pytest.fixture(scope="module")
def sdk(build_dir):
    ensure_module_path(build_dir)
    import inferrt
    return inferrt


def test_native_weights_require_explicit_model(sdk, tmp_path):
    with pytest.raises(sdk.InferRTError, match="model"):
        sdk.Detector.load(str(tmp_path / "weights.wts"))


@pytest.fixture(scope="module")
def yolo_files(request, repo_root, build_dir, tmp_path_factory, ultralytics_repo):
    directory = tmp_path_factory.mktemp("detector")
    weights = os.getenv("INFERRT_TEST_YOLOV8N_WTS")
    graph = os.getenv("INFERRT_TEST_YOLOV8N_ONNX")
    if weights and graph:
        return Path(weights), Path(graph)
    root = request.getfixturevalue("model_root")
    checkpoint = directory / "yolov8n.pt"
    shutil.copyfile(require_file(root / "yolov8/yolov8n.pt", "YOLOv8n checkpoint"), checkpoint)
    weights = ensure_yolo_wts(repo_root=repo_root, build_dir=build_dir, model_root=directory,
                              model_name="yolov8n", checkpoint=checkpoint, ultralytics_repo=ultralytics_repo)
    graph = directory / "yolov8n.onnx"
    command = [sys.executable, "samples/model/python/detection_export_onnx.py",
               "-m", "yolov8n", "-w", str(checkpoint), "-o", str(graph)]
    if ultralytics_repo.exists():
        command.extend(["--ultralytics-repo", str(ultralytics_repo)])
    run_process_capture(command, cwd=repo_root)
    return weights, graph


@pytest.fixture(scope="module")
def yolo_engine(repo_root, build_dir, request, tmp_path_factory):
    engine = os.getenv("INFERRT_TEST_YOLOV8N_ENGINE")
    if not engine:
        tmp_path = tmp_path_factory.mktemp("stream-engine")
        weights, _ = request.getfixturevalue("yolo_files")
        local = tmp_path / "yolov8n.wts"
        shutil.copyfile(weights, local)
        with pytest.MonkeyPatch.context() as env:
            env.setenv("INFERRT_CACHE_DIR", str(tmp_path / "cache"))
            run_process_capture([str(require_sample(build_dir, "detection")), "-m", "yolov8n",
                                 "-w", str(local), "-i", str(repo_root / "assets/pics/bus.jpg"),
                                 "--batch-size", "2", "--batch-max", "2", "--repeat", "1"],
                                cwd=tmp_path)
        engine, = (tmp_path / "cache").rglob("model.engine")
    return str(Path(engine).resolve())


@pytest.mark.integration
@pytest.mark.slow
def test_detection_stream_samples(yolo_engine, repo_root, build_dir, tmp_path):
    executable = require_sample(build_dir, "detection_stream")
    folder = (build_dir / "samples/detection_stream" if (build_dir / "lib/cmake/InferRT/InferRTConfig.cmake").is_file()
              else repo_root / "samples/engine/detection_stream")
    script = (folder / "detect.py").resolve()
    assert script.is_file()
    blank = tmp_path / "empty frame.png"
    assert cv2.imwrite(str(blank), np.zeros((96, 160, 3), np.uint8))
    images = [repo_root / "assets/pics/bus.jpg", blank, repo_root / "assets/pics/dog.jpg"]
    env = dict(os.environ, PYTHONPATH=str(build_dir.resolve() / "bin"))
    outputs = []
    for command in ([str(executable.resolve())], [sys.executable, str(script)]):
        def run(*paths):
            return subprocess.run([*command, yolo_engine, *map(str, paths)], cwd=tmp_path,
                                  capture_output=True, text=True, env=env, timeout=60)

        result = run(*images)
        assert result.returncode == 0, result.stderr
        rows = [line.split() for line in result.stdout.splitlines() if line.startswith(("frame ", "hit "))]
        frames = [list(map(int, row[1:])) for row in rows if row[0] == "frame"]
        assert [index for index, _ in frames] == [0, 1, 2]
        assert frames[0][1] > 0 and frames[1][1] == 0 and frames[2][1] > 0
        hits = np.array([row[1:] for row in rows if row[0] == "hit"], dtype=float)
        assert hits.shape == (sum(n for _, n in frames), 7)
        np.testing.assert_array_equal(hits[:, 0], [i for i, count in frames for _ in range(count)])
        assert any(index == 0 and label == 5 for index, label in hits[:, :2])
        assert any(index == 2 and label == 16 for index, label in hits[:, :2])
        outputs.append(hits)
        failed = run(images[0], tmp_path / "missing.png")
        assert failed.returncode != 0 and "missing.png" in failed.stderr
    np.testing.assert_allclose(outputs[0], outputs[1], atol=1e-4, rtol=1e-5)


@pytest.mark.integration
@pytest.mark.slow
def test_yolo_engine_on_two_distinct_images(sdk, yolo_engine):
    engine = yolo_engine
    assets = Path(__file__).resolve().parents[2] / "assets"
    labels = (assets / "coco80.names").read_text().splitlines()
    detector = sdk.Detector.load(engine, runtime="tensorrt:0", labels=labels)
    assert detector.input_size == (640, 640)
    image = cv2.imread(str(assets / "pics/bus.jpg"))
    padded = np.zeros((image.shape[0], image.shape[1] + 10, 3), np.uint8)
    roi = padded[:, 5:-5]
    roi[:] = image
    single = detector(roi, copy=False)
    assert any(d.label == "bus" and d.class_id == 5 and d.score > .65 for d in single)
    blank = np.zeros((320, 500, 3), np.uint8)
    first, second = detector.batch([blank, roi], copy=False)
    assert not first
    assert any(d.label == "bus" for d in second)
    assert all(0 <= d.box[0] < d.box[0] + d.box[2] <= roi.shape[1] + 1e-4 for d in second)
    assert detector(roi, min_score=1.) == []
    assert single[0].score > .7
    with pytest.raises(ValueError):
        detector(roi[:, ::-1], copy=False)
    with pytest.raises(sdk.InferRTError):
        detector.batch([roi, roi, roi])
    assert detector(roi)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(detector, [roi, blank] * 4))
    assert list(map(bool, results)) == [True, False] * 4
    with detector.stream(max_inflight=1, batch_size=2, batch_wait_ms=5000) as stream:
        pending = stream.submit(roi)
        assert not pending.wait_for(1)
        with pytest.raises(sdk.InferRTError, match="max_inflight"):
            stream.submit(blank)
        assert pending.cancel()
        with pytest.raises(sdk.InferRTError, match="cancel"):
            pending.result()
        expired = stream.submit(blank, deadline_ms=50)
        assert expired.wait_for(2000)
        with pytest.raises(sdk.InferRTError):
            expired.result()
        tail = stream.submit(roi)
    assert tail.done() and any(d.label == "bus" for d in tail.result())
    stats = stream.metrics()
    assert stats.cancelled_requests == stats.timed_out_requests == stats.completed_requests == 1

    async def exercise_deadline():
        async with detector.stream(batch_size=2, batch_wait_ms=5000) as active:
            with pytest.raises(sdk.InferRTError):
                await active.submit(blank, deadline_ms=50)
            last = active.submit(roi)
        assert last.done()
        assert any(d.label == "bus" for d in await last)
        assert active.metrics().timed_out_requests == 1

    asyncio.run(exercise_deadline())
    with detector.stream(batch_size=2, batch_wait_ms=5000) as stream:
        hit = stream.submit(roi)
        roi[:] = 0
        empty = stream.submit(roi)
        assert detector(roi) == []
        assert hit.wait_for(3000)
        assert empty.result() == []
    assert any(d.label == "bus" and d.class_id == 5 for d in hit.result())
    assert stream.metrics().completed_batches == 1
    assert stream.metrics().completed_requests == 2

@pytest.mark.integration
@pytest.mark.slow
def test_native_yolo_matches_exported_graph(sdk, yolo_files):
    weights, graph = map(str, yolo_files)
    image = cv2.imread(str(Path(__file__).resolve().parents[2] / "assets/pics/bus.jpg"))
    native = sdk.Detector.load(weights, model="yolov8n", runtime="tensorrt:0", max_batch=2)
    graph_model = sdk.Detector.load(graph)
    expected = graph_model(image)
    assert any(d.class_id == 5 for d in expected)
    for actual in [native(image), *native.batch([image, image])]:
        assert [d.class_id for d in actual] == [d.class_id for d in expected]
        np.testing.assert_allclose([d.score for d in actual], [d.score for d in expected], atol=.005)
        np.testing.assert_allclose([d.box for d in actual], [d.box for d in expected], atol=1.)


@pytest.mark.integration
@pytest.mark.slow
def test_rf_detr_labels_and_boxes_across_engine_paths(model_cache, sdk, repo_root, build_dir, model_root, tmp_path):
    assets = repo_root / "assets"
    image = str(assets / "pics/bus.jpg")
    names = assets / "coco80.names"
    weights = tmp_path / "rf-detr-nano.pth"
    shutil.copyfile(require_file(model_root / "rfdetr" / weights.name, "RF-DETR Nano checkpoint"), weights)
    thresholds = ["--conf-threshold", "0.5", "--nms-threshold", "0.45"]
    direct = run_process_capture([
        str(require_sample(build_dir, "detection")), "-m", "rfdetr_nano", "-w", str(weights),
        "-i", image, "-l", str(names), *thresholds,
    ], cwd=tmp_path)
    engine = str(model_cache().with_name("model.engine"))
    labels = names.read_text(encoding="utf-8").splitlines()
    detector = sdk.Detector.load(engine, labels=labels, min_score=.5)
    hits = detector(cv2.imread(image))
    assert any(h.class_id == 6 and h.label == "bus" for h in hits)
    assert any(h.class_id == 1 and h.label == "person" for h in hits)
    pipeline = run_process_capture([
        str(require_sample(build_dir, "engine_rfdetr")), "--engine", engine, "--image", image,
        "--labels", str(names), "--input-size", "384", "--batch-min", "1", "--batch-opt", "1",
        "--batch-max", "1", "--warmup", "1", "--repeat", "4", "--inflight", "2",
        "--preprocess", "both", *thresholds,
    ], cwd=tmp_path)
    assert pipeline.stdout.count("failed=0, cancelled=0, dropped=0") == 2
    pattern = r"#\d+ confidence=([\d.]+) class=(\d+) \(([^)]+)\) box=\[([^\]]+)\]"
    for output, runs in [(direct.stdout, 1), (pipeline.stdout, 3)]:
        rows = re.findall(pattern, output)
        assert len(rows) == len(hits) * runs
        for (score, cls, label, box), hit in zip(rows, hits * runs, strict=True):
            assert (int(cls), label) == (hit.class_id, hit.label)
            assert float(score) == pytest.approx(hit.score, abs=.001)
            np.testing.assert_allclose(list(map(float, box.split(","))), hit.box, atol=.01)


@pytest.mark.integration
def test_detection_gallery_task(sdk, yolo_files, repo_root, model_root):
    if not hasattr(sdk, "RoiGallery"):
        pytest.skip("search component disabled")
    weights = require_file(model_root / "dinov3/dinov3_vits16.wts", "DINOv3 S16")
    image = cv2.imread(str(repo_root / "assets/pics/bus.jpg"))
    detector = sdk.Detector.load(str(yolo_files[0]),
                                 model="yolov8n", max_batch=2)
    encoder = sdk.Encoder.load(weights, model="dinov3_vits16", max_batch=2)
    gallery = sdk.RoiGallery(encoder)
    gallery.add(image, [(0, 0, 320, 300), (60, 400, 450, 300)], [1, 2])
    task = sdk.Task().detect(detector).crop().encode(encoder).search(gallery, top_k=2)
    expected = detector(image)
    explanation = task.explain()
    assert expected and "dinov3" in explanation.lower()
    for token in ("[detect]", "[crop]", "[encode]", "[search]", "runtime=", "device=", "precision=",
                  "workspace=", "gallery_items=2", "top_k=2"):
        assert token in explanation
    assert detector.execution_summary["device"] and encoder.execution_summary["device"]
    direct = task.run(image)
    assert [r.detection.box for r in direct] == [d.box for d in expected]
    assert all(len(r.hits) == 2 for r in direct)
    batch = task.run_batch([np.zeros_like(image), image])
    assert not batch[0]
    assert [r.detection.class_id for r in batch[1]] == [d.class_id for d in expected]
    with task.stream(max_inflight=2) as stream:
        request = stream.submit(image)
        image.fill(0)
    async def read():
        return await request
    assert [[h.roi_id for h in r.hits] for r in asyncio.run(read())] == [[h.roi_id for h in r.hits] for r in direct]
    assert request.done()
    with pytest.raises(sdk.GalleryError):
        stream.submit(image)


@pytest.mark.integration
def test_task_stream_concurrent_close_and_cancel_across_process(sdk, yolo_files, repo_root, model_root, build_dir):
    if not hasattr(sdk, "RoiGallery") or not hasattr(sdk, "TaskStream"):
        pytest.skip("search or TaskStream disabled")
    import subprocess
    import sys

    weights = require_file(model_root / "dinov3/dinov3_vits16.wts", "DINOv3 S16")
    image_path = repo_root / "assets/pics/bus.jpg"
    child = f"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
sys.path.insert(0, {str(repo_root / 'tests' / 'python')!r})
from helpers.vision import ensure_module_path
ensure_module_path(Path({str(build_dir)!r}))
import cv2
import inferrt as sdk

image = cv2.imread({str(image_path)!r})
detector = sdk.Detector.load({str(yolo_files[0])!r}, model="yolov8n", max_batch=2)
encoder = sdk.Encoder.load(Path({str(weights)!r}), model="dinov3_vits16", max_batch=2)
gallery = sdk.RoiGallery(encoder)
gallery.add(image, [(0, 0, 320, 300), (60, 400, 450, 300)], [1, 2])
task = sdk.Task().detect(detector).crop().encode(encoder).search(gallery, top_k=2)

# Completed request cancel() must return False.
with task.stream(max_inflight=4, batch_size=1) as s0:
    done_req = s0.submit(image)
    res = done_req.result()
    assert res and not done_req.cancel(), "completed request cancel() must be False"

# Concurrent close from 4 threads across multiple rounds must exit cleanly.
for _ in range(10):
    stream = task.stream(max_inflight=8, batch_size=2)
    reqs = [stream.submit(image) for _ in range(6)]
    barrier = threading.Barrier(4, timeout=10)
    def closer():
        barrier.wait()
        stream.close()
    with ThreadPoolExecutor(4) as pool:
        futs = [pool.submit(closer) for _ in range(4)]
        for f in futs:
            f.result()
    for r in reqs:
        out = r.result()
        assert out, "accepted request must be drained on close()"
"""
    proc = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, f"returncode={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
