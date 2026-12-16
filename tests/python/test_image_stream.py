"""Streams share the loaded model and own a snapshot of each submitted image."""

import asyncio
from pathlib import Path
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest

from helpers.vision import ensure_module_path


@pytest.fixture(scope="module")
def sdk(build_dir):
    ensure_module_path(build_dir)
    import inferrt
    return inferrt


@pytest.fixture(scope="module")
def rgb_graph(tmp_path_factory):
    onnx = pytest.importorskip("onnx")
    h = onnx.helper
    path = tmp_path_factory.mktemp("stream") / "rgb.onnx"
    graph = h.make_graph(
        [h.make_node("GlobalAveragePool", ["image"], ["pooled"]),
         h.make_node("Flatten", ["pooled"], ["logits"])],
        "rgb",
        [h.make_tensor_value_info("image", onnx.TensorProto.FLOAT, [1, 3, 32, 32])],
        [h.make_tensor_value_info("logits", onnx.TensorProto.FLOAT, [1, 3])],
    )
    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8), path)
    return path.read_bytes()


@pytest.fixture(scope="module")
def rgb(sdk, rgb_graph, tmp_path_factory):
    path = tmp_path_factory.mktemp("direct") / "rgb.onnx"
    path.write_bytes(rgb_graph)
    model = sdk.Classifier.load(str(path), labels=["red", "green", "blue"])
    path.unlink()
    return model


@pytest.mark.integration
def test_classification_stream_owns_inputs_and_drains(rgb, sdk):
    image = np.zeros((45, 67, 3), np.uint8)[:, 2:-2]
    image[:, :, 2] = 255
    expected = rgb(image, top_k=2)
    with rgb.stream(max_inflight=3, top_k=2) as stream:
        red = stream.submit(image)
        image[:] = (255, 0, 0)
        blue = stream.submit(image)
        assert blue.id != red.id
    assert red.done() and blue.done()
    assert blue.result()[0].label == "blue"
    assert [r.label for r in red.result()] == [r.label for r in expected]
    assert red.result()[0].score == pytest.approx(expected[0].score, abs=.001)
    assert not red.cancel()
    stream.close()
    with pytest.raises(sdk.InferRTError):
        stream.submit(image)
    assert rgb(image)[0].label == "blue"


@pytest.mark.integration
def test_await_classification_across_stream_and_loop_lifetimes(rgb, sdk):
    image = np.full((36, 36, 3), (0, 0, 255), np.uint8)

    async def collect():
        async with rgb.stream() as stream:
            red = stream.submit(image)
            image[:] = (255, 0, 0)
            blue = stream.submit(image)
            results = await asyncio.gather(red, blue)
            assert [row[0].label for row in results] == ["red", "blue"]
        with pytest.raises(sdk.InferRTError, match="closed"):
            stream.submit(image)
        return red

    async def again(request):
        return await request

    request = asyncio.run(collect())
    assert asyncio.run(again(request))[0].label == "red"


@pytest.mark.integration
def test_async_scope_drains_on_exception(rgb, sdk):
    async def run():
        with pytest.raises(ValueError, match="consumer failed"):
            async with rgb.stream() as stream:
                request = stream.submit(np.zeros((32, 32, 3), np.uint8))
                raise ValueError("consumer failed")
        assert request.done()
        assert await request
        with pytest.raises(sdk.InferRTError, match="closed"):
            stream.submit(np.zeros((32, 32, 3), np.uint8))

    asyncio.run(run())


@pytest.mark.integration
def test_stream_limits_and_concurrent_callers(rgb, sdk):
    for options in (dict(max_inflight=0), dict(batch_size=0), dict(batch_size=2),
                    dict(batch_wait_ms=-1), dict(top_k=0)):
        with pytest.raises(sdk.InferRTError):
            rgb.stream(**options)
    image = np.full((36, 36, 3), (0, 255, 0), np.uint8)
    with rgb.stream(max_inflight=16) as stream:
        with pytest.raises(sdk.InferRTError):
            stream.submit(image, deadline_ms=-1)
        with pytest.raises(sdk.InferRTError):
            stream.submit(image[:, :, 0])
        with ThreadPoolExecutor(4) as pool:
            requests = list(pool.map(stream.submit, [image] * 16))
            assert len({r.id for r in requests}) == len(requests)
            assert all(r.wait_for(3000) and r.result()[0].label == "green" for r in requests)
            list(pool.map(lambda _: stream.close(), range(4)))


@pytest.mark.integration
def test_close_racing_producers_resolves_every_accepted_frame(rgb, sdk):
    image = np.full((40, 32, 3), (0, 0, 255), np.uint8)
    stream = rgb.stream()
    gate = threading.Barrier(5, timeout=10)

    def submit():
        gate.wait()
        try:
            return stream.submit(image)
        except sdk.InferRTError as error:
            assert "closed" in str(error)
            return None

    with ThreadPoolExecutor(4) as pool:
        accepted = [stream.submit(image)]
        jobs = [pool.submit(submit) for _ in range(4)]
        gate.wait()
        stream.close()
        for job in jobs:
            request = job.result()
            if request is not None:
                accepted.append(request)
    assert all(r.done() and r.result()[0].label == "red" for r in accepted)
    assert stream.metrics().completed_requests == len(accepted)


@pytest.mark.integration
def test_unclosed_stream_process_exit(rgb_graph, build_dir, tmp_path):
    path = tmp_path / "exit.onnx"
    path.write_bytes(rgb_graph)
    subprocess.run([sys.executable, "-c", """
import sys
sys.path.insert(0, sys.argv[1])
import inferrt
import numpy as np
stream = inferrt.Classifier.load(sys.argv[2], classes=3).stream()
image = np.zeros((32, 32, 3), np.uint8)
assert stream.submit(image).result()
pending = stream.submit(image)
""", str(build_dir.resolve() / "bin"), str(path)], check=True, timeout=60)


def _write_external_object_graph(onnx, path: Path, *, segment: bool) -> Path:
    h = onnx.helper
    outputs = {"output0" if segment else "output": [16, 12, 10, 8, .9] + ([1] if segment else [])}
    if segment:
        outputs["output1"] = np.ones((1, 1, 6, 8), dtype=np.float32)
    nodes = [
        h.make_node("ReduceMean", ["pixels"], ["mean"], keepdims=0),
        h.make_node("Mul", ["mean", "zero"], ["bias"]),
    ]
    constants = [onnx.numpy_helper.from_array(np.array(0, np.float32), "zero")]
    ports = []
    for name, data in outputs.items():
        array = np.asarray(data, dtype=np.float32)
        if array.ndim == 1:
            array = array.reshape(1, -1, 1)
        constants.append(onnx.numpy_helper.from_array(array, name + "_values"))
        nodes.append(h.make_node("Add", [name + "_values", "bias"], [name]))
        ports.append(h.make_tensor_value_info(name, onnx.TensorProto.FLOAT, array.shape))
    graph = h.make_graph(
        nodes,
        "objects",
        [h.make_tensor_value_info("pixels", onnx.TensorProto.FLOAT, [1, 3, 24, 32])],
        ports,
        constants,
    )
    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8), path)
    return path


def _write_external_encoder_graph(onnx, path: Path) -> Path:
    h = onnx.helper
    graph = h.make_graph(
        [
            h.make_node("GlobalAveragePool", ["pixels"], ["mean"]),
            h.make_node("Flatten", ["mean"], ["channel_means"]),
        ],
        "rgb",
        [h.make_tensor_value_info("pixels", onnx.TensorProto.FLOAT, [1, 3, 24, 32])],
        [h.make_tensor_value_info("channel_means", onnx.TensorProto.FLOAT, [1, 3])],
    )
    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8), path)
    return path


def test_backend_flags_and_stream_types_exposed(sdk):
    for flag in ("tensorrt_enabled", "onnxruntime_enabled", "openvino_enabled"):
        assert isinstance(getattr(sdk, flag), bool), f"missing or non-bool {flag}"
    assert sdk.tensorrt_enabled or sdk.onnxruntime_enabled or sdk.openvino_enabled

    for symbol in (
        "EngineMetrics",
        "ClassificationStream",
        "ClassificationRequest",
        "DetectionStream",
        "DetectionRequest",
        "InstanceStream",
        "InstanceRequest",
        "FeatureStream",
        "FeatureRequest",
    ):
        assert hasattr(sdk, symbol), f"missing {symbol}"

    assert hasattr(sdk.Classifier, "stream")
    assert hasattr(sdk.Detector, "stream")
    assert hasattr(sdk.InstanceSegmenter, "stream")
    assert hasattr(sdk.Encoder, "stream")
    if hasattr(sdk, "RoiGallery"):
        assert hasattr(sdk, "TaskStream")
        assert hasattr(sdk, "TaskRequest")
        assert hasattr(sdk.Task, "stream")


@pytest.mark.integration
def test_detector_and_segmenter_streams_on_external_graphs(sdk, tmp_path):
    onnx = pytest.importorskip("onnx")
    det_path = _write_external_object_graph(onnx, tmp_path / "det.onnx", segment=False)
    seg_path = _write_external_object_graph(onnx, tmp_path / "seg.onnx", segment=True)
    frame = np.zeros((24, 40, 3), dtype=np.uint8)[:, 4:36]

    detector = sdk.Detector.load(str(det_path), labels=["part"], classes=1)
    with detector.stream(max_inflight=4, batch_size=1, batch_wait_ms=10) as stream:
        req = stream.submit(frame)
        assert req.result()[0].box == (11, 8, 10, 8)
    assert stream.metrics().completed_requests == 1

    segmenter = sdk.InstanceSegmenter.load(str(seg_path), labels=["part"], classes=1)

    async def run_seg():
        async with segmenter.stream(max_inflight=4, batch_size=1, batch_wait_ms=10) as stream:
            req = stream.submit(frame)
            hits = await req
            assert len(hits) == 1
            assert hits[0].box == (11, 8, 10, 8)
            assert np.count_nonzero(hits[0].mask) == 80
            return stream.metrics()

    metrics = asyncio.run(run_seg())
    assert metrics.completed_requests == 1
    is_cuda = segmenter.execution_summary["device"].startswith("cuda")
    assert isinstance(metrics.pinned_memory_capacity_bytes, int)
    if is_cuda:
        assert metrics.pinned_memory_capacity_bytes > 0
    else:
        assert metrics.pinned_memory_capacity_bytes == 0
    assert isinstance(metrics.device_arena_bytes, int) and metrics.device_arena_bytes >= 0
    assert isinstance(metrics.d2h_bytes, int) and metrics.d2h_bytes >= 0
    assert isinstance(metrics.materialized_bytes, int) and metrics.materialized_bytes > 0


@pytest.mark.integration
def test_encoder_unified_load_and_feature_and_task_streams(sdk, tmp_path):
    onnx = pytest.importorskip("onnx")
    enc_path = _write_external_encoder_graph(onnx, tmp_path / "rgb.onnx")
    with pytest.raises(sdk.InferRTError):
        sdk.Encoder.load(
            tmp_path / "missing.wts",
            model="unknown_model",
            feature="channel_means",
            max_batch=1,
            preprocess="cpu",
            precision=sdk.ModelPrecision.FP32,
        )

    if sdk.tensorrt_enabled:
        # Native TRT Encoder.stream and Task.stream are exercised in test_encoder.py and test_detector.py.
        return

    with pytest.raises(sdk.InferRTError, match="output name"):
        sdk.Encoder.load(enc_path, model="rgb")

    encoder = sdk.Encoder.load(
        enc_path,
        model="rgb",
        feature="channel_means",
        preprocess="cpu",
        precision=sdk.ModelPrecision.FP32,
    )
    red = np.zeros((24, 32, 3), dtype=np.uint8)
    red[:, :, 2] = 255
    expected_vec = encoder(red)
    expected_raw = encoder(red, raw=True)

    with encoder.stream(max_inflight=4, batch_size=1, batch_wait_ms=10) as stream:
        req = stream.submit(red)
    np.testing.assert_allclose(req.result(), expected_vec, atol=1e-5)

    async def run_raw():
        async with encoder.stream(max_inflight=4, batch_size=1, batch_wait_ms=10, raw=True) as stream:
            req = stream.submit(red)
            return await req

    np.testing.assert_allclose(asyncio.run(run_raw()), expected_raw, atol=1e-5)

    if hasattr(sdk, "RoiGallery"):
        det_path = _write_external_object_graph(onnx, tmp_path / "det.onnx", segment=False)
        detector = sdk.Detector.load(str(det_path), labels=["part"], classes=1)
        gallery = sdk.RoiGallery(encoder)
        blue = np.zeros((24, 32, 3), dtype=np.uint8)
        blue[:, :, 0] = 255
        gallery.add(np.hstack([red, blue]), [(0, 0, 32, 24), (32, 0, 32, 24)], [81, 73])
        task = sdk.Task().detect(detector).crop().encode(encoder).search(gallery, top_k=1)

        with task.stream(max_inflight=4, batch_size=1, batch_wait_ms=10) as stream:
            red_req = stream.submit(red)
            blue_req = stream.submit(blue)
        assert [m.hits[0].roi_id for m in red_req.result()] == [81]
        assert [m.hits[0].roi_id for m in blue_req.result()] == [73]

        with task.stream(max_inflight=4, batch_size=1, batch_wait_ms=200) as hold_stream:
            cancelled = hold_stream.submit(red)
            assert cancelled.cancel()
            assert not cancelled.cancel()
            with pytest.raises(sdk.GalleryError, match="cancel"):
                cancelled.result()

        concurrent = task.stream(max_inflight=8, batch_size=1, batch_wait_ms=5)
        submitted = [concurrent.submit(red) for _ in range(4)]
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda _: concurrent.close(), range(4)))
        assert all(r.done() and r.result()[0].hits[0].roi_id == 81 for r in submitted)
